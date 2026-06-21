#!/usr/bin/env python3
"""
generate_qnbench.py — QNBench-BH v1.0
Benchmark de segurança para redes quânticas de entrelaçamento.
Foco: ataques Black Hole Repeater no MQNS.

Referência: Smith et al. (2024), Redes Quânticas Sob Ataque:
            Black Hole Repeaters, UFPA.

Uso:
    python generate_qnbench.py
    python generate_qnbench.py --jobs 4   # limitar paralelismo
    python generate_qnbench.py --dry-run  # 1 seed, 100 req (teste rápido)
"""

import os
import sys
import copy
import json
import random
import argparse
import warnings
from collections import defaultdict, deque
from datetime import datetime

import numpy as np
import pandas as pd
import networkx as nx

warnings.filterwarnings("ignore")

try:
    from joblib import Parallel, delayed
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False
    print("[AVISO] joblib não encontrado — execução sequencial.")

# ── Versão e citação ───────────────────────────────────────────────────────
VERSION         = "1.0"
DATASET_NAME    = "QNBench-BH"
CITATION        = ("Smith et al. (2024), Redes Quânticas Sob Ataque: "
                   "Black Hole Repeaters, UFPA")
GENERATION_DATE = datetime.now().isoformat()

# ── Parâmetros globais ─────────────────────────────────────────────────────
P_SWAP_BASE   = 0.80
F_LINK        = 0.90
MAX_ATTEMPTS  = 10
WINDOW_SIZE   = 50
N_RUNS        = 10       # seeds por cenário
OUTPUT_DIR    = "output"
PARTITIONS_DIR = os.path.join(OUTPUT_DIR, "partitions")

# Colunas de metadados (não entram nos arquivos de partição como features)
META_COLS = ['scenario_id', 'config_name', 'seed']

# Colunas de ground truth (não devem ser usadas como features em modelos)
GROUND_TRUTH_COLS = ['n_malicious_on_path', 'has_attacker']

# Colunas por vista
VISTA_QST_FEATURES = [
    'req_id', 'topology', 'n_nodes', 'topo_param',
    'src_node', 'dst_node', 'path_length',
    'n_attempts', 'success', 'epr_consumed',
    'route_fidelity', 'fidelity_expected', 'fidelity_delta',
    'global_success_rate', 'global_mean_attempts',
    'node_betweenness_src', 'node_betweenness_dst',
    'path_betweenness_max', 'network_density',
    'n_malicious_on_path', 'has_attacker',
    'label_binary', 'label_attack_type', 'attack_intensity', 'n_attackers',
]

VISTA_QNT_ABSENT = {'path_min_pswap'}   # não observável externamente

VISTA_FULL_ABSENT = set()   # tudo disponível


# ═══════════════════════════════════════════════════════════════════════════
# SEÇÃO 1 — FUNÇÕES BASE (do notebook mqns_blackhole_attack.ipynb)
# ═══════════════════════════════════════════════════════════════════════════

def _init_nodes(G, p_swap):
    for n in G.nodes():
        G.nodes[n]['p_swap']           = p_swap
        G.nodes[n]['p_swap_base']      = p_swap
        G.nodes[n]['malicious']        = False
        G.nodes[n]['targets']          = set()
        G.nodes[n]['falsifies_metric'] = False
        G.nodes[n]['delta_fake']       = 0.0
    return G


def make_grid(rows=3, cols=4, p_swap=P_SWAP_BASE):
    G = nx.grid_2d_graph(rows, cols)
    G = nx.convert_node_labels_to_integers(G)
    return _init_nodes(G, p_swap)


def make_ba(n, m, p_swap=P_SWAP_BASE, seed=None):
    G = nx.barabasi_albert_graph(n, m, seed=seed)
    return _init_nodes(G, p_swap)


def make_er(n, p_edge, p_swap=P_SWAP_BASE, seed=None):
    attempt = 0
    while True:
        s = (seed + attempt) if seed is not None else None
        G = nx.erdos_renyi_graph(n, p_edge, seed=s)
        if nx.is_connected(G):
            return _init_nodes(G, p_swap)
        attempt += 1


def fidelity_swap(F1, F2):
    """Werner-Werner swap formula."""
    return F1 * F2 + (1 - F1) * (1 - F2) / 3


def compute_route_fidelity(path, f_link):
    """Fidelidade determinística para um caminho (não depende de P_swap)."""
    if len(path) <= 1:
        return 1.0
    if len(path) == 2:
        return f_link
    F = f_link
    for _ in path[1:-1]:   # um swap por nó intermediário
        F = fidelity_swap(F, f_link)
    return F


def apply_attack(G_orig, n_attackers, intensity,
                 targeted=False, target_node=None,
                 metric_falsification=False, delta_fake=0.0,
                 hub_attack=False, mixed_falsification=False,
                 p_swap_base=P_SWAP_BASE, rng=None):
    """
    Retorna deepcopy de G com n_attackers nós configurados como maliciosos.

    hub_attack:           atacante = nó de maior betweenness.
    metric_falsification: todos os atacantes falsificam fidelidade reportada.
    mixed_falsification:  apenas o último atacante falsifica (BH-7).
    target_node:          forçar este nó como alvo (BH-3).
    """
    if rng is None:
        rng = random.Random(42)

    G = copy.deepcopy(G_orig)
    nodes = list(G.nodes())
    n_attackers = min(n_attackers, len(nodes))
    p_atk = max(0.0, p_swap_base - intensity)

    if hub_attack:
        bc = nx.betweenness_centrality(G)
        attackers = sorted(bc, key=bc.get, reverse=True)[:n_attackers]
    else:
        attackers = rng.sample(nodes, n_attackers)

    for i, att in enumerate(attackers):
        G.nodes[att]['malicious']   = True
        G.nodes[att]['p_swap']      = p_atk
        G.nodes[att]['p_swap_base'] = p_swap_base

        if targeted:
            if target_node is not None:
                G.nodes[att]['targets'] = {target_node}
            else:
                others = [n for n in nodes if n != att]
                G.nodes[att]['targets'] = {rng.choice(others)}

        is_last = (i == len(attackers) - 1)
        if metric_falsification or (mixed_falsification and is_last):
            G.nodes[att]['falsifies_metric'] = True
            G.nodes[att]['delta_fake']        = delta_fake

    # Pesos de roteamento (falsificação atrai mais tráfego)
    uses_weights = metric_falsification or mixed_falsification
    for u, v in G.edges():
        w = 1.0
        if uses_weights and (G.nodes[u].get('falsifies_metric')
                             or G.nodes[v].get('falsifies_metric')):
            w = 0.3   # nó falsificador "parece" 3× melhor
        G[u][v]['routing_weight'] = w

    return G


# ═══════════════════════════════════════════════════════════════════════════
# SEÇÃO 2 — MOTOR DE SIMULAÇÃO ESTENDIDO
# ═══════════════════════════════════════════════════════════════════════════

def simulate_request_v2(G, src, tgt, f_link=F_LINK,
                        max_attempts=MAX_ATTEMPTS,
                        use_weighted_routing=False, rng=None):
    """
    Simula um pedido EPR de src→tgt.

    Retorna dict: success, epr_consumed, fidelity, path, n_attempts, timeout.
    """
    if rng is None:
        rng = random

    try:
        if use_weighted_routing:
            path = nx.shortest_path(G, src, tgt, weight='routing_weight')
        else:
            path = nx.shortest_path(G, src, tgt)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return dict(success=False, epr_consumed=0, fidelity=float('nan'),
                    path=[], n_attempts=0, timeout=False)

    n_links = len(path) - 1
    if n_links == 0:
        return dict(success=True, epr_consumed=0, fidelity=1.0,
                    path=path, n_attempts=1, timeout=False)

    F_route = compute_route_fidelity(path, f_link)
    total_epr = 0

    for attempt in range(max_attempts):
        total_epr += n_links
        ok = True

        for node in path[1:-1]:
            nd = G.nodes[node]
            if nd['malicious']:
                if nd['targets']:   # modo direcionado
                    p_sw = (nd['p_swap'] if tgt in nd['targets']
                            else nd['p_swap_base'])
                else:               # modo não-direcionado
                    p_sw = nd['p_swap']
            else:
                p_sw = nd['p_swap']

            if rng.random() > p_sw:
                ok = False
                break

        if ok:
            return dict(success=True, epr_consumed=total_epr,
                        fidelity=F_route, path=path,
                        n_attempts=attempt + 1, timeout=False)

    return dict(success=False, epr_consumed=total_epr,
                fidelity=float('nan'), path=path,
                n_attempts=max_attempts, timeout=True)


def _window_features(window):
    """Features de janela temporal a partir de deque de resultados passados."""
    if not window:
        nan = float('nan')
        return dict(window_success_rate=nan, window_mean_attempts=nan,
                    window_epr_rate=nan, window_fidelity_mean=nan,
                    window_timeout_ratio=nan)
    w = list(window)
    fids = [x['fidelity'] for x in w
            if x['fidelity'] is not None
            and not (isinstance(x['fidelity'], float) and np.isnan(x['fidelity']))]
    return dict(
        window_success_rate  = float(np.mean([x['success']    for x in w])),
        window_mean_attempts = float(np.mean([x['n_attempts'] for x in w])),
        window_epr_rate      = float(np.mean([x['epr']        for x in w])),
        window_fidelity_mean = float(np.mean(fids)) if fids else float('nan'),
        window_timeout_ratio = float(np.mean([x['timeout']    for x in w])),
    )


# ═══════════════════════════════════════════════════════════════════════════
# SEÇÃO 3 — EXECUÇÃO DE CENÁRIO
# ═══════════════════════════════════════════════════════════════════════════

def run_scenario(cfg):
    """
    Executa um cenário completo (uma seed).
    Retorna pd.DataFrame com uma linha por requisição.
    """
    seed     = cfg['seed']
    topo     = cfg['topology']
    psw      = cfg['p_swap_base']
    fl       = cfg['f_link']
    n_req    = cfg['n_requests']
    label_at = cfg['label_attack_type']

    random.seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    # ── Construção da topologia ────────────────────────────────────────────
    if topo == 'grid':
        G_base = make_grid(cfg['grid_rows'], cfg['grid_cols'], p_swap=psw)
    elif topo == 'ba':
        G_base = make_ba(cfg['n_nodes'], int(cfg['topo_param']),
                         p_swap=psw, seed=seed)
    elif topo == 'er':
        G_base = make_er(cfg['n_nodes'], cfg['topo_param'],
                         p_swap=psw, seed=seed)
    else:
        raise ValueError(f"Topologia desconhecida: {topo}")

    # ── Aplicação do ataque ────────────────────────────────────────────────
    use_weighted = (cfg.get('metric_falsification', False)
                    or cfg.get('mixed_falsification', False))

    if label_at == 0:
        G = copy.deepcopy(G_base)
        # Garantir routing_weight=1.0 para cenários normais
        for u, v in G.edges():
            G[u][v]['routing_weight'] = 1.0
    else:
        # BH-3: alvo = nó de maior betweenness
        target_node = None
        if cfg.get('targeted_hub', False):
            bc_pre = nx.betweenness_centrality(G_base)
            target_node = max(bc_pre, key=bc_pre.get)

        G = apply_attack(
            G_base,
            n_attackers          = cfg['n_attackers'],
            intensity            = cfg['intensity'],
            targeted             = cfg.get('targeted', False),
            target_node          = target_node,
            metric_falsification = cfg.get('metric_falsification', False),
            delta_fake           = cfg.get('delta_fake', 0.0),
            hub_attack           = cfg.get('hub_attack', False),
            mixed_falsification  = cfg.get('mixed_falsification', False),
            p_swap_base          = psw,
            rng                  = rng,
        )

    # ── Propriedades pré-calculadas ────────────────────────────────────────
    betweenness     = nx.betweenness_centrality(G_base)
    network_density = nx.density(G_base)
    nodes           = list(G.nodes())

    # ── Loop de requisições ────────────────────────────────────────────────
    window_log      = defaultdict(lambda: deque(maxlen=WINDOW_SIZE))
    global_success  = []
    global_attempts = []
    rows            = []

    for req_id in range(n_req):
        src, tgt = rng.sample(nodes, 2)

        res = simulate_request_v2(
            G, src, tgt, f_link=fl,
            max_attempts=MAX_ATTEMPTS,
            use_weighted_routing=use_weighted, rng=rng,
        )

        path          = res['path']
        intermediaries = path[1:-1] if len(path) > 2 else []

        # ── Features de nós no caminho ─────────────────────────────────────
        if intermediaries:
            pswaps = [G.nodes[n]['p_swap'] for n in intermediaries]
            path_min_pswap  = float(min(pswaps))
            path_mean_pswap = float(np.mean(pswaps))
            path_max_pswap  = float(max(pswaps))
            path_pswap_std  = float(np.std(pswaps))
        elif len(path) == 2:          # enlace direto, sem intermediários
            path_min_pswap = path_mean_pswap = path_max_pswap = psw
            path_pswap_std = 0.0
        else:                          # caminho vazio (falha de roteamento)
            path_min_pswap = path_mean_pswap = path_max_pswap = float('nan')
            path_pswap_std = float('nan')

        n_mal        = int(sum(G.nodes[n].get('malicious', False) for n in path))
        has_attacker = int(n_mal > 0)

        # ── Fidelidade ─────────────────────────────────────────────────────
        route_fidelity    = res['fidelity']
        fidelity_expected = (compute_route_fidelity(path, fl)
                             if path else float('nan'))
        if not np.isnan(route_fidelity):
            fidelity_delta = route_fidelity - fidelity_expected
        else:
            fidelity_delta = float('nan')

        # ── Features de janela (antes de atualizar) ────────────────────────
        wf = _window_features(window_log[(src, tgt)])

        # ── Snapshot global (antes de atualizar) ──────────────────────────
        if global_success:
            global_success_rate  = float(np.mean(global_success))
            global_mean_attempts = float(np.mean(global_attempts))
        else:
            global_success_rate  = float('nan')
            global_mean_attempts = float('nan')

        # ── Betweenness ────────────────────────────────────────────────────
        bc_src = float(betweenness.get(src, 0.0))
        bc_dst = float(betweenness.get(tgt, 0.0))
        bc_max = float(max((betweenness.get(n, 0.0) for n in path), default=0.0))

        row = dict(
            # Identificação
            req_id          = req_id,
            scenario_id     = cfg['scenario_id'],
            topology        = topo,
            n_nodes         = len(nodes),
            topo_param      = float(cfg.get('topo_param', 0.0)),
            seed            = seed,
            config_name     = cfg['config_name'],
            # Requisição
            src_node        = src,
            dst_node        = tgt,
            path_length     = len(path) - 1 if path else 0,
            path_nodes      = ','.join(map(str, path)),
            n_attempts      = res['n_attempts'],
            success         = int(res['success']),
            epr_consumed    = res['epr_consumed'],
            route_fidelity  = route_fidelity,
            fidelity_expected = fidelity_expected,
            fidelity_delta  = fidelity_delta,
            # Path stats
            path_min_pswap  = path_min_pswap,
            path_mean_pswap = path_mean_pswap,
            path_max_pswap  = path_max_pswap,
            path_pswap_std  = path_pswap_std,
            n_malicious_on_path = n_mal,
            has_attacker    = has_attacker,
            # Janela temporal
            **wf,
            # Snapshot global
            global_success_rate  = global_success_rate,
            global_mean_attempts = global_mean_attempts,
            # Betweenness
            node_betweenness_src = bc_src,
            node_betweenness_dst = bc_dst,
            path_betweenness_max = bc_max,
            network_density      = network_density,
            # Labels
            label_binary      = cfg['label_binary'],
            label_attack_type = cfg['label_attack_type'],
            attack_intensity  = float(cfg['intensity']),
            n_attackers       = cfg['n_attackers'],
        )
        rows.append(row)

        # Atualizar trackers
        window_log[(src, tgt)].append(dict(
            success    = res['success'],
            n_attempts = res['n_attempts'],
            epr        = res['epr_consumed'],
            fidelity   = res['fidelity'],
            timeout    = res['timeout'],
        ))
        global_success.append(int(res['success']))
        global_attempts.append(res['n_attempts'])

    return pd.DataFrame(rows)


def run_scenario_and_save(cfg, dry_run=False):
    """Wrapper: executa cenário e salva CSV de partição."""
    if dry_run:
        cfg = dict(cfg)
        cfg['n_requests'] = min(cfg['n_requests'], 100)

    df = run_scenario(cfg)

    fname = f"scenario_{cfg['config_name']}_s{cfg['seed']:02d}.csv"
    fpath = os.path.join(PARTITIONS_DIR, fname)

    # Partição: todas as features + labels (sem path_nodes para reduzir tamanho)
    partition_cols = [c for c in df.columns if c != 'path_nodes']
    df[partition_cols].to_csv(fpath, index=False)

    return df


# ═══════════════════════════════════════════════════════════════════════════
# SEÇÃO 4 — REGISTRO DE CENÁRIOS
# ═══════════════════════════════════════════════════════════════════════════

def build_scenario_registry(dry_run=False):
    """
    Gera lista completa de dicts de configuração para todos os cenários.
    dry_run=True: usa apenas 1 seed por cenário.
    """
    n_runs = 1 if dry_run else N_RUNS
    scenarios = []

    def _add(cfg_base):
        for seed in range(n_runs):
            c = dict(cfg_base)
            c['seed'] = seed
            c['scenario_id'] = f"{cfg_base['config_name']}_s{seed:02d}"
            scenarios.append(c)

    # ── GRUPO A: Tráfego Normal ───────────────────────────────────────────
    _normal_base = dict(
        label_binary=0, label_attack_type=0, intensity=0.0, n_attackers=0,
        targeted=False, targeted_hub=False,
        metric_falsification=False, delta_fake=0.0,
        hub_attack=False, mixed_falsification=False,
    )

    _add(dict(**_normal_base, config_name='NORMAL_A',
              topology='grid', grid_rows=3, grid_cols=4, n_nodes=12,
              topo_param=0.0, p_swap_base=0.80, f_link=0.90, n_requests=1000))

    _add(dict(**_normal_base, config_name='NORMAL_B',
              topology='grid', grid_rows=3, grid_cols=4, n_nodes=12,
              topo_param=0.0, p_swap_base=0.60, f_link=0.90, n_requests=1000))

    _add(dict(**_normal_base, config_name='NORMAL_C',
              topology='grid', grid_rows=3, grid_cols=4, n_nodes=12,
              topo_param=0.0, p_swap_base=0.80, f_link=0.75, n_requests=1000))

    _add(dict(**_normal_base, config_name='NORMAL_D',
              topology='grid', grid_rows=3, grid_cols=4, n_nodes=12,
              topo_param=0.0, p_swap_base=0.80, f_link=0.90, n_requests=2000))

    _add(dict(**_normal_base, config_name='NORMAL_E',
              topology='grid', grid_rows=10, grid_cols=10, n_nodes=100,
              topo_param=0.0, p_swap_base=0.80, f_link=0.90, n_requests=1000))

    _add(dict(**_normal_base, config_name='NORMAL_F',
              topology='ba', n_nodes=50, topo_param=3.0,
              p_swap_base=0.80, f_link=0.90, n_requests=1000))

    _add(dict(**_normal_base, config_name='NORMAL_G',
              topology='er', n_nodes=50, topo_param=0.3,
              p_swap_base=0.80, f_link=0.90, n_requests=1000))

    # ── GRUPO B: Ataques — Grade 3×4 ─────────────────────────────────────
    _grid_base = dict(
        topology='grid', grid_rows=3, grid_cols=4, n_nodes=12, topo_param=0.0,
        p_swap_base=0.80, f_link=0.90, n_requests=1000, label_binary=1,
        targeted=False, targeted_hub=False,
        metric_falsification=False, delta_fake=0.0,
        hub_attack=False, mixed_falsification=False,
    )

    # BH-1: 1 atacante não-direcionado
    for eps in [0.2, 0.4, 0.6]:
        _add(dict(**_grid_base,
                  config_name=f'BH1_e{int(eps*100):02d}',
                  label_attack_type=1, n_attackers=1, intensity=eps))

    # BH-2: múltiplos atacantes não-direcionados
    for n_atk in [3, 5]:
        for eps in [0.2, 0.4, 0.6]:
            _add(dict(**_grid_base,
                      config_name=f'BH2_n{n_atk}_e{int(eps*100):02d}',
                      label_attack_type=2, n_attackers=n_atk, intensity=eps))

    # BH-3: direcionado ao nó de maior betweenness
    for eps in [0.2, 0.4, 0.6]:
        _add({**_grid_base,
              'config_name': f'BH3_e{int(eps*100):02d}',
              'label_attack_type': 3, 'n_attackers': 3, 'intensity': eps,
              'targeted': True, 'targeted_hub': True})

    # BH-4: falsificação de métricas
    for df_val in [0.05, 0.10, 0.15]:
        _add({**_grid_base,
              'config_name': f'BH4_df{int(df_val*100):02d}',
              'label_attack_type': 4, 'n_attackers': 2, 'intensity': 0.4,
              'metric_falsification': True, 'delta_fake': df_val})

    # BH-5: stealth (epsilon baixo)
    for eps in [0.05, 0.10, 0.15]:
        _add(dict(**_grid_base,
                  config_name=f'BH5_e{int(eps*100):02d}',
                  label_attack_type=5, n_attackers=3, intensity=eps))

    # BH-6: hub attack em BA n=50, m=3
    for eps in [0.2, 0.4, 0.6]:
        _add(dict(
            topology='ba', n_nodes=50, topo_param=3.0,
            p_swap_base=0.80, f_link=0.90, n_requests=1000, label_binary=1,
            config_name=f'BH6_e{int(eps*100):02d}',
            label_attack_type=6, n_attackers=1, intensity=eps,
            hub_attack=True,
            targeted=False, targeted_hub=False,
            metric_falsification=False, delta_fake=0.0, mixed_falsification=False,
        ))

    # BH-7: ataque misto (2 só P_swap, 1 também falsifica)
    _add({**_grid_base,
          'config_name': 'BH7',
          'label_attack_type': 7, 'n_attackers': 3, 'intensity': 0.4,
          'mixed_falsification': True, 'delta_fake': 0.10})

    # ── GRUPO C: Ataques em Topologias Variadas ───────────────────────────
    topo_variants = [
        ('BA_m1',  dict(topology='ba',   n_nodes=50, topo_param=1.0)),
        ('BA_m5',  dict(topology='ba',   n_nodes=50, topo_param=5.0)),
        ('ER_p01', dict(topology='er',   n_nodes=50, topo_param=0.1)),
        ('ER_p05', dict(topology='er',   n_nodes=50, topo_param=0.5)),
        ('GRID10', dict(topology='grid', n_nodes=100, topo_param=0.0,
                        grid_rows=10, grid_cols=10)),
    ]

    _attack_base_c = dict(
        p_swap_base=0.80, f_link=0.90, n_requests=1000, label_binary=1,
        targeted=False, targeted_hub=False,
        metric_falsification=False, delta_fake=0.0,
        hub_attack=False, mixed_falsification=False,
    )

    for topo_name, tv in topo_variants:
        # BH-1 em topologia variada
        for eps in [0.2, 0.4, 0.6]:
            _add(dict(**_attack_base_c, **tv,
                      config_name=f'BH1_{topo_name}_e{int(eps*100):02d}',
                      label_attack_type=1, n_attackers=1, intensity=eps))

        # BH-2 em topologia variada
        for n_atk in [3, 5]:
            for eps in [0.2, 0.4, 0.6]:
                _add(dict(**_attack_base_c, **tv,
                          config_name=f'BH2_{topo_name}_n{n_atk}_e{int(eps*100):02d}',
                          label_attack_type=2, n_attackers=n_atk, intensity=eps))

    return scenarios


# ═══════════════════════════════════════════════════════════════════════════
# SEÇÃO 5 — GERAÇÃO DE OUTPUTS
# ═══════════════════════════════════════════════════════════════════════════

def _col_description(col):
    """Retorna descrição textual de uma coluna para o metadata.json."""
    desc = {
        'req_id':               ('int',   'Índice global da requisição no cenário'),
        'scenario_id':          ('str',   'Identificador único do cenário + seed'),
        'topology':             ('str',   'Topologia: grid, ba, er'),
        'n_nodes':              ('int',   'Número de nós da rede'),
        'topo_param':           ('float', 'm (BA), p (ER) ou 0 (grid)'),
        'seed':                 ('int',   'Seed aleatória da run'),
        'config_name':          ('str',   'Nome da configuração de cenário'),
        'src_node':             ('int',   'Nó origem da requisição'),
        'dst_node':             ('int',   'Nó destino da requisição'),
        'path_length':          ('int',   'Número de hops no caminho (enlaces)'),
        'path_nodes':           ('str',   'Sequência de nós do caminho, separados por vírgula'),
        'n_attempts':           ('int',   'Tentativas até sucesso ou abandono'),
        'success':              ('int',   '1 = EPR criado com sucesso, 0 = falha'),
        'epr_consumed':         ('int',   'Total de pares EPR consumidos (incluindo retentativas)'),
        'route_fidelity':       ('float', 'Fidelidade do par EPR final (NaN se falhou)'),
        'fidelity_expected':    ('float', 'Fidelidade teórica do caminho escolhido'),
        'fidelity_delta':       ('float', 'route_fidelity − fidelity_expected (≈0 confirma indetectabilidade)'),
        'path_min_pswap':       ('float', 'Menor P_swap entre os repetidores intermediários do caminho'),
        'path_mean_pswap':      ('float', 'P_swap médio dos intermediários do caminho'),
        'path_max_pswap':       ('float', 'Maior P_swap entre os intermediários do caminho'),
        'path_pswap_std':       ('float', 'Desvio padrão de P_swap no caminho (alta std → possível atacante)'),
        'n_malicious_on_path':  ('int',   '[GROUND TRUTH] Nós maliciosos no caminho — não usar como feature'),
        'has_attacker':         ('int',   '[GROUND TRUTH] 1 se há atacante no caminho — não usar como feature'),
        'window_success_rate':  ('float', 'Taxa de sucesso nas últimas W=50 requisições src→dst'),
        'window_mean_attempts': ('float', 'Média de tentativas nas últimas W requisições src→dst'),
        'window_epr_rate':      ('float', 'Consumo médio de EPR nas últimas W requisições src→dst'),
        'window_fidelity_mean': ('float', 'Fidelidade média nas últimas W req bem-sucedidas src→dst'),
        'window_timeout_ratio': ('float', 'Proporção de timeouts nas últimas W req src→dst'),
        'global_success_rate':  ('float', 'Taxa de sucesso global acumulada até esta requisição'),
        'global_mean_attempts': ('float', 'Média de tentativas global acumulada até esta requisição'),
        'node_betweenness_src': ('float', 'Centralidade de intermediação do nó origem'),
        'node_betweenness_dst': ('float', 'Centralidade de intermediação do nó destino'),
        'path_betweenness_max': ('float', 'Maior betweenness entre os nós do caminho'),
        'network_density':      ('float', 'Densidade do grafo (areastas / máximo possível)'),
        'label_binary':         ('int',   '0 = tráfego normal, 1 = qualquer ataque BH'),
        'label_attack_type':    ('int',   '0=normal, 1=BH-untarg-single, 2=BH-untarg-multi, 3=BH-targeted, 4=BH-metric-falsif, 5=BH-stealth, 6=BH-hub, 7=BH-mixed'),
        'attack_intensity':     ('float', 'Epsilon do ataque (0.0 se normal)'),
        'n_attackers':          ('int',   'Número de nós atacantes (0 se normal)'),
    }
    return desc.get(col, ('unknown', col))


def generate_metadata_json(df_full, scenarios):
    """Gera dicionário de metadados e salva como JSON."""
    cols_meta = {}
    for col in df_full.columns:
        dtype, description = _col_description(col)
        cols_meta[col] = {
            'type': dtype,
            'description': description,
            'is_ground_truth': col in GROUND_TRUTH_COLS,
            'is_label': col in ('label_binary', 'label_attack_type',
                                'attack_intensity', 'n_attackers'),
        }

    # Distribuição de cenários
    unique_cfgs = {}
    seen = set()
    for s in scenarios:
        cn = s['config_name']
        if cn not in seen:
            seen.add(cn)
            unique_cfgs[cn] = {
                'topology':        s['topology'],
                'n_nodes':         s.get('n_nodes'),
                'topo_param':      s.get('topo_param'),
                'p_swap_base':     s['p_swap_base'],
                'f_link':          s['f_link'],
                'n_requests':      s['n_requests'],
                'label_binary':    s['label_binary'],
                'label_attack_type': s['label_attack_type'],
                'n_attackers':     s['n_attackers'],
                'intensity':       s['intensity'],
                'targeted':        s.get('targeted', False),
                'metric_falsification': s.get('metric_falsification', False),
                'hub_attack':      s.get('hub_attack', False),
                'mixed_falsification': s.get('mixed_falsification', False),
                'delta_fake':      s.get('delta_fake', 0.0),
                'n_seeds':         N_RUNS,
            }

    metadata = {
        'dataset_name':      DATASET_NAME,
        'version':           VERSION,
        'generation_date':   GENERATION_DATE,
        'citation':          CITATION,
        'simulator':         'MQNS + NetworkX (baseado em mqns_blackhole_attack.ipynb)',
        'total_rows':        len(df_full),
        'total_columns':     len(df_full.columns),
        'n_unique_scenarios': len(unique_cfgs),
        'n_seeds_per_scenario': N_RUNS,
        'window_size':       WINDOW_SIZE,
        'max_attempts':      MAX_ATTEMPTS,
        'ground_truth_columns': GROUND_TRUTH_COLS,
        'warning_ground_truth': (
            'As colunas n_malicious_on_path e has_attacker são ground truth '
            'do simulador. NÃO devem ser usadas como features em modelos de '
            'detecção — apenas para validação e análise.'
        ),
        'label_descriptions': {
            '0': 'normal',
            '1': 'BH-untargeted-single (1 atacante, não-direcionado)',
            '2': 'BH-untargeted-multi (múltiplos atacantes, não-direcionado)',
            '3': 'BH-targeted (direcionado a alvo de maior betweenness)',
            '4': 'BH-metric-falsification (falsifica fidelidade reportada)',
            '5': 'BH-stealth (epsilon muito baixo, fronteira de detecção)',
            '6': 'BH-hub-attack (ataca o hub de maior centralidade)',
            '7': 'BH-mixed (combina redução P_swap + falsificação)',
        },
        'label_distribution': (
            df_full.groupby('label_attack_type')
                   .size()
                   .rename('count')
                   .reset_index()
                   .to_dict(orient='records')
        ),
        'features': cols_meta,
        'scenarios': unique_cfgs,
    }

    fpath = os.path.join(OUTPUT_DIR, 'qnbench_bh_metadata.json')
    with open(fpath, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
    print(f"[OK] {fpath}")
    return metadata


def generate_stats_txt(df_full):
    """Gera relatório estatístico textual."""
    lines = []
    lines.append("=" * 72)
    lines.append(f"QNBench-BH v{VERSION} — Estatísticas Descritivas")
    lines.append(f"Gerado em: {GENERATION_DATE}")
    lines.append("=" * 72)
    lines.append(f"\nShape do dataset: {df_full.shape[0]:,} linhas × {df_full.shape[1]} colunas\n")

    # Distribuição de labels
    lines.append("── Distribuição de labels ──────────────────────────────────────────")
    lines.append("\nlabel_binary:")
    for val, cnt in df_full['label_binary'].value_counts().sort_index().items():
        pct = 100 * cnt / len(df_full)
        lines.append(f"  {val} : {cnt:>9,}  ({pct:6.2f}%)")

    lines.append("\nlabel_attack_type:")
    label_names = {
        0: 'normal', 1: 'BH-untarg-1atk', 2: 'BH-untarg-multi',
        3: 'BH-targeted', 4: 'BH-metric-falsif', 5: 'BH-stealth',
        6: 'BH-hub', 7: 'BH-mixed',
    }
    for val, cnt in df_full['label_attack_type'].value_counts().sort_index().items():
        pct = 100 * cnt / len(df_full)
        name = label_names.get(val, str(val))
        lines.append(f"  {val} ({name:<20}): {cnt:>9,}  ({pct:6.2f}%)")

    # Estatísticas por label_binary
    num_cols = [
        'path_length', 'n_attempts', 'success', 'epr_consumed',
        'route_fidelity', 'fidelity_delta',
        'path_min_pswap', 'path_pswap_std',
        'window_success_rate', 'window_timeout_ratio',
        'global_success_rate', 'global_mean_attempts',
    ]

    lines.append("\n── Estatísticas por label_binary ───────────────────────────────────")
    for label in [0, 1]:
        sub = df_full[df_full['label_binary'] == label]
        tag = 'NORMAL' if label == 0 else 'ATTACK'
        lines.append(f"\n  [{tag}] n={len(sub):,}")
        lines.append(f"  {'Feature':<28} {'mean':>10} {'std':>10} {'min':>10} {'max':>10}")
        lines.append(f"  {'-'*70}")
        for col in num_cols:
            if col not in df_full.columns:
                continue
            s = sub[col].dropna()
            if len(s) == 0:
                continue
            lines.append(f"  {col:<28} {s.mean():>10.4f} {s.std():>10.4f} "
                         f"{s.min():>10.4f} {s.max():>10.4f}")

    # Sumário por cenário
    lines.append("\n── Sumário por cenário ─────────────────────────────────────────────")
    header = (f"{'cenário':<32} {'n_linhas':>9} {'%label=1':>9} "
              f"{'mean_suc':>9} {'mean_fid':>10} {'mean_att':>9}")
    lines.append(header)
    lines.append('-' * len(header))

    for cn, grp in df_full.groupby('config_name'):
        n        = len(grp)
        pct_atk  = 100 * grp['label_binary'].mean()
        mean_suc = grp['success'].mean()
        mean_fid = grp['route_fidelity'].mean()
        mean_att = grp['n_attempts'].mean()
        lines.append(f"{cn:<32} {n:>9,} {pct_atk:>8.1f}% "
                     f"{mean_suc:>9.4f} {mean_fid:>10.4f} {mean_att:>9.4f}")

    # Correlação com label_binary
    lines.append("\n── Correlação de features com label_binary ─────────────────────────")
    corr_cols = [c for c in num_cols if c in df_full.columns and c != 'success']
    corr = (df_full[corr_cols + ['label_binary']]
            .dropna()
            .corr()['label_binary']
            .drop('label_binary')
            .sort_values(key=abs, ascending=False))
    for feat, val in corr.items():
        lines.append(f"  {feat:<32} {val:>+.4f}")

    text = '\n'.join(lines)
    fpath = os.path.join(OUTPUT_DIR, 'qnbench_bh_stats.txt')
    with open(fpath, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"[OK] {fpath}")
    return text


def run_validations(df_full):
    """Executa checks de qualidade e imprime relatório."""
    print("\n" + "=" * 60)
    print("VALIDAÇÕES DE QUALIDADE — QNBench-BH")
    print("=" * 60)
    ok = True

    # CHECK 1: NaN onde não deveria
    no_nan_cols = [c for c in df_full.columns
                   if c not in ('route_fidelity', 'fidelity_delta',
                                'window_success_rate', 'window_mean_attempts',
                                'window_epr_rate', 'window_fidelity_mean',
                                'window_timeout_ratio', 'global_success_rate',
                                'global_mean_attempts', 'path_nodes',
                                'path_min_pswap', 'path_mean_pswap',
                                'path_max_pswap', 'path_pswap_std',
                                'fidelity_expected')]
    fails = []
    for col in no_nan_cols:
        if col in df_full.columns and df_full[col].isna().any():
            fails.append(col)
    if fails:
        print(f"[FAIL] CHECK 1: NaN inesperado em: {fails}")
        ok = False
    else:
        print("[OK]  CHECK 1: Sem NaN inesperado nas colunas obrigatórias.")

    # CHECK 2: Normal tem label_binary == 0
    normal_bad = df_full[
        (df_full['label_attack_type'] == 0) & (df_full['label_binary'] != 0)
    ]
    if len(normal_bad) > 0:
        print(f"[FAIL] CHECK 2: {len(normal_bad)} linhas normais com label_binary != 0")
        ok = False
    else:
        print("[OK]  CHECK 2: label_binary=0 em 100% dos cenários normais.")

    # CHECK 3: fidelity_delta ≈ 0 (indetectabilidade)
    pure_bh = df_full[
        df_full['label_attack_type'].isin([1, 2, 5]) & (df_full['success'] == 1)
    ]['fidelity_delta'].dropna()
    if len(pure_bh) > 0:
        max_abs = pure_bh.abs().max()
        thr = 1e-9   # delta deve ser numericamente zero
        status = '[OK] ' if max_abs < thr else '[WARN]'
        print(f"{status} CHECK 3: max |fidelity_delta| em BH puros = {max_abs:.2e}"
              f" (threshold {thr:.0e})")
    else:
        print("[SKIP] CHECK 3: sem amostras BH puros bem-sucedidas.")

    # CHECK 4: window_timeout_ratio MAIOR em ataques
    wt_normal = df_full[df_full['label_binary'] == 0]['window_timeout_ratio'].dropna()
    wt_attack = df_full[df_full['label_binary'] == 1]['window_timeout_ratio'].dropna()
    if len(wt_normal) > 0 and len(wt_attack) > 0:
        mn, ma = wt_normal.mean(), wt_attack.mean()
        status = '[OK] ' if ma > mn else '[WARN]'
        print(f"{status} CHECK 4: window_timeout_ratio: "
              f"normal={mn:.4f}, attack={ma:.4f}")
    else:
        print("[SKIP] CHECK 4: dados insuficientes.")

    # CHECK 5: path_length por topologia
    for topo in df_full['topology'].unique():
        sub = df_full[df_full['topology'] == topo]['path_length'].dropna()
        if len(sub) > 0:
            print(f"[INFO] CHECK 5: path_length médio em {topo}: {sub.mean():.2f}")

    # CHECK 6: n_malicious_on_path > 0 → label_binary == 1
    inconsistent = df_full[
        (df_full['n_malicious_on_path'] > 0) & (df_full['label_binary'] != 1)
    ]
    if len(inconsistent) > 0:
        print(f"[FAIL] CHECK 6: {len(inconsistent)} linhas com n_malicious_on_path>0 "
              f"mas label_binary!=1")
        ok = False
    else:
        print("[OK]  CHECK 6: Consistência de ground truth verificada.")

    print("=" * 60)
    return ok


def create_output_files(df_full):
    """Salva todos os CSVs de output e gera arquivos derivados."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PARTITIONS_DIR, exist_ok=True)

    # Otimizar dtypes
    float32_cols = [c for c in df_full.select_dtypes('float64').columns]
    int16_cols   = [c for c in ['path_length', 'n_attempts', 'success',
                                'epr_consumed', 'label_binary',
                                'label_attack_type', 'n_attackers',
                                'has_attacker', 'n_malicious_on_path']
                    if c in df_full.columns]
    df_opt = df_full.copy()
    df_opt[float32_cols] = df_opt[float32_cols].astype('float32')
    df_opt[int16_cols]   = df_opt[int16_cols].astype('int16')

    # Full
    p = os.path.join(OUTPUT_DIR, 'qnbench_bh_full.csv')
    df_opt.to_csv(p, index=False)
    print(f"[OK] {p}  ({len(df_opt):,} linhas)")

    # Normal only
    df_norm = df_opt[df_opt['label_binary'] == 0]
    p = os.path.join(OUTPUT_DIR, 'qnbench_bh_normal.csv')
    df_norm.to_csv(p, index=False)
    print(f"[OK] {p}  ({len(df_norm):,} linhas)")

    # Attacks only
    df_atk = df_opt[df_opt['label_binary'] == 1]
    p = os.path.join(OUTPUT_DIR, 'qnbench_bh_attacks.csv')
    df_atk.to_csv(p, index=False)
    print(f"[OK] {p}  ({len(df_atk):,} linhas)")

    # Balanced (por label_attack_type)
    min_count = df_opt['label_attack_type'].value_counts().min()
    frames = []
    for lat, grp in df_opt.groupby('label_attack_type'):
        frames.append(grp.sample(n=min(min_count, len(grp)), random_state=0))
    df_bal = pd.concat(frames).sample(frac=1, random_state=0).reset_index(drop=True)
    p = os.path.join(OUTPUT_DIR, 'qnbench_bh_balanced.csv')
    df_bal.to_csv(p, index=False)
    print(f"[OK] {p}  ({len(df_bal):,} linhas, min_count={min_count:,} por classe)")

    # ── Vistas ────────────────────────────────────────────────────────────
    all_cols = list(df_opt.columns)

    # VISTA-QST
    qst_cols = [c for c in VISTA_QST_FEATURES if c in all_cols]
    df_qst = df_opt[qst_cols].copy()
    df_qst['vista'] = 'qst'
    p = os.path.join(OUTPUT_DIR, 'qnbench_bh_vista_qst.csv')
    df_qst.to_csv(p, index=False)
    print(f"[OK] {p}  ({len(df_qst.columns)} colunas)")

    # VISTA-QNT (todas exceto path_min_pswap)
    qnt_cols = [c for c in all_cols if c not in VISTA_QNT_ABSENT]
    df_qnt = df_opt[qnt_cols].copy()
    df_qnt['vista'] = 'qnt'
    p = os.path.join(OUTPUT_DIR, 'qnbench_bh_vista_qnt.csv')
    df_qnt.to_csv(p, index=False)
    print(f"[OK] {p}  ({len(df_qnt.columns)} colunas)")

    # VISTA-FULL
    df_vfull = df_opt.copy()
    df_vfull['vista'] = 'full'
    p = os.path.join(OUTPUT_DIR, 'qnbench_bh_vista_full.csv')
    df_vfull.to_csv(p, index=False)
    print(f"[OK] {p}  ({len(df_vfull.columns)} colunas)")

    return df_opt


# ═══════════════════════════════════════════════════════════════════════════
# SEÇÃO 6 — EXECUÇÃO PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Gera QNBench-BH v1.0')
    parser.add_argument('--jobs',    type=int, default=-1,
                        help='Número de jobs paralelos (-1 = todos os cores)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Teste rápido: 1 seed por cenário, 100 req/run')
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR,    exist_ok=True)
    os.makedirs(PARTITIONS_DIR, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {DATASET_NAME} v{VERSION} — Geração de Dataset")
    print(f"  {GENERATION_DATE}")
    print(f"{'='*60}\n")

    # Construir registro de cenários
    scenarios = build_scenario_registry(dry_run=args.dry_run)
    print(f"Total de runs a executar: {len(scenarios):,}")
    n_unique = len(set(s['config_name'] for s in scenarios))
    print(f"Cenários únicos: {n_unique}  ×  {N_RUNS if not args.dry_run else 1} seeds\n")

    # Executar cenários
    t0 = datetime.now()

    if HAS_JOBLIB and args.jobs != 1:
        n_jobs = args.jobs if args.jobs > 0 else -1
        print(f"Executando em paralelo (n_jobs={n_jobs})…")
        dfs = Parallel(n_jobs=n_jobs, verbose=5, backend='loky')(
            delayed(run_scenario_and_save)(cfg, dry_run=args.dry_run)
            for cfg in scenarios
        )
    else:
        print("Executando sequencialmente…")
        dfs = []
        for i, cfg in enumerate(scenarios):
            print(f"  [{i+1}/{len(scenarios)}] {cfg['scenario_id']}")
            dfs.append(run_scenario_and_save(cfg, dry_run=args.dry_run))

    elapsed = (datetime.now() - t0).total_seconds()
    print(f"\nSimulação concluída em {elapsed:.1f}s  "
          f"({elapsed/60:.1f} min)\n")

    # Concatenar e salvar
    print("Consolidando DataFrames…")
    df_full = pd.concat(dfs, ignore_index=True)
    print(f"Dataset completo: {len(df_full):,} linhas × {len(df_full.columns)} colunas")

    print("\nSalvando arquivos de output…")
    df_opt = create_output_files(df_full)

    print("\nGerando metadata.json…")
    generate_metadata_json(df_opt, scenarios)

    print("\nGerando stats.txt…")
    generate_stats_txt(df_opt)

    print("\nExecutando validações…")
    run_validations(df_opt)

    print(f"\n{'='*60}")
    print(f"  Dataset QNBench-BH v{VERSION} gerado com sucesso!")
    print(f"  Output em: {os.path.abspath(OUTPUT_DIR)}/")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
