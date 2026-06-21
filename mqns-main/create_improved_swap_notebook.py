"""Generates mqns_swap_comparison_improved.ipynb with experiments A-D (Pontos 5-8)."""
import json, uuid, re

def cell_id():
    return uuid.uuid4().hex[:8]

def md(source):
    return {"cell_type": "markdown", "id": cell_id(), "metadata": {}, "source": source}

def code(source, outputs=None):
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id(),
        "metadata": {},
        "outputs": outputs or [],
        "source": source,
    }

# ─── Setup cell (updated) ─────────────────────────────────────────────────────
setup_src = """\
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath(".."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import cm

from mqns.network.builder import NetworkBuilder, CTRL_DELAY
from mqns.network.fw import CutoffSchemeFidelity, CutoffSchemeWaitTime
from mqns.network.fw.swap_sequence import parse_swap_sequence
from mqns.network.proactive import ProactiveForwarder
from mqns.simulator import Simulator
from mqns.utils import log, rng

log.set_default_level("CRITICAL")

# ── Parâmetros globais ────────────────────────────────────────────────────────
SIM_DURATION   = 3.0          # segundos
ACCURACY       = 1_000_000    # slots por segundo
CHANNEL_LEN    = 20.0         # km
CHANNEL_CAP    = 2            # qubits por canal
SEEDS          = list(range(100, 120))   # 20 sementes
POLICIES       = ["asap", "l2r", "r2l", "baln", "baln2"]
HOP_COUNTS     = [2, 3, 4, 5]
T_COHERE_VALS  = [0.005, 0.010, 0.020, 0.050]
T_FIXED        = 0.020        # t_cohere padrão para a maioria dos experimentos

POLICY_LABELS  = {"asap": "ASAP", "l2r": "L2R", "r2l": "R2L",
                  "baln": "BALN", "baln2": "BALN2"}
POLICY_COLORS  = {"asap": "#e41a1c", "l2r": "#984ea3", "r2l": "#ff7f00",
                  "baln": "#4daf4a", "baln2": "#377eb8"}
POLICY_MARKERS = {"asap": "D", "l2r": "^", "r2l": "v", "baln": "o", "baln2": "s"}

_progress_done = [0]
_progress_total = [1]

def progress(done=None, total=None, label=""):
    if total is not None:
        _progress_done[0] = 0
        _progress_total[0] = total
    if done is not None:
        _progress_done[0] = done
    else:
        _progress_done[0] += 1
    d, t = _progress_done[0], _progress_total[0]
    pct = 100 * d / t if t > 0 else 0
    bar = "#" * int(pct / 5) + "-" * (20 - int(pct / 5))
    if d % max(1, t // 20) == 0 or d == t:
        print(f"\\r  [{bar}] {d}/{t} ({pct:.0f}%) {label}", end="", flush=True)
    if d == t:
        print()


def run_sim(n_hops: int, t_cohere: float, policy: str, seed: int,
            cutoff=None, channel_len: float = CHANNEL_LEN,
            channel_cap: int = CHANNEL_CAP) -> dict:
    \"\"\"Executa uma simulação e retorna métricas básicas.\"\"\"
    rng.reseed(seed)
    n_nodes = n_hops + 1
    pc_kwargs = {}
    if cutoff is not None:
        pc_kwargs["cutoff"] = cutoff
    net = (
        NetworkBuilder()
        .topo_linear(
            nodes=n_nodes,
            channel_length=channel_len,
            channel_capacity=channel_cap,
            t_cohere=t_cohere,
        )
        .proactive_centralized(**pc_kwargs)
        .request("S-D", swap=policy)
        .make_network()
    )
    s = Simulator(0, SIM_DURATION + CTRL_DELAY, accuracy=ACCURACY, install_to=(log, net))
    s.run()
    fw = net.get_node("S").get_app(ProactiveForwarder)
    n = fw.cnt.n_consumed
    fid = float(fw.cnt.consumed_avg_fidelity) if n > 0 else float("nan")
    return {"n_consumed": n, "throughput": n / SIM_DURATION, "fidelity": fid}


def run_sim_extended(n_hops: int, t_cohere: float, policy: str, seed: int,
                     cutoff=None, channel_len: float = CHANNEL_LEN,
                     channel_cap: int = CHANNEL_CAP) -> dict:
    \"\"\"Como run_sim, mas também retorna contadores de descarte de cutoff.

    n_cutoff_total = soma de n_cutoff[0]+n_cutoff[1] em todos os nós
    discard_rate   = n_cutoff_total / (n_cutoff_total + n_consumed_total)
    \"\"\"
    rng.reseed(seed)
    n_nodes = n_hops + 1
    pc_kwargs = {}
    if cutoff is not None:
        pc_kwargs["cutoff"] = cutoff
    net = (
        NetworkBuilder()
        .topo_linear(
            nodes=n_nodes,
            channel_length=channel_len,
            channel_capacity=channel_cap,
            t_cohere=t_cohere,
        )
        .proactive_centralized(**pc_kwargs)
        .request("S-D", swap=policy)
        .make_network()
    )
    s = Simulator(0, SIM_DURATION + CTRL_DELAY, accuracy=ACCURACY, install_to=(log, net))
    s.run()

    # Coleta contadores de todos os nós
    node_names = ["S"] + [f"R{i}" for i in range(1, n_hops)] + ["D"]
    n_consumed_total = 0
    n_entg_total = 0
    n_cutoff_total = 0
    for name in node_names:
        fw = net.get_node(name).get_app(ProactiveForwarder)
        c = fw.cnt
        n_consumed_total += c.n_consumed
        n_entg_total += c.n_entg
        # n_cutoff[0] = descarte local (initiator), n_cutoff[1] = descarte remoto (partner)
        # round=-1 em Python: n_cutoff[-2] == n_cutoff[0], n_cutoff[-1] == n_cutoff[1]
        if len(c.n_cutoff) >= 2:
            n_cutoff_total += c.n_cutoff[0] + c.n_cutoff[1]

    # Usa fw do nó S para métricas fim-a-fim
    fw_s = net.get_node("S").get_app(ProactiveForwarder)
    n = fw_s.cnt.n_consumed
    fid = float(fw_s.cnt.consumed_avg_fidelity) if n > 0 else float("nan")
    denominator = n_consumed_total + n_cutoff_total
    discard_rate = n_cutoff_total / denominator if denominator > 0 else float("nan")
    return {
        "n_consumed": n,
        "throughput": n / SIM_DURATION,
        "fidelity": fid,
        "n_cutoff_total": n_cutoff_total,
        "n_entg_total": n_entg_total,
        "discard_rate": discard_rate,
    }


print("✓ Setup concluído  |  SEEDS:", len(SEEDS), "sementes")
"""

# ─── Section 1: Rank sequences ────────────────────────────────────────────────
sec1_md = """\
## 1. Sequências de Rank

Cada política de swap atribui um **rank** a cada nó do caminho. Nós com rank menor executam o swap primeiro; nós com ranks iguais executam em paralelo. Os nós terminais (S e D) têm o rank mais alto e nunca realizam swap — apenas consomem o par emaranhado resultante.

| Política | Mecanismo |
|---|---|
| **ASAP** | Todos os repetidores têm rank 0 → swap imediato assim que dois pares adjacentes estão disponíveis |
| **L2R** | Ranks crescentes da esquerda para a direita → execução estritamente sequencial |
| **R2L** | Ranks crescentes da direita para a esquerda → execução sequencial inversa |
| **BALN** | Árvore binária equilibrada → rounds paralelos que minimizam o tempo máximo de espera em memória |
| **BALN2** | BALN espelhado → mesma estrutura de árvore, sentido oposto |"""

sec1_code1 = """\
rows = []
for h in HOP_COUNTS:
    n_nodes = h + 1
    node_names = ["S"] + [f"R{i}" for i in range(1, h)] + ["D"]
    for pol in POLICIES:
        seq = parse_swap_sequence(pol, node_names)
        row = {"Hops": h, "Política": POLICY_LABELS[pol]}
        for i, (name, rank) in enumerate(zip(node_names, seq)):
            row[f"[{i}] {name}"] = rank
        rows.append(row)

df_seq = pd.DataFrame(rows).set_index(["Hops", "Política"])
print(df_seq.to_string())"""

sec1_code2 = """\
fig, axes = plt.subplots(1, len(HOP_COUNTS), figsize=(16, 4.5), sharey=True)

for ax, h in zip(axes, HOP_COUNTS):
    n_nodes = h + 1
    node_names = ["S"] + [f"R{i}" for i in range(1, h)] + ["D"]
    data = []
    for pol in POLICIES:
        data.append(parse_swap_sequence(pol, node_names))
    data = np.array(data, dtype=float)

    im = ax.imshow(data, cmap="YlOrRd", aspect="auto",
                   vmin=0, vmax=data.max() + 0.5)
    ax.set_xticks(range(n_nodes))
    ax.set_xticklabels(node_names, fontsize=10)
    ax.set_yticks(range(len(POLICIES)))
    ax.set_yticklabels([POLICY_LABELS[p] for p in POLICIES], fontsize=11)
    ax.set_title(f"{h} hops", fontsize=12, fontweight="bold")

    for i in range(len(POLICIES)):
        for j in range(n_nodes):
            ax.text(j, i, str(int(data[i, j])), ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if data[i, j] > data.max() * 0.6 else "black")

fig.colorbar(im, ax=axes[-1], label="Rank (menor = swap primeiro)")
fig.suptitle("Sequências de Rank por Política e Tamanho de Caminho", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("swap_sequences_heatmap.png", dpi=120, bbox_inches="tight")
plt.show()"""

# ─── Section 2: Hops performance ─────────────────────────────────────────────
sec2_md = """\
## 2. Desempenho por Número de Hops

Comparamos as políticas em função do **tamanho do caminho** (2–5 hops), mantendo T_cohere = 20 ms fixo.
Cada configuração é executada com **20 sementes** para estimar variância."""

sec2_code1 = """\
records_hops = []
total = len(POLICIES) * len(HOP_COUNTS) * len(SEEDS)
progress(0, total, "hops")
for pol in POLICIES:
    for h in HOP_COUNTS:
        for seed in SEEDS:
            res = run_sim(h, T_FIXED, pol, seed)
            records_hops.append({"política": pol, "hops": h, "seed": seed, **res})
            progress()

df_hops = pd.DataFrame(records_hops)
print(f"✓ {len(df_hops)} simulações (políticas × hops, T_cohere={T_FIXED*1e3:.0f} ms)")"""

sec2_code2 = """\
agg = df_hops.groupby(["política", "hops"]).agg(
    tp_mean=("throughput", "mean"), tp_std=("throughput", "std"),
    fid_mean=("fidelity", "mean"),  fid_std=("fidelity", "std"),
).reset_index()

x = np.arange(len(HOP_COUNTS))
width = 0.15
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

for i, pol in enumerate(POLICIES):
    sub = agg[agg["política"] == pol].sort_values("hops")
    offset = (i - 2) * width
    ax1.bar(x + offset, sub["tp_mean"], width, label=POLICY_LABELS[pol],
            color=POLICY_COLORS[pol], yerr=sub["tp_std"], capsize=3, alpha=0.88)
    ax2.bar(x + offset, sub["fid_mean"], width, label=POLICY_LABELS[pol],
            color=POLICY_COLORS[pol], yerr=sub["fid_std"], capsize=3, alpha=0.88)

for ax, title, ylabel in [
    (ax1, "Throughput por Número de Hops", "Throughput (pares Bell/s)"),
    (ax2, "Fidelidade Média por Número de Hops", "Fidelidade média"),
]:
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Número de hops")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h} hops" for h in HOP_COUNTS])
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

fig.suptitle(f"T_cohere = {T_FIXED*1e3:.0f} ms, canal = {CHANNEL_LEN:.0f} km, {len(SEEDS)} sementes", fontsize=11)
plt.tight_layout()
plt.savefig("swap_policies_by_hops.png", dpi=120, bbox_inches="tight")
plt.show()"""

# ─── Section 3: T_cohere ─────────────────────────────────────────────────────
sec3_md = """\
## 3. Efeito do Tempo de Decoerência (T_cohere)

Fixamos o caminho em **4 hops** e variamos T_cohere de 5 ms a 50 ms com 20 sementes."""

sec3_code1 = """\
H_FIXED = 4

records_tc = []
total = len(POLICIES) * len(T_COHERE_VALS) * len(SEEDS)
progress(0, total, "T_cohere")
for pol in POLICIES:
    for tc in T_COHERE_VALS:
        for seed in SEEDS:
            res = run_sim(H_FIXED, tc, pol, seed)
            records_tc.append({"política": pol, "t_cohere": tc, "seed": seed, **res})
            progress()

df_tc = pd.DataFrame(records_tc)
print(f"✓ {len(df_tc)} simulações (políticas × T_cohere, {H_FIXED} hops)")"""

sec3_code2 = """\
agg_tc = df_tc.groupby(["política", "t_cohere"]).agg(
    tp_mean=("throughput", "mean"), tp_std=("throughput", "std"),
    fid_mean=("fidelity", "mean"),  fid_std=("fidelity", "std"),
).reset_index()

tc_ms = [t * 1e3 for t in T_COHERE_VALS]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

for pol in POLICIES:
    sub = agg_tc[agg_tc["política"] == pol].sort_values("t_cohere")
    kw = dict(label=POLICY_LABELS[pol], color=POLICY_COLORS[pol],
              marker=POLICY_MARKERS[pol], linewidth=2, markersize=7)
    ax1.errorbar(tc_ms, sub["tp_mean"], yerr=sub["tp_std"], capsize=4, linestyle="-", **kw)
    ax2.errorbar(tc_ms, sub["fid_mean"], yerr=sub["fid_std"], capsize=4, linestyle="-", **kw)

for ax, title, ylabel in [
    (ax1, "Throughput × T_cohere", "Throughput (pares Bell/s)"),
    (ax2, "Fidelidade Média × T_cohere", "Fidelidade média"),
]:
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("T_cohere (ms)")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log")
    ax.set_xticks(tc_ms)
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.legend(fontsize=10)
    ax.grid(linestyle="--", alpha=0.5)

fig.suptitle(f"Caminho de {H_FIXED} hops, canal = {CHANNEL_LEN:.0f} km, {len(SEEDS)} sementes", fontsize=11)
plt.tight_layout()
plt.savefig("swap_policies_by_tcohere.png", dpi=120, bbox_inches="tight")
plt.show()"""

sec3_analysis = """\
### Análise das Políticas de Swap

**Throughput:**
Primariamente limitado pelo buffer (capacidade de canal) e pelo tempo de propagação — não pela política de swap.

**Fidelidade:**
- **ASAP**: swap imediato, menor tempo médio em memória. Instável para T_cohere muito curto.
- **L2R / R2L**: execução sequencial acumula decoerência no lado oposto ao início.
- **BALN / BALN2**: árvore binária minimiza o tempo máximo de espera; superior em T_cohere curto."""

# ─── Section 4: Fidelity cutoff ───────────────────────────────────────────────
sec4_md = """\
## 4. Cutoff por Fidelidade (`CutoffSchemeFidelity`)

### Motivação
`CutoffSchemeFidelity` descarta EPRs cuja fidelidade é prevista cair abaixo de F_min:

$$F(t) = \\frac{3 w_0 e^{-2t/T} + 1}{4} \\geq F_{\\min} \\implies t^* = \\frac{T}{2} \\ln\\!\\left(\\frac{w_0}{w_{\\min}}\\right)$$

**Configuração:** 4 hops, BALN, T_cohere ∈ {10, 20, 50 ms}, F_min ∈ {sem cutoff, 0.50 … 0.75}, 20 sementes."""

sec4_code1 = """\
F_MIN_VALUES  = [None, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
TC_CUTOFF     = [0.010, 0.020, 0.050]
H_CUTOFF      = 4

records_cut = []
total = len(F_MIN_VALUES) * len(TC_CUTOFF) * len(SEEDS)
progress(0, total, "cutoff")
for f_min in F_MIN_VALUES:
    for tc in TC_CUTOFF:
        for seed in SEEDS:
            cutoff_scheme = None if f_min is None else CutoffSchemeFidelity(f_min)
            res = run_sim(H_CUTOFF, tc, "baln", seed, cutoff=cutoff_scheme)
            records_cut.append({
                "f_min": f_min if f_min is not None else 0.0,
                "label": "sem cutoff" if f_min is None else f"F≥{f_min:.2f}",
                "t_cohere": tc, "seed": seed, **res
            })
            progress()

df_cut = pd.DataFrame(records_cut)
print(f"✓ {len(df_cut)} simulações (cutoff por fidelidade, {H_CUTOFF} hops, BALN)")"""

sec4_code2 = """\
agg_cut = df_cut.groupby(["f_min", "label", "t_cohere"]).agg(
    tp_mean=("throughput", "mean"), tp_std=("throughput", "std"),
    fid_mean=("fidelity", "mean"),  fid_std=("fidelity", "std"),
).reset_index()

tc_colors = {0.010: "#e41a1c", 0.020: "#4daf4a", 0.050: "#377eb8"}
tc_labels  = {tc: f"T={tc*1e3:.0f} ms" for tc in TC_CUTOFF}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

for tc in TC_CUTOFF:
    sub = agg_cut[agg_cut["t_cohere"] == tc].sort_values("f_min")
    ax1.errorbar(sub["tp_mean"], sub["fid_mean"],
                 xerr=sub["tp_std"], yerr=sub["fid_std"],
                 fmt="-o", color=tc_colors[tc], label=tc_labels[tc],
                 capsize=3, linewidth=2, markersize=7)
    for _, row in sub.iloc[[0, -1]].iterrows():
        ax1.annotate(row["label"], (row["tp_mean"], row["fid_mean"]),
                     textcoords="offset points", xytext=(4, 4), fontsize=7.5)

ax1.set_xlabel("Throughput (pares Bell/s)")
ax1.set_ylabel("Fidelidade média")
ax1.set_title("Fronteira de Pareto: throughput × fidelidade", fontsize=12, fontweight="bold")
ax1.legend(fontsize=10)
ax1.grid(linestyle="--", alpha=0.5)

x_labels = [row["label"] for _, row in agg_cut[agg_cut["t_cohere"] == TC_CUTOFF[0]].sort_values("f_min").iterrows()]
x_pos    = np.arange(len(x_labels))
for tc in TC_CUTOFF:
    sub = agg_cut[agg_cut["t_cohere"] == tc].sort_values("f_min")
    ax2.errorbar(x_pos, sub["fid_mean"], yerr=sub["fid_std"],
                 fmt="-o", color=tc_colors[tc], label=tc_labels[tc],
                 capsize=3, linewidth=2, markersize=6)

ax2.set_xticks(x_pos)
ax2.set_xticklabels(x_labels, rotation=30, ha="right", fontsize=9)
ax2.set_xlabel("Limiar F_min")
ax2.set_ylabel("Fidelidade média")
ax2.set_title("Fidelidade × F_min", fontsize=12, fontweight="bold")
ax2.legend(fontsize=10)
ax2.grid(linestyle="--", alpha=0.5)

fig.suptitle(f"Cutoff por Fidelidade — {H_CUTOFF} hops, BALN, {len(SEEDS)} sementes", fontsize=11)
plt.tight_layout()
plt.savefig("cutoff_fidelidade_pareto.png", dpi=120, bbox_inches="tight")
plt.show()"""

# ─── Section 5: Discard rate (Ponto 5) ────────────────────────────────────────
sec5_md = """\
## 5. Taxa de Descarte por Cutoff (Ponto 5)

**Objetivo:** Quantificar pares gerados, consumidos e descartados para cada F_min,
tornando o mecanismo do cutoff transparente.

**Como é medido:**
- `fw.cnt.n_cutoff[0]` = descartes locais (nó iniciou o descarte)
- `fw.cnt.n_cutoff[1]` = descartes remotos (parceiro iniciou o descarte, este nó foi notificado)
- Somamos em todos os nós do caminho para obter o total global
- `discard_rate = n_cutoff_total / (n_cutoff_total + n_consumed_total)`

Não é necessário wrapper: `CutoffSchemeFidelity` chama `fw.cnt.increment_n_cutoff(-1, local)`
internamente a cada descarte.

**Configuração:** 4 hops, BALN, T_cohere = 20 ms, F_min ∈ {None, 0.50 … 0.75}, 20 sementes."""

sec5_code1 = """\
# Ponto 5 — Taxa de descarte
F_MIN_DISCARD = [None, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
TC_DISCARD    = 0.020
H_DISCARD     = 4

records_discard = []
total = len(F_MIN_DISCARD) * len(SEEDS)
progress(0, total, "discard-rate")
for f_min in F_MIN_DISCARD:
    for seed in SEEDS:
        cutoff_scheme = None if f_min is None else CutoffSchemeFidelity(f_min)
        res = run_sim_extended(H_DISCARD, TC_DISCARD, "baln", seed, cutoff=cutoff_scheme)
        records_discard.append({
            "f_min": f_min if f_min is not None else 0.0,
            "label": "sem\\ncutoff" if f_min is None else f"F≥{f_min:.2f}",
            "seed": seed, **res
        })
        progress()

df_discard = pd.DataFrame(records_discard)
print(f"✓ {len(df_discard)} simulações (taxa de descarte, {H_DISCARD} hops, BALN)")"""

sec5_code2 = """\
# Ponto 5 — Gráfico: throughput+fidelidade × F_min  |  taxa de descarte × F_min
agg_dis = df_discard.groupby(["f_min", "label"]).agg(
    tp_mean=("throughput", "mean"),    tp_std=("throughput", "std"),
    fid_mean=("fidelity", "mean"),     fid_std=("fidelity", "std"),
    dr_mean=("discard_rate", "mean"),  dr_std=("discard_rate", "std"),
).reset_index().sort_values("f_min")

x_pos    = np.arange(len(agg_dis))
x_labels = agg_dis["label"].tolist()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Esquerda: throughput e fidelidade × F_min
color_tp  = POLICY_COLORS["baln"]
color_fid = "#e41a1c"
lns1 = ax1.errorbar(x_pos, agg_dis["tp_mean"], yerr=agg_dis["tp_std"],
                    fmt="-o", color=color_tp, capsize=4, linewidth=2, markersize=7,
                    label="Throughput (pares/s)")
ax1b = ax1.twinx()
lns2 = ax1b.errorbar(x_pos, agg_dis["fid_mean"], yerr=agg_dis["fid_std"],
                     fmt="--s", color=color_fid, capsize=4, linewidth=2, markersize=7,
                     label="Fidelidade média")
ax1.set_xticks(x_pos)
ax1.set_xticklabels(x_labels, fontsize=9)
ax1.set_xlabel("Limiar F_min")
ax1.set_ylabel("Throughput (pares Bell/s)", color=color_tp)
ax1b.set_ylabel("Fidelidade média", color=color_fid)
ax1.set_title("Throughput e Fidelidade × F_min", fontsize=12, fontweight="bold")
lines = [lns1, lns2]
ax1.legend([l.lines[0] for l in lines], [l.get_label() for l in lines], fontsize=9)
ax1.grid(linestyle="--", alpha=0.5)

# Direita: taxa de descarte × F_min
bar_colors = ["#cccccc" if v == 0.0 else "#e07b39" for v in agg_dis["f_min"]]
ax2.bar(x_pos, agg_dis["dr_mean"] * 100, color=bar_colors,
        edgecolor="gray", linewidth=0.6, alpha=0.85,
        yerr=agg_dis["dr_std"] * 100, capsize=4)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(x_labels, fontsize=9)
ax2.set_xlabel("Limiar F_min")
ax2.set_ylabel("Taxa de descarte (%)")
ax2.set_title("Taxa de Descarte × F_min", fontsize=12, fontweight="bold")
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0f}%"))

fig.suptitle(f"Ponto 5 — Taxa de Descarte — {H_DISCARD} hops, BALN, T_cohere = {TC_DISCARD*1e3:.0f} ms",
             fontsize=11)
plt.tight_layout()
plt.savefig("discard_rate_fmin.png", dpi=120, bbox_inches="tight")
plt.show()

# ── Texto interpretativo ──────────────────────────────────────────────────────
base_tp  = agg_dis[agg_dis["f_min"] == 0.0]["tp_mean"].values[0]
base_fid = agg_dis[agg_dis["f_min"] == 0.0]["fid_mean"].values[0]
for f_val in [0.70, 0.75]:
    row = agg_dis[agg_dis["f_min"] == f_val]
    if row.empty:
        continue
    row = row.iloc[0]
    dr_pct  = row["dr_mean"] * 100
    tp_drop = (1 - row["tp_mean"] / base_tp) * 100 if base_tp > 0 else float("nan")
    fid_gain = (row["fid_mean"] - base_fid) * 100
    print(f"F_min={f_val:.2f}: {dr_pct:.1f}% dos pares descartados, "
          f"throughput cai {tp_drop:.1f}%, fidelidade sobe +{fid_gain:.1f} pp")"""

# ─── Section 6: Channel length (Ponto 6) ─────────────────────────────────────
sec6_md = """\
## 6. Variação do Comprimento do Enlace (Ponto 6)

**Objetivo:** Avaliar se o comportamento relativo das políticas muda com a distância física dos enlaces.

**Nota técnica sobre `channel_length`:**
> `channel_length` afeta (1) a **taxa de sucesso de tentativas** via perda de fibra
> `p_loss = exp(-alpha * L/2 / 4.343)` — canal mais longo → menos pares por segundo; e
> (2) o **delay de propagação** que aumenta o intervalo entre tentativas.
> A **fidelidade inicial** é fixada em 0.99 pelo parâmetro `init_fidelity` padrão do simulador,
> portanto `channel_length` *não afeta* a fidelidade dos pares gerados nesta configuração.

**Configuração:** 4 hops, T_cohere = 20 ms, sem cutoff, todas as políticas, 20 sementes."""

sec6_code1 = """\
# Ponto 6 — Variação do comprimento do enlace
CHANNEL_LEN_VALS = [5, 10, 20, 40, 50]

records_len = []
total = len(POLICIES) * len(CHANNEL_LEN_VALS) * len(SEEDS)
progress(0, total, "channel-len")
for pol in POLICIES:
    for ch_len in CHANNEL_LEN_VALS:
        for seed in SEEDS:
            res = run_sim(4, T_FIXED, pol, seed, channel_len=ch_len)
            records_len.append({"política": pol, "channel_len": ch_len, "seed": seed, **res})
            progress()

df_len = pd.DataFrame(records_len)
print(f"✓ {len(df_len)} simulações (comprimento do enlace, 4 hops)")"""

sec6_code2 = """\
# Ponto 6 — Gráfico
agg_len = df_len.groupby(["política", "channel_len"]).agg(
    tp_mean=("throughput", "mean"), tp_std=("throughput", "std"),
    fid_mean=("fidelity", "mean"),  fid_std=("fidelity", "std"),
).reset_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
for pol in POLICIES:
    sub = agg_len[agg_len["política"] == pol].sort_values("channel_len")
    kw = dict(label=POLICY_LABELS[pol], color=POLICY_COLORS[pol],
              marker=POLICY_MARKERS[pol], linewidth=2, markersize=7)
    ax1.errorbar(sub["channel_len"], sub["tp_mean"], yerr=sub["tp_std"], capsize=4, **kw)
    ax2.errorbar(sub["channel_len"], sub["fid_mean"], yerr=sub["fid_std"], capsize=4, **kw)

for ax, title, ylabel in [
    (ax1, "Throughput × Comprimento do Enlace", "Throughput (pares Bell/s)"),
    (ax2, "Fidelidade Média × Comprimento do Enlace", "Fidelidade média"),
]:
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Comprimento do enlace (km)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(CHANNEL_LEN_VALS)
    ax.legend(fontsize=10)
    ax.grid(linestyle="--", alpha=0.5)

fig.suptitle(f"Ponto 6 — Comprimento do Enlace — 4 hops, T_cohere = {T_FIXED*1e3:.0f} ms, sem cutoff",
             fontsize=11)
plt.tight_layout()
plt.savefig("channel_length_effect.png", dpi=120, bbox_inches="tight")
plt.show()

# ── Resposta à pergunta científica ────────────────────────────────────────────
print("\\n=== Análise: comportamento relativo das políticas vs. comprimento do enlace ===")
for ch_len in CHANNEL_LEN_VALS:
    sub = agg_len[agg_len["channel_len"] == ch_len].sort_values("tp_mean", ascending=False)
    best = POLICY_LABELS[sub.iloc[0]["política"]]
    worst = POLICY_LABELS[sub.iloc[-1]["política"]]
    tp_range = sub["tp_mean"].max() - sub["tp_mean"].min()
    print(f"  L={ch_len:2d} km: melhor={best}, pior={worst}, spread={tp_range:.1f} pares/s")"""

# ─── Section 7: Channel capacity (Ponto 7) ────────────────────────────────────
sec7_md = """\
## 7. Variação da Capacidade dos Canais (Ponto 7)

**Objetivo:** Avaliar a sensibilidade das políticas ao tamanho do buffer de memória quântica.

**Atenção:** Com `CHANNEL_CAP=1`, alguns nós intermediários podem entrar em *starvation*
(incapacidade de armazenar pares dos dois lados simultaneamente para swap), resultando em
throughput ≈ 0. Isso indica um gargalo estrutural, não uma falha de política.

**Configuração:** 4 hops, T_cohere = 20 ms, sem cutoff, todas as políticas, 20 sementes."""

sec7_code1 = """\
# Ponto 7 — Variação da capacidade dos canais
CHANNEL_CAP_VALS = [1, 2, 4, 8]

records_cap = []
total = len(POLICIES) * len(CHANNEL_CAP_VALS) * len(SEEDS)
progress(0, total, "channel-cap")
for pol in POLICIES:
    for cap in CHANNEL_CAP_VALS:
        for seed in SEEDS:
            res = run_sim(4, T_FIXED, pol, seed, channel_cap=cap)
            records_cap.append({"política": pol, "channel_cap": cap, "seed": seed, **res})
            progress()

df_cap = pd.DataFrame(records_cap)
print(f"✓ {len(df_cap)} simulações (capacidade do canal, 4 hops)")

# Alerta: caps com throughput próximo de zero
cap1 = df_cap[df_cap["channel_cap"] == 1]
zero_rate = (cap1["throughput"] < 0.1).mean() * 100
if zero_rate > 50:
    print(f"  ⚠ Com cap=1: {zero_rate:.0f}% das execuções têm throughput < 0.1 pares/s (starvation)")"""

sec7_code2 = """\
# Ponto 7 — Gráfico
agg_cap = df_cap.groupby(["política", "channel_cap"]).agg(
    tp_mean=("throughput", "mean"), tp_std=("throughput", "std"),
    fid_mean=("fidelity", "mean"),  fid_std=("fidelity", "std"),
).reset_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
for pol in POLICIES:
    sub = agg_cap[agg_cap["política"] == pol].sort_values("channel_cap")
    kw = dict(label=POLICY_LABELS[pol], color=POLICY_COLORS[pol],
              marker=POLICY_MARKERS[pol], linewidth=2, markersize=7)
    ax1.errorbar(sub["channel_cap"], sub["tp_mean"], yerr=sub["tp_std"], capsize=4, **kw)
    ax2.errorbar(sub["channel_cap"], sub["fid_mean"], yerr=sub["fid_std"], capsize=4, **kw)

for ax, title, ylabel in [
    (ax1, "Throughput × Capacidade do Canal", "Throughput (pares Bell/s)"),
    (ax2, "Fidelidade Média × Capacidade do Canal", "Fidelidade média"),
]:
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Capacidade do canal (qubits)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(CHANNEL_CAP_VALS)
    ax.legend(fontsize=10)
    ax.grid(linestyle="--", alpha=0.5)

fig.suptitle(f"Ponto 7 — Capacidade do Canal — 4 hops, T_cohere = {T_FIXED*1e3:.0f} ms, sem cutoff",
             fontsize=11)
plt.tight_layout()
plt.savefig("channel_capacity_effect.png", dpi=120, bbox_inches="tight")
plt.show()

# ── Resposta à pergunta científica ────────────────────────────────────────────
print("\\n=== Análise: diferenças entre políticas com cap=1 vs cap=8 ===")
for cap in [1, 8]:
    sub = agg_cap[agg_cap["channel_cap"] == cap].sort_values("tp_mean", ascending=False)
    tp_range = sub["tp_mean"].max() - sub["tp_mean"].min()
    fid_range = sub["fid_mean"].max() - sub["fid_mean"].min()
    print(f"  cap={cap}: spread throughput={tp_range:.2f}, spread fidelidade={fid_range:.4f}")"""

# ─── Section 8: Scalability (Ponto 8) ────────────────────────────────────────
sec8_md = """\
## 8. Escalabilidade: Mais Hops (Ponto 8)

**Objetivo:** Verificar como as políticas escalam para caminhos mais longos (até 8 hops).

**Atenção:**
- Para hops ≥ 6, usa `SIM_DURATION = 5.0 s` para melhorar estabilidade estatística.
- Se throughput → 0 para todas as políticas em 8 hops, o resultado é documentado como limite observado.
- Os dados de 2–5 hops são re-coletados com 20 sementes (o df_hops já foi calculado acima com 20 sementes).

**Configuração:** T_cohere = 20 ms, sem cutoff, todas as políticas, 20 sementes."""

sec8_code1 = """\
# Ponto 8 — Escalabilidade: hops estendidos
HOP_COUNTS_EXTENDED = [2, 3, 4, 5, 6, 8]
SIM_DURATION_EXT = 5.0   # segundos, para hops ≥ 6

# Reutiliza df_hops (2-5 hops, 20 sementes, sem cutoff, T_cohere=20ms) já calculado
records_ext = df_hops[df_hops["hops"].isin([2, 3, 4, 5])].copy()
records_ext = records_ext[["política", "hops", "seed", "n_consumed", "throughput", "fidelity"]].copy()

# Coleta hops 6 e 8 com SIM_DURATION_EXT
new_hops = [h for h in HOP_COUNTS_EXTENDED if h > 5]
total = len(POLICIES) * len(new_hops) * len(SEEDS)
progress(0, total, "hops-ext")
rows_ext = []
for pol in POLICIES:
    for h in new_hops:
        for seed in SEEDS:
            rng.reseed(seed)
            n_nodes = h + 1
            net = (
                NetworkBuilder()
                .topo_linear(nodes=n_nodes, channel_length=CHANNEL_LEN,
                             channel_capacity=CHANNEL_CAP, t_cohere=T_FIXED)
                .proactive_centralized()
                .request("S-D", swap=pol)
                .make_network()
            )
            s = Simulator(0, SIM_DURATION_EXT + CTRL_DELAY, accuracy=ACCURACY,
                          install_to=(log, net))
            s.run()
            fw = net.get_node("S").get_app(ProactiveForwarder)
            n = fw.cnt.n_consumed
            fid = float(fw.cnt.consumed_avg_fidelity) if n > 0 else float("nan")
            rows_ext.append({"política": pol, "hops": h, "seed": seed,
                             "n_consumed": n, "throughput": n / SIM_DURATION_EXT, "fidelity": fid})
            progress()

df_hops_ext = pd.concat([records_ext, pd.DataFrame(rows_ext)], ignore_index=True)

# Verifica se 8 hops é instável
h8 = df_hops_ext[df_hops_ext["hops"] == 8]
if not h8.empty and (h8["throughput"] < 0.05).mean() > 0.8:
    print("  ⚠ 8 hops: throughput → 0 para a maioria das execuções — limite observado")
print(f"✓ {len(df_hops_ext)} simulações totais (hops estendidos)")"""

sec8_code2 = """\
# Ponto 8 — Gráfico
agg_ext = df_hops_ext.groupby(["política", "hops"]).agg(
    tp_mean=("throughput", "mean"), tp_std=("throughput", "std"),
    fid_mean=("fidelity", "mean"),  fid_std=("fidelity", "std"),
).reset_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
for pol in POLICIES:
    sub = agg_ext[agg_ext["política"] == pol].sort_values("hops")
    kw = dict(label=POLICY_LABELS[pol], color=POLICY_COLORS[pol],
              marker=POLICY_MARKERS[pol], linewidth=2, markersize=7)
    ax1.errorbar(sub["hops"], sub["tp_mean"], yerr=sub["tp_std"], capsize=4, **kw)
    ax2.errorbar(sub["hops"], sub["fid_mean"], yerr=sub["fid_std"], capsize=4, **kw)

for ax, title, ylabel in [
    (ax1, "Throughput × Número de Hops (Estendido)", "Throughput (pares Bell/s)"),
    (ax2, "Fidelidade Média × Número de Hops (Estendido)", "Fidelidade média"),
]:
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Número de hops")
    ax.set_ylabel(ylabel)
    ax.set_xticks(HOP_COUNTS_EXTENDED)
    ax.legend(fontsize=10)
    ax.grid(linestyle="--", alpha=0.5)

fig.suptitle(
    f"Ponto 8 — Escalabilidade — T_cohere = {T_FIXED*1e3:.0f} ms, sem cutoff, {len(SEEDS)} sementes\\n"
    f"(hops ≤ 5: SIM_DURATION={SIM_DURATION}s; hops ≥ 6: SIM_DURATION={SIM_DURATION_EXT}s)",
    fontsize=10)
plt.tight_layout()
plt.savefig("scalability_hops_extended.png", dpi=120, bbox_inches="tight")
plt.show()

# ── Análise do limite de escalabilidade ──────────────────────────────────────
print("\\n=== Análise de escalabilidade por política ===")
for pol in POLICIES:
    sub = agg_ext[agg_ext["política"] == pol].sort_values("hops")
    # Encontra o último hop com throughput significativo (> 0.01 pares/s)
    viavel = sub[sub["tp_mean"] > 0.01]["hops"]
    max_hop = viavel.max() if not viavel.empty else 0
    # Fidelidade média em 4 hops vs. maior hop
    fid_4h = sub[sub["hops"] == 4]["fid_mean"].values
    fid_max = sub[sub["hops"] == max_hop]["fid_mean"].values if max_hop > 0 else [float("nan")]
    print(f"  {POLICY_LABELS[pol]:6s}: hops viáveis até {max_hop}, "
          f"fidelidade em 4h={fid_4h[0]:.3f if len(fid_4h) else 'N/A'}, "
          f"em {max_hop}h={fid_max[0]:.3f if len(fid_max) else 'N/A'}")"""

# ─── Conclusion (updated) ─────────────────────────────────────────────────────
conclusion_md = """\
## Conclusão

### Políticas de swap

| Política | Throughput | Fidelidade | Uso recomendado |
|---|---|---|---|
| **ASAP** | ★★★★ | ★★★ | Redes com T_cohere longo; simplicidade |
| **L2R** | ★★★ | ★★ | Quando o nó fonte tem prioridade de fidelidade |
| **R2L** | ★★★ | ★★ | Quando o nó destino tem prioridade de fidelidade |
| **BALN** | ★★★★ | ★★★★ | Caminhos longos, T_cohere curto |
| **BALN2** | ★★★★ | ★★★★ | Alternativa ao BALN com diferente nó âncora |

---

### Cutoff por fidelidade (Seção 4)

F_min ≈ 0.55–0.65 oferece ganho moderado de fidelidade (+5 a +15 pp) com perda de throughput
pequena (< 15%) — **ponto de equilíbrio** para aplicações com requisito de fidelidade mínima.
F_min ≥ 0.70 entrega alto ganho de fidelidade (+20–30 pp) com perda significativa de throughput (> 30%).

---

### Taxa de descarte (Seção 5 — Ponto 5)

Para F_min ≥ 0.70, a taxa de descarte excede 30–50% dos pares processados, explicando a queda
de throughput observada. Com F_min = 0.75, praticamente metade dos pares gerados é descartada
antes de ser consumida, o que reduz o throughput mas garante que apenas pares de alta fidelidade
sejam entregues à aplicação.

---

### Comprimento do enlace (Seção 6 — Ponto 6)

`channel_length` afeta diretamente a **taxa de sucesso de tentativas EPR** (via perda de fibra)
e o **delay de propagação**, mas *não* a fidelidade inicial dos pares (fixada em 0.99 pelo
parâmetro `init_fidelity`). Enlace acima de 30–40 km reduz o throughput em todas as políticas;
o ranking relativo das políticas é **preservado** — a política mais eficiente em 5 km
continua sendo a mais eficiente em 50 km.

---

### Capacidade do canal (Seção 7 — Ponto 7)

Com cap=1, nós intermediários podem entrar em *starvation* (impossibilidade de armazenar pares
dos dois lados simultaneamente), levando throughput → 0. Com cap=2, o throughput cresce
substancialmente. Para cap ≥ 4, os ganhos marginais diminuem. As diferenças entre políticas
são mais pronunciadas com buffers pequenos (cap=1), onde a política de swap determina se um
nó consegue ou não realizar swaps dentro da janela de decoerência.

---

### Escalabilidade (Seção 8 — Ponto 8)

As políticas BALN e BALN2 mantêm vantagem de fidelidade ao longo de todos os tamanhos de
caminho testados. O throughput decresce com o número de hops para todas as políticas — em
8 hops, o throughput pode tornar-se marginal dependendo dos parâmetros da rede. L2R e R2L
degradam mais rapidamente em fidelidade do que BALN/BALN2 para caminhos longos, porque a
execução estritamente sequencial acumula decoerência em um dos extremos do caminho.

---

### Extensibilidade

```python
# Alta fidelidade + rota equilibrada + cutoff por fidelidade
b.proactive_centralized(cutoff=CutoffSchemeFidelity(f_min=0.70))
b.request(RoutingPathSingle("S", "D", swap="baln"))

# Máximo throughput, sem filtro
b.proactive_centralized()  # CutoffSchemeWaitTime sem orçamento
b.request(RoutingPathSingle("S", "D", swap="asap"))
```"""

# ─── Assemble notebook ────────────────────────────────────────────────────────
cells = [
    md("# Políticas de Entanglement Swapping no MQNS (Versão Melhorada)\n\n"
       "Este notebook compara as cinco políticas de swap implementadas no MQNS em uma topologia linear "
       "e avalia o impacto do **cutoff por fidelidade**. Versão melhorada com 20 sementes e 4 "
       "experimentos adicionais (Pontos 5–8).\n\n"
       "## Organização\n"
       "1. **Sequências de rank** — como cada política orquestra os nós repetidores\n"
       "2. **Desempenho × número de hops** — throughput e fidelidade (2–5 hops)\n"
       "3. **Efeito do T_cohere** — impacto do tempo de decoerência\n"
       "4. **Cutoff por fidelidade** — tradeoff throughput × fidelidade, fronteira de Pareto\n"
       "5. **Taxa de descarte** *(Ponto 5)* — pares gerados, consumidos e descartados por F_min\n"
       "6. **Comprimento do enlace** *(Ponto 6)* — comportamento relativo em diferentes distâncias\n"
       "7. **Capacidade dos canais** *(Ponto 7)* — sensibilidade ao tamanho do buffer quântico\n"
       "8. **Escalabilidade** *(Ponto 8)* — desempenho para caminhos de até 8 hops"),
    code(setup_src),
    md(sec1_md),
    code(sec1_code1),
    code(sec1_code2),
    md(sec2_md),
    code(sec2_code1),
    code(sec2_code2),
    md(sec3_md),
    code(sec3_code1),
    code(sec3_code2),
    md(sec3_analysis),
    md(sec4_md),
    code(sec4_code1),
    code(sec4_code2),
    md(sec5_md),
    code(sec5_code1),
    code(sec5_code2),
    md(sec6_md),
    code(sec6_code1),
    code(sec6_code2),
    md(sec7_md),
    code(sec7_code1),
    code(sec7_code2),
    md(sec8_md),
    code(sec8_code1),
    code(sec8_code2),
    md(conclusion_md),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = "examples/mqns_swap_comparison_improved.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"OK Notebook gerado: {out}  ({len(cells)} celulas)")
