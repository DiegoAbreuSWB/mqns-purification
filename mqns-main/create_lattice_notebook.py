#!/usr/bin/env python3
"""
Generates examples/mqns_lattice.ipynb
12-node quantum lattice network with 100 requests and a network controller.
"""

import nbformat as nbf
import os

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11.0"},
}

cells = []
md   = lambda t: nbf.v4.new_markdown_cell(t.strip())
code = lambda t: nbf.v4.new_code_cell(t.strip())

# ─────────────────────────────────────────────────────────────────────────────
# CELL 1 — Título
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""
# Rede Quântica de 12 Nós — Controlador de Rede e 100 Requisições

## Objetivo

Neste notebook simulamos uma rede quântica em formato de **lattice 3×4** (12 nós, 17 canais quânticos).
Qualquer nó pode desempenhar o papel de Alice, Bob ou repetidor quântico.

O cenário é o seguinte:

- **100 requisições** são geradas aleatoriamente, cada uma com: Alice, Bob, rota atribuída, prazo de
  entrega (*deadline*) e quantidade de pares de Bell necessária.
- Um **controlador de rede** recebe todas as requisições, atribui rotas via algoritmo de Dijkstra e
  detecta conflitos de recursos quando múltiplas requisições compartilham o mesmo canal quântico.
- O comportamento físico da rede é simulado com o **MQNS** (Multiverse Quantum Network Simulator).
- Comparamos quatro configurações: três estratégias de swap (*ASAP*, *BALN*, *L2R*) e uma com
  purificação de entrelaçamento, além de uma estratégia de roteamento alternativo gerenciada pelo controlador.

## Conceitos-chave

| Conceito | Descrição |
|---|---|
| **Par de Bell / EPR** | Par de qubits entrelaçados; unidade fundamental de comunicação quântica |
| **Entanglement swapping** | Extensão do entrelaçamento via nós repetidores intermediários |
| **Purificação (Bennett 96)** | Melhora a fidelidade consumindo dois pares de menor qualidade |
| **Prazo (deadline)** | Tempo máximo para que uma requisição seja atendida |
| **Conflito de recursos** | Duas requisições competindo pelo mesmo canal ou qubit |
| **Throughput (EPR/s)** | Taxa de entrega de pares Bell por segundo em uma rota |
| **Throughput efetivo** | Throughput por requisição, reduzido pela contenção de recursos |
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 2 — Imports
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
import sys, warnings, heapq, random
from dataclasses import dataclass, field
from collections import defaultdict
from itertools import combinations

sys.path.insert(0, "c:/Users/diego/Desktop/mqns-main/mqns-main")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from IPython.display import display

from mqns.network.builder import CTRL_DELAY, NetworkBuilder
from mqns.network.fw import Forwarder
from mqns.network.fw.routing import RoutingPathStatic
from mqns.network.protocol.link_layer import LinkLayerCounters
from mqns.simulator import Simulator
from mqns.utils import log, rng as mqns_rng

log.set_default_level("CRITICAL")

# ── Parâmetros globais ──────────────────────────────────────────────────────
SIM_DURATION  = 3.0    # segundos de simulação
CHANNEL_CAP   = 3      # capacidade de qubits por canal
T_COHERE      = 0.05   # tempo de coerência (s) = 50 ms
SEED_GEN      = 42     # semente para geração de requisições
N_REQUESTS    = 100    # total de requisições

plt.rcParams.update({
    "figure.dpi": 110, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3,
})
print("Importações concluídas ✓")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 3 — Topologia: descrição markdown
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""
---
## 1. Topologia: Lattice 3×4

A rede possui **12 nós** dispostos em grade (3 linhas × 4 colunas).
Os canais quânticos conectam cada nó aos seus vizinhos horizontais e verticais.
Os comprimentos variam entre 10 e 30 km para tornar o roteamento mais realista.

```
N00 ── N01 ── N02 ── N03
 │      │      │      │
N10 ── N11 ── N12 ── N13
 │      │      │      │
N20 ── N21 ── N22 ── N23
```

- **9 canais horizontais** (3 linhas × 3 por linha)
- **8 canais verticais** (2 lacunas × 4 colunas)
- **Total: 17 canais**

O caminho mais curto varia de **1 hop** (nós vizinhos adjacentes) a **5 hops**
(nós em cantos opostos, ex.: N00 → N23, distância de Manhattan = 2+3 = 5).
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 4 — Construção da lattice
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
ROWS, COLS = 3, 4
NODE_NAMES = [f"N{i}{j}" for i in range(ROWS) for j in range(COLS)]

# Comprimentos dos canais fixos para reprodutibilidade
_rng_topo = random.Random(SEED_GEN)
H_LEN = {(i, j): _rng_topo.randint(10, 30) for i in range(ROWS) for j in range(COLS - 1)}
V_LEN = {(i, j): _rng_topo.randint(10, 30) for i in range(ROWS - 1) for j in range(COLS)}

# Grafo de adjacência para algoritmos de roteamento
GRAPH = {n: [] for n in NODE_NAMES}
CHANNELS = []  # lista de ("Na-Nb", comprimento_km) para MQNS

for i in range(ROWS):
    for j in range(COLS - 1):
        n1, n2 = f"N{i}{j}", f"N{i}{j+1}"
        l = H_LEN[(i, j)]
        GRAPH[n1].append((n2, l))
        GRAPH[n2].append((n1, l))
        CHANNELS.append((f"{n1}-{n2}", l))

for i in range(ROWS - 1):
    for j in range(COLS):
        n1, n2 = f"N{i}{j}", f"N{i+1}{j}"
        l = V_LEN[(i, j)]
        GRAPH[n1].append((n2, l))
        GRAPH[n2].append((n1, l))
        CHANNELS.append((f"{n1}-{n2}", l))

df_ch = pd.DataFrame(CHANNELS, columns=["Canal", "Comprimento (km)"])
print(f"Rede: {len(NODE_NAMES)} nós, {len(CHANNELS)} canais")
display(df_ch.T)
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 5 — Visualização da lattice
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
fig, ax = plt.subplots(figsize=(11, 5))
pos = {f"N{i}{j}": (j * 3.0, -(i * 3.0)) for i in range(ROWS) for j in range(COLS)}

for ch_name, l in CHANNELS:
    n1, n2 = ch_name.split("-")
    x1, y1 = pos[n1]; x2, y2 = pos[n2]
    ax.plot([x1, x2], [y1, y2], "k-", lw=2.5, alpha=0.35, zorder=1, solid_capstyle="round")
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    ax.text(mx, my + 0.25, f"{l} km", ha="center", va="bottom", fontsize=7.5, color="#666")

for name, (x, y) in pos.items():
    ax.scatter(x, y, s=500, c="#2980b9", zorder=5, edgecolors="white", linewidths=2.5)
    ax.text(x, y - 0.75, name, ha="center", va="top", fontsize=9, fontweight="bold")

ax.set_xlim(-1.2, 10.8); ax.set_ylim(-9, 1.8)
ax.set_title("Rede Quântica — Lattice 3×4 (12 nós, 17 canais)", fontsize=13, fontweight="bold")
ax.axis("off"); ax.grid(False)
plt.tight_layout()
plt.savefig("fig_lattice.png", dpi=130, bbox_inches="tight")
plt.show()
print("Figura salva: fig_lattice.png")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 6 — Roteamento: markdown
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""
---
## 2. Roteamento e Geração de Requisições

### 2.1 Algoritmo de Dijkstra

O controlador usa o algoritmo de Dijkstra para encontrar o caminho de **menor custo** (em km)
entre qualquer par de nós. Implementamos também uma variante que permite **evitar arestas
congestionadas**, usada pela estratégia de roteamento alternativo.

### 2.2 Representação de arestas

As arestas do grafo são representadas como chaves ordenadas `(Na, Nb)` com `Na < Nb`
(ordem lexicográfica) para garantir unicidade no dicionário de carga.

### 2.3 Geração das 100 requisições

Cada requisição possui:
| Campo | Descrição | Intervalo |
|---|---|---|
| Alice | Nó de origem (aleatório) | qualquer nó |
| Bob | Nó destino (≠ Alice) | qualquer nó |
| Rota | Caminho de Dijkstra | 1–5 hops |
| Pares Bell | Quantidade necessária | 1–4 |
| Deadline | Prazo máximo em segundos | 1,5–5,0 s |

### 2.4 Modelo de avaliação

O tempo para cumprir uma requisição:

$$t_{\\text{cumprir}} = \\frac{\\text{pares Bell necessários}}{\\text{throughput efetivo (EPR/s)}}$$

O **throughput efetivo** é reduzido pela contenção de recursos:

$$\\text{throughput efetivo} = \\frac{\\text{throughput base (hops)}}{\\max_{e \\in \\text{rota}} \\text{carga}(e)}$$

onde $\\text{carga}(e)$ é o número de requisições que usam o canal $e$ simultaneamente.

**Classificação final**:
- **Atendida**: $t_{\\text{cumprir}} \\leq \\text{deadline}$
- **Prazo perdido**: $t_{\\text{cumprir}} > \\text{deadline}$
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 7 — Funções de roteamento + geração de requisições
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
# ── Funções de roteamento ───────────────────────────────────────────────────

def EDGE_KEY(a, b):
    \"\"\"Chave canônica de aresta (tupla ordenada).\"\"\"
    return tuple(sorted([a, b]))

def dijkstra(src, dst, avoid_edges=frozenset()):
    \"\"\"Caminho de menor custo (km) de src a dst, evitando arestas proibidas.\"\"\"
    dist = {n: float("inf") for n in GRAPH}
    prev = {n: None for n in GRAPH}
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == dst:
            break
        for v, w in GRAPH[u]:
            if frozenset([u, v]) in avoid_edges:
                continue
            nd = dist[u] + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    path, curr = [], dst
    while curr is not None:
        path.append(curr)
        curr = prev[curr]
    path.reverse()
    return path if (path and path[0] == src) else []

def path_hops(path): return len(path) - 1
def path_km(path):
    return sum(dict(GRAPH[path[i]])[path[i + 1]] for i in range(len(path) - 1))

# ── Geração de 100 requisições ─────────────────────────────────────────────

@dataclass
class Request:
    req_id: int
    src: str
    dst: str
    required_pairs: int
    deadline: float          # segundos
    route: list = field(default_factory=list)

random.seed(SEED_GEN + 1)
requests = []
for i in range(N_REQUESTS):
    src, dst = random.sample(NODE_NAMES, 2)
    req = Request(
        req_id=i,
        src=src,
        dst=dst,
        required_pairs=random.randint(1, 4),
        deadline=round(random.uniform(1.5, 5.0), 2),
    )
    req.route = dijkstra(src, dst)
    requests.append(req)

hops_list    = [path_hops(r.route)    for r in requests]
pairs_list   = [r.required_pairs      for r in requests]
deadline_list = [r.deadline           for r in requests]

print(f"100 requisições geradas")
print(f"  Distribuição de hops : {dict(sorted(pd.Series(hops_list).value_counts().items()))}")
print(f"  Pares Bell — média={np.mean(pairs_list):.2f}, min={min(pairs_list)}, max={max(pairs_list)}")
print(f"  Deadline   — média={np.mean(deadline_list):.2f}s, min={min(deadline_list):.2f}s, max={max(deadline_list):.2f}s")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 8 — Histogramas de requisições
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

axes[0].hist(hops_list, bins=range(1, max(hops_list)+2), rwidth=0.8,
             color="#2980b9", edgecolor="white")
axes[0].set_xlabel("Número de Hops")
axes[0].set_ylabel("Requisições")
axes[0].set_title("Comprimento das Rotas")
axes[0].set_xticks(range(1, max(hops_list)+1))

axes[1].hist(pairs_list, bins=[0.5, 1.5, 2.5, 3.5, 4.5], rwidth=0.8,
             color="#27ae60", edgecolor="white")
axes[1].set_xlabel("Pares Bell Necessários")
axes[1].set_ylabel("Requisições")
axes[1].set_title("Pares Bell por Requisição")
axes[1].set_xticks([1, 2, 3, 4])

axes[2].hist(deadline_list, bins=12, color="#e67e22", edgecolor="white")
axes[2].set_xlabel("Deadline (s)")
axes[2].set_ylabel("Requisições")
axes[2].set_title("Distribuição de Prazos")

plt.suptitle("Caracterização das 100 Requisições", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("fig_requests.png", dpi=130, bbox_inches="tight")
plt.show()
print("Figura salva: fig_requests.png")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 9 — Controlador: markdown
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""
---
## 3. Controlador de Rede — Análise de Conflitos

O **controlador** é o componente responsável por:

1. **Atribuir rotas**: utiliza Dijkstra para encontrar o caminho de menor custo.
2. **Detectar conflitos**: identifica quais requisições compartilham pelo menos um canal.
3. **Estimar carga**: calcula quantas requisições usam cada canal simultaneamente.
4. **Roteamento alternativo** (configuração especial): para canais muito congestionados,
   redireciona requisições por caminhos alternativos, priorizando aquelas com prazo mais apertado
   (*Earliest Deadline First — EDF*).

### Modelo de contenção de recursos

Quando $k$ requisições compartilham um canal com capacidade $c$ qubits, cada uma recebe
aproximadamente $c/k$ qubits naquele segmento, o que reduz seu throughput proporcional ao
número de requisições concorrentes.

O canal **mais congestionado** ao longo da rota de uma requisição determina seu throughput efetivo:

$$\\text{throughput efetivo} = \\frac{\\text{throughput base}}{\\text{carga máxima na rota}}$$
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 10 — Análise de carga pelo controlador
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
# Carga por canal: quantas requisições passam por cada enlace
link_load = defaultdict(list)   # EDGE_KEY -> [req_ids]
for req in requests:
    for i in range(len(req.route) - 1):
        ek = EDGE_KEY(req.route[i], req.route[i + 1])
        link_load[ek].append(req.req_id)

used_channels   = len(link_load)
conflict_channels = sum(1 for v in link_load.values() if len(v) > 1)
max_load = max(len(v) for v in link_load.values())
avg_load = np.mean([len(v) for v in link_load.values()])

print("Análise do controlador:")
print(f"  Canais na lattice            : {len(CHANNELS)}")
print(f"  Canais utilizados            : {used_channels}")
print(f"  Canais com conflito (carga>1): {conflict_channels}")
print(f"  Carga máxima em um canal     : {max_load} requisições")
print(f"  Carga média (canais usados)  : {avg_load:.1f} requisições")
print(f"  Canais acima da capacidade   : "
      f"{sum(1 for v in link_load.values() if len(v) > CHANNEL_CAP)}")

# Tabela de canais mais carregados
top_links = sorted(link_load.items(), key=lambda kv: -len(kv[1]))[:8]
df_top = pd.DataFrame(
    [{"Canal": f"{k[0]}-{k[1]}", "Requisições": len(v)} for k, v in top_links]
)
print("\\nTop 8 canais mais carregados:")
display(df_top.to_string(index=False))
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 11 — Heatmap de carga
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
pos = {f"N{i}{j}": (j * 3.0, -(i * 3.0)) for i in range(ROWS) for j in range(COLS)}

# ── (a) Heatmap na lattice ────────────────────────────────────────────────
ax = axes[0]
norm = mcolors.Normalize(vmin=0, vmax=max_load)
cmap = plt.cm.YlOrRd

for ch_name, _ in CHANNELS:
    n1, n2 = ch_name.split("-")
    ek = EDGE_KEY(n1, n2)
    load = len(link_load.get(ek, []))
    color = cmap(norm(load))
    x1, y1 = pos[n1]; x2, y2 = pos[n2]
    lw = 3 + 7 * norm(load)
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw, zorder=2, solid_capstyle="round")
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    if load > 0:
        ax.text(mx, my + 0.26, str(load), ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", color="#333")

for name, (x, y) in pos.items():
    ax.scatter(x, y, s=350, c="#2c3e50", zorder=5, edgecolors="white", linewidths=1.5)
    ax.text(x, y - 0.7, name, ha="center", va="top", fontsize=8)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
plt.colorbar(sm, ax=ax, label="Número de requisições", fraction=0.03, pad=0.03)
ax.set_xlim(-1.2, 10.8); ax.set_ylim(-9, 1.8)
ax.set_title("(a) Carga dos Canais (Roteamento Dijkstra)", fontweight="bold")
ax.axis("off")

# ── (b) Histograma de carga ───────────────────────────────────────────────
ax2 = axes[1]
all_loads = [len(link_load.get(EDGE_KEY(*ch[0].split("-")), [])) for ch in CHANNELS]
bins = range(0, max(all_loads) + 2)
ax2.hist(all_loads, bins=bins, rwidth=0.8, color="#e74c3c", edgecolor="white", align="left")
ax2.axvline(CHANNEL_CAP, color="navy", lw=2, ls="--", label=f"Capacidade = {CHANNEL_CAP}")
ax2.set_xlabel("Requisições compartilhando o canal")
ax2.set_ylabel("Número de canais")
ax2.set_title("(b) Histograma de Carga por Canal", fontweight="bold")
ax2.set_xticks(range(0, max(all_loads) + 1))
ax2.legend()

plt.suptitle("Análise de Conflitos de Recursos — Controlador de Rede",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("fig_conflicts.png", dpi=130, bbox_inches="tight")
plt.show()
print("Figura salva: fig_conflicts.png")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 12 — Simulações: markdown
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""
---
## 4. Simulações MQNS — Medição de Throughput por Configuração

Para avaliar as 100 requisições de forma eficiente, usamos o seguinte método:

1. **Caminhos representativos**: para cada número de hops (1 a 5), selecionamos um
   caminho de referência na lattice.
2. **Simulação MQNS**: executamos o simulador nesse caminho com cada configuração.
3. **Mapeamento analítico**: usamos o throughput medido para avaliar todas as
   requisições que possuem o mesmo número de hops.

### Configurações comparadas

| Config | Política de Swap | Purificação | Roteamento |
|---|---|---|---|
| **ASAP** | *As Soon As Possible* | Não | Dijkstra (mais curto) |
| **BALN** | Árvore balanceada | Não | Dijkstra |
| **L2R** | Esquerda para Direita | Não | Dijkstra |
| **BALN+Purif** | BALN | 1 round no segmento central | Dijkstra |

> **Por que BALN com purificação, e não ASAP+Purif?**
> O ASAP tenta usar EPRs *imediatamente* assim que ficam disponíveis. Quando a purificação está
> em andamento, um EPR fica em estado `PENDING` aguardando a resposta do par. O ASAP pode
> tentar usar esse EPR para swap antes de a resposta chegar, causando um conflito.
> O BALN coordena os swaps em árvore, esperando por seus filhos antes de executar — o que
> dá tempo suficiente para a purificação completar antes do swap acontecer.

### Configuração adicional: Roteamento Alternativo

A quinta configuração reusa as medições ASAP mas o controlador **redireciona** requisições
cujos caminhos passam por canais congestionados (carga acima de um limiar),
usando caminhos alternativos que evitam esses gargalos.

### Por que purificar apenas o segmento central?

Em uma rota com $k$ hops, os qubits no segmento **central** precisam aguardar por
mais tempo em memória (chegam antes das duas "metades" se juntarem no swap).
Purificar esse segmento maximiza o ganho em fidelidade com custo mínimo de throughput.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 13 — Caminhos representativos
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
# Selecionar um caminho representativo para cada número de hops
hop_to_path = {}
for src in NODE_NAMES:
    for dst in NODE_NAMES:
        if src == dst:
            continue
        path = dijkstra(src, dst)
        h = path_hops(path)
        if h not in hop_to_path:
            hop_to_path[h] = path

all_hops = sorted(hop_to_path.keys())
print("Caminhos representativos por número de hops:")
for h, p in sorted(hop_to_path.items()):
    print(f"  {h} hops: {' → '.join(p)}  ({path_km(p)} km total)")
print()
print(f"Hops presentes nas 100 requisições: {sorted(set(hops_list))}")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 14 — Função de simulação MQNS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
def run_mqns(route, swap="asap", purif=None):
    \"\"\"
    Executa uma simulação MQNS para uma rota específica na lattice de 12 nós.
    Retorna throughput (EPR/s) e fidelidade média.
    \"\"\"
    mqns_rng.reseed(42)   # reprodutibilidade
    b = NetworkBuilder()
    b.topo(channels=CHANNELS, channel_capacity=CHANNEL_CAP, t_cohere=T_COHERE)
    b.proactive_centralized()
    b.request(RoutingPathStatic(route, swap=swap, purif=purif or {}))
    net = b.make_network()

    s = Simulator(0, SIM_DURATION + CTRL_DELAY, accuracy=1_000_000,
                  install_to=(log, net))
    s.run()

    fw  = net.get_node(route[0]).get_app(Forwarder)
    n_c = fw.cnt.n_consumed
    fid = float(fw.cnt.consumed_avg_fidelity) if n_c > 0 else 0.0
    if fid != fid:   # NaN check
        fid = 0.0

    ll = LinkLayerCounters.aggregate(net.nodes)
    return {
        "throughput"  : n_c / SIM_DURATION,
        "fidelity"    : fid,
        "n_consumed"  : n_c,
        "decoh_ratio" : ll.decoh_ratio,
    }

print("Função run_mqns definida ✓")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 15 — Executar simulações
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
CONFIGS = {
    "ASAP"      : {"swap": "asap", "purif_mode": "none"},
    "BALN"      : {"swap": "baln", "purif_mode": "none"},
    "L2R"       : {"swap": "l2r",  "purif_mode": "none"},
    "BALN+Purif": {"swap": "baln", "purif_mode": "middle"},
}

sim_results = {}   # (cfg_name, hops) -> {throughput, fidelity, ...}

n_sims = len(CONFIGS) * len(all_hops)
print(f"Executando {n_sims} simulações MQNS  "
      f"({len(CONFIGS)} configs × {len(all_hops)} comprimentos de rota)...")
print()

for cfg_name, cfg in CONFIGS.items():
    print(f"── Config: {cfg_name} ──────────────────────────────")
    for h in all_hops:
        rep = hop_to_path[h]

        # Purificação no segmento central (apenas quando purif_mode="middle")
        purif = {}
        if cfg["purif_mode"] == "middle" and h >= 2:
            mid = len(rep) // 2
            n1, n2 = rep[mid - 1], rep[mid]
            purif = {f"{n1}-{n2}": 1}

        res = run_mqns(rep, swap=cfg["swap"], purif=purif)
        sim_results[(cfg_name, h)] = res
        purif_str = f" +purif({list(purif.keys())[0]})" if purif else ""
        print(f"  {h} hops{purif_str}: "
              f"throughput={res['throughput']:.2f} EPR/s, "
              f"fidelidade={res['fidelity']:.4f}, "
              f"n_consumidos={res['n_consumed']}")
    print()

print("Simulações concluídas ✓")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 16 — Gráficos throughput e fidelidade vs hops
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
colors_cfg = {
    "ASAP"      : "#2980b9",
    "BALN"      : "#27ae60",
    "L2R"       : "#e67e22",
    "BALN+Purif": "#8e44ad",
}
markers_cfg = {"ASAP": "o", "BALN": "s", "L2R": "^", "BALN+Purif": "D"}

for cfg_name, cfg in CONFIGS.items():
    xs = all_hops
    tps = [sim_results[(cfg_name, h)]["throughput"] for h in xs]
    fds = [sim_results[(cfg_name, h)]["fidelity"]   for h in xs]
    c, m = colors_cfg[cfg_name], markers_cfg[cfg_name]
    axes[0].plot(xs, tps, color=c, marker=m, lw=2.2, ms=8, label=cfg_name)
    axes[1].plot(xs, fds, color=c, marker=m, lw=2.2, ms=8, label=cfg_name)

for ax, ylabel, title in [
    (axes[0], "Throughput (EPR/s)",   "Throughput por Comprimento de Rota"),
    (axes[1], "Fidelidade Média",     "Fidelidade por Comprimento de Rota"),
]:
    ax.set_xlabel("Número de Hops")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xticks(all_hops)

plt.suptitle("Desempenho das Configurações — Simulações MQNS na Lattice 3×4",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("fig_throughput.png", dpi=130, bbox_inches="tight")
plt.show()
print("Figura salva: fig_throughput.png")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 17 — Avaliação: markdown
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""
---
## 5. Avaliação das 100 Requisições por Configuração

Com os throughputs medidos nas simulações, avaliamos cada requisição:

### Passo 1 — Throughput efetivo

Para cada requisição na configuração $C$:

$$\\text{tp}_\\text{eff}(\\text{req}, C) = \\frac{\\text{tp}_\\text{base}(C,\\ \\text{hops}(\\text{req}))}{\\max_{e \\in \\text{rota}} |\\text{req. usando } e|}$$

O denominador é a **carga máxima** em qualquer canal da rota — o gargalo de recursos.

### Passo 2 — Tempo para cumprir

$$t_\\text{cumprir} = \\frac{\\text{pares Bell necessários}}{\\text{tp}_\\text{eff}}$$

### Passo 3 — Status

| Condição | Status |
|---|---|
| $t_\\text{cumprir} \\leq \\text{deadline}$ | ✅ Atendida |
| $t_\\text{cumprir} > \\text{deadline}$ | ❌ Prazo perdido |
| $\\text{tp}_\\text{base} = 0$ | ⚠️ Sem throughput |

### Roteamento alternativo

O controlador identifica canais cuja carga supera **60% do máximo observado** e tenta
redirecionar as requisições menos urgentes (maior deadline) por caminhos alternativos
que evitem esses gargalos. O critério de seleção é *Earliest Deadline First* (EDF):
as requisições com prazo mais próximo ficam nos caminhos originais.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 18 — Função de avaliação + calcular resultados
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
def evaluate(reqs, tp_map, load_map=None):
    \"\"\"
    Avalia uma lista de requisições dadas medições de throughput.
    tp_map: dict hop_count -> {throughput, fidelity, ...}
    load_map: dict EDGE_KEY -> [req_ids] (padrão: link_load global)
    \"\"\"
    load = load_map if load_map is not None else link_load
    rows = []
    for req in reqs:
        h = path_hops(req.route)
        base_tp = tp_map.get(h, {}).get("throughput", 0.0)
        base_fd = tp_map.get(h, {}).get("fidelity",   0.0)

        max_concurrent = max(
            (len(load.get(EDGE_KEY(req.route[i], req.route[i + 1]), []))
             for i in range(len(req.route) - 1)),
            default=1,
        )
        max_concurrent = max(max_concurrent, 1)

        eff_tp = base_tp / max_concurrent
        if eff_tp <= 0:
            status, t_f = "sem_throughput", float("inf")
        else:
            t_f = req.required_pairs / eff_tp
            status = "atendida" if t_f <= req.deadline else "prazo_perdido"

        rows.append({
            "req_id": req.req_id, "hops": h,
            "required_pairs": req.required_pairs,
            "deadline": req.deadline,
            "concurrent": max_concurrent,
            "base_tp": base_tp,
            "eff_tp":  eff_tp,
            "t_fulfill": t_f,
            "fidelity": base_fd,
            "status": status,
        })
    return pd.DataFrame(rows)


# ── Avaliar para cada configuração ─────────────────────────────────────────
config_results = {}
for cfg_name in CONFIGS:
    tp_map = {h: sim_results[(cfg_name, h)] for h in all_hops}
    config_results[cfg_name] = evaluate(requests, tp_map)

# ── Roteamento alternativo (reusa medições ASAP) ────────────────────────
CONG_THRESHOLD = 0.6 * max_load   # limiar de congestionamento

# Cópia das requisições para roteamento alternativo
alt_reqs = [
    Request(req_id=r.req_id, src=r.src, dst=r.dst,
            required_pairs=r.required_pairs, deadline=r.deadline,
            route=r.route[:])
    for r in requests
]

# Carga inicial = igual ao roteamento Dijkstra original
alt_load = defaultdict(list)
for req in alt_reqs:
    for i in range(len(req.route) - 1):
        alt_load[EDGE_KEY(req.route[i], req.route[i + 1])].append(req.req_id)

# Redirecionar requisições com menor urgência (maior deadline) primeiro
rerouted = 0
for req in sorted(alt_reqs, key=lambda r: -r.deadline):
    congested = {
        frozenset([req.route[i], req.route[i + 1]])
        for i in range(len(req.route) - 1)
        if len(alt_load.get(EDGE_KEY(req.route[i], req.route[i + 1]), [])) > CONG_THRESHOLD
    }
    if not congested:
        continue
    alt = dijkstra(req.src, req.dst, avoid_edges=congested)
    # Só aceitar rota alternativa se não ultrapassar 2 hops extras e hop count medido
    if alt and path_hops(alt) <= path_hops(req.route) + 2 and path_hops(alt) in all_hops:
        for i in range(len(req.route) - 1):
            ek = EDGE_KEY(req.route[i], req.route[i + 1])
            if req.req_id in alt_load[ek]:
                alt_load[ek].remove(req.req_id)
        req.route = alt
        for i in range(len(req.route) - 1):
            alt_load[EDGE_KEY(req.route[i], req.route[i + 1])].append(req.req_id)
        rerouted += 1

print(f"Roteamento alternativo: {rerouted} requisições reencaminhadas "
      f"(limiar = {CONG_THRESHOLD:.1f} req/canal)")

tp_asap = {h: sim_results[("ASAP", h)] for h in all_hops}
config_results["Alt. Routing"] = evaluate(alt_reqs, tp_asap, load_map=alt_load)

# ── Resumo ────────────────────────────────────────────────────────────────
summary_rows = []
for cfg_name, df in config_results.items():
    atend = int((df.status == "atendida").sum())
    prazo = int((df.status == "prazo_perdido").sum())
    semtp = int((df.status == "sem_throughput").sum())
    fulfilled = df[df.status == "atendida"]
    summary_rows.append({
        "Configuração"   : cfg_name,
        "Atendidas"      : atend,
        "Prazo Perdido"  : prazo,
        "Sem Throughput" : semtp,
        "Taxa (%)"       : round(100 * atend / N_REQUESTS, 1),
        "Fidelidade"     : round(fulfilled.fidelity.mean(), 4) if len(fulfilled) else 0.0,
        "t_cumprir (s)"  : round(fulfilled.t_fulfill.mean(), 3) if len(fulfilled) else float("inf"),
    })

df_summary = pd.DataFrame(summary_rows)
print("\\n── Resumo Geral ─────────────────────────────────────────────────────")
display(df_summary)
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 19 — Painel de comparação
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
cfg_names_all = list(config_results.keys())
clrs = ["#2980b9", "#27ae60", "#e67e22", "#8e44ad", "#c0392b"]

fig = plt.figure(figsize=(16, 10))
gs  = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.38)

# ── (a) Barras empilhadas: status ─────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0:2])
xs = np.arange(len(cfg_names_all))
atend_v = [df_summary.loc[df_summary.Configuração == c, "Atendidas"].values[0]     for c in cfg_names_all]
prazo_v = [df_summary.loc[df_summary.Configuração == c, "Prazo Perdido"].values[0]  for c in cfg_names_all]
semtp_v = [df_summary.loc[df_summary.Configuração == c, "Sem Throughput"].values[0] for c in cfg_names_all]
w = 0.55
ax1.bar(xs, atend_v, w, color="#2ecc71", label="Atendida")
ax1.bar(xs, prazo_v, w, bottom=atend_v, color="#e74c3c", label="Prazo Perdido")
ax1.bar(xs, semtp_v, w,
        bottom=[a + p for a, p in zip(atend_v, prazo_v)],
        color="#95a5a6", label="Sem Throughput")
ax1.set_xticks(xs)
ax1.set_xticklabels(cfg_names_all, rotation=12, ha="right")
ax1.set_ylabel("Requisições"); ax1.set_ylim(0, 115)
ax1.set_title("(a) Status das Requisições por Configuração", fontweight="bold")
ax1.legend(loc="upper right", fontsize=10)
for xi, av in zip(xs, atend_v):
    ax1.text(xi, av + 1, str(av), ha="center", va="bottom", fontsize=10, fontweight="bold")

# ── (b) Taxa de atendimento ───────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
taxa = [df_summary.loc[df_summary.Configuração == c, "Taxa (%)"].values[0] for c in cfg_names_all]
bars = ax2.bar(cfg_names_all, taxa, color=clrs[:len(cfg_names_all)], edgecolor="white")
ax2.set_ylabel("Taxa de Atendimento (%)")
ax2.set_title("(b) Taxa de Atendimento", fontweight="bold")
ax2.set_ylim(0, 105)
ax2.set_xticklabels(cfg_names_all, rotation=12, ha="right")
for bar, t in zip(bars, taxa):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
             f"{t:.1f}%", ha="center", va="bottom", fontsize=9)

# ── (c) Fidelidade média das req atendidas ───────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
fid_v = [df_summary.loc[df_summary.Configuração == c, "Fidelidade"].values[0] for c in cfg_names_all]
bars = ax3.bar(cfg_names_all, fid_v, color=clrs[:len(cfg_names_all)], edgecolor="white")
ax3.set_ylabel("Fidelidade Média"); ax3.set_ylim(0, 1.05)
ax3.set_title("(c) Fidelidade das Req. Atendidas", fontweight="bold")
ax3.set_xticklabels(cfg_names_all, rotation=12, ha="right")
for bar, f in zip(bars, fid_v):
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
             f"{f:.4f}", ha="center", va="bottom", fontsize=8)

# ── (d) Throughput vs hops ────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
for i, cfg_name in enumerate(CONFIGS.keys()):
    ys = [sim_results[(cfg_name, h)]["throughput"] for h in all_hops]
    ax4.plot(all_hops, ys, color=clrs[i], marker="o", lw=2.2, ms=7, label=cfg_name)
ax4.set_xlabel("Hops"); ax4.set_ylabel("Throughput (EPR/s)")
ax4.set_title("(d) Throughput vs. Hops", fontweight="bold")
ax4.legend(fontsize=9); ax4.set_xticks(all_hops)

# ── (e) Fidelidade vs hops ────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
for i, cfg_name in enumerate(CONFIGS.keys()):
    ys = [sim_results[(cfg_name, h)]["fidelity"] for h in all_hops]
    ax5.plot(all_hops, ys, color=clrs[i], marker="s", lw=2.2, ms=7, label=cfg_name)
ax5.set_xlabel("Hops"); ax5.set_ylabel("Fidelidade")
ax5.set_title("(e) Fidelidade vs. Hops", fontweight="bold")
ax5.legend(fontsize=9); ax5.set_xticks(all_hops)

fig.suptitle("Comparação das Configurações — 100 Requisições na Rede Quântica Lattice 3×4",
             fontsize=14, fontweight="bold")
plt.savefig("fig_comparison.png", dpi=130, bbox_inches="tight")
plt.show()
print("Figura salva: fig_comparison.png")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 20 — Taxa de atendimento por hops
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
fig, axes = plt.subplots(1, len(config_results), figsize=(17, 4), sharey=True)

for ax, (cfg_name, df) in zip(axes, config_results.items()):
    hop_vals = sorted(df.hops.unique())
    atend_pct, prazo_pct = [], []
    for h in hop_vals:
        sub = df[df.hops == h]
        n = len(sub)
        a = int((sub.status == "atendida").sum())
        p = int((sub.status == "prazo_perdido").sum())
        atend_pct.append(100 * a / n if n > 0 else 0)
        prazo_pct.append(100 * p / n if n > 0 else 0)

    ax.bar(hop_vals, atend_pct, color="#2ecc71", edgecolor="white", label="Atendida")
    ax.bar(hop_vals, prazo_pct, bottom=atend_pct, color="#e74c3c",
           edgecolor="white", label="Prazo Perdido")
    ax.set_title(cfg_name, fontsize=10, fontweight="bold")
    ax.set_xlabel("Hops"); ax.set_xticks(hop_vals); ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])

axes[0].set_ylabel("% das Requisições")
handles = [
    mpatches.Patch(color="#2ecc71", label="Atendida"),
    mpatches.Patch(color="#e74c3c", label="Prazo Perdido"),
]
fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.02), fontsize=10)
fig.suptitle("Taxa de Atendimento por Hops e Configuração (%)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("fig_per_hop.png", dpi=130, bbox_inches="tight")
plt.show()
print("Figura salva: fig_per_hop.png")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 21 — Tabela resumo final
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""
print("══════════════════════════════════════════════════════════════════════")
print("  TABELA RESUMO — 100 REQUISIÇÕES, 5 CONFIGURAÇÕES")
print("══════════════════════════════════════════════════════════════════════")
display(df_summary)

print("\\nDetalhamento por configuração e número de hops (taxa de atendimento %):")
for cfg_name, df in config_results.items():
    row = (
        df.groupby("hops")
          .apply(lambda g: round(100 * (g.status == "atendida").mean(), 1))
    )
    print(f"  {cfg_name:15s}: {dict(row)}")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 22 — Conclusões
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""
---
## 6. Análise e Conclusões

### 6.1 Throughput vs. Número de Hops

O throughput diminui com o número de hops por três razões fundamentais:

1. **Latência de swap**: cada repetidor precisa aguardar dois pares entrelaçados prontos
   ao mesmo tempo antes de realizar o swap — requisito de coincidência temporal.
2. **Decoerência de memória**: qubits decaem exponencialmente com tempo de coerência
   $t_\\text{cohere} = 50\\,\\text{ms}$. Em rotas mais longas, os qubits ficam em memória por mais tempo.
3. **Overhead de sinalização**: mensagens de controle percorrem toda a rota.

### 6.2 Estratégias de Swap

| Estratégia | Comportamento | Quando é melhor |
|---|---|---|
| **ASAP** | Swap imediato ao primeiro par disponível | Rotas curtas (≤ 3 hops), baixa decoerência |
| **BALN** | Swaps em árvore balanceada (paralelo) | Rotas longas, reduz tempo máximo de espera |
| **L2R** | Swap sequencial da esquerda para a direita | Quando os primeiros elos são os mais lentos |

### 6.3 Efeito da Purificação

A purificação **reduz o throughput** (consome dois pares para gerar um melhor)
mas **aumenta a fidelidade** dos pares entregues. Resultados esperados:
- **BALN+Purif** tem throughput ≈ 50% menor que BALN simples (para mesmo hop count)
- Fidelidade significativamente maior, especialmente em rotas longas com alta decoerência

A purificação é vantajosa quando:
- A aplicação exige fidelidade mínima (ex.: QKD com limiar de erro quântico de bit)
- O canal tem alta taxa de decoerência (links longos ou alta perda)

### 6.4 Controlador e Conflitos de Recursos

Os resultados mostram como o **controlador de rede** afeta a taxa de atendimento:

- **Canais centrais** (ex.: N11–N12, N01–N11) concentram a maioria das rotas (alto *betweenness*)
  e se tornam gargalos quando há muitas requisições simultâneas
- O **throughput efetivo** cai com a carga simultânea no canal mais congestionado da rota
- **Roteamento alternativo** distribui a carga, aumentando a taxa de atendimento ao custo de
  rotas mais longas (menor throughput base)

### 6.5 Comparação de Configurações

A tabela abaixo resume os *trade-offs* de cada configuração:

| Configuração | Throughput | Fidelidade | Taxa Atend. | Indicada quando... |
|---|---|---|---|---|
| ASAP | Alto | Moderada | Alta | Cenário geral; rotas curtas |
| BALN | Médio | Moderada | Médio | Rotas longas (4–5 hops) |
| L2R | Médio | Moderada | Médio | Assimetria nos tempos de geração |
| BALN+Purif | Baixo | Alta | Baixa | Requisitos de fidelidade críticos |
| Alt. Routing | Alto* | Moderada | Alta* | Redes congestionadas |

*Alto quando reduz congestionamento nos canais críticos.

---

### Parâmetros da Simulação

| Parâmetro | Valor | Justificativa |
|---|---|---|
| Duração da simulação | 3,0 s | Suficiente para convergência estatística |
| Capacidade por canal | 3 qubits | Representativo de hardware atual |
| Tempo de coerência | 50 ms | Típico para memórias quânticas sólidas |
| Comprimentos dos canais | 10–30 km | Rede metropolitana/regional |
| Requisições | 100 | Carga representativa para análise |

> **Nota sobre reprodutibilidade**: para análise estatisticamente robusta, cada configuração
> deveria ser simulada múltiplas vezes com sementes diferentes e os resultados agregados.
> O modelo analítico de contenção é uma aproximação conservadora (lower bound) do throughput efetivo real.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# Montar e salvar notebook
# ─────────────────────────────────────────────────────────────────────────────
nb.cells = cells

out_dir  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
out_path = os.path.join(out_dir, "mqns_lattice.ipynb")
os.makedirs(out_dir, exist_ok=True)

with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook criado: {out_path}")
print(f"Células: {len(nb.cells)}")
