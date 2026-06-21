"""Gera mqns_demo.ipynb com simulações, tabelas e gráficos."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py", "mimetype": "text/x-python",
        "name": "python", "pygments_lexer": "ipython3", "version": "3.13.0",
    },
}

def md(t):  return nbf.v4.new_markdown_cell(t)
def code(t): return nbf.v4.new_code_cell(t)

cells = []

# ════════════════════════════════════════════════════════════════
# TÍTULO
# ════════════════════════════════════════════════════════════════
cells.append(md("""\
# Simulador de Redes Quânticas — MQNS

O **MQNS (Multiverse Quantum Network Simulator)** é um simulador por eventos discretos para avaliação \
comparativa de **estratégias de roteamento de entrelaçamento quântico** em redes heterogêneas e dinâmicas.

---

### O que acontece numa simulação?

```
Alice (S) ──────── Repetidor (R) ──────── Bob (D)
            20 km               20 km
```

1. O **controlador** calcula a rota S → R → D via Dijkstra e envia instruções a cada nó
2. A **Link Layer** de cada nó gera continuamente pares EPR elementares nos enlaces
3. O **Forwarder** de cada nó executa swaps e purificações para estender o entrelaçamento
4. Cada par EPR entregue end-to-end conta como uma **requisição satisfeita**

---

### Cenários explorados

| # | Cenário | Variável |
|---|---------|----------|
| 1 | Simulação básica (3 nós, 1 requisição) | Métricas completas de uma única run |
| 2 | Efeito do tempo de coerência T₂ | t_cohere ∈ [5ms … 200ms] |
| 3 | Estratégias de swap (5 nós) | asap / l2r / r2l / baln |
| 4 | Múltiplas requisições simultâneas | 2 pares src-dst independentes |
"""))

# ════════════════════════════════════════════════════════════════
# IMPORTS
# ════════════════════════════════════════════════════════════════
cells.append(code("""\
import sys, warnings
sys.path.insert(0, 'c:/Users/diego/Desktop/mqns-main/mqns-main')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
from IPython.display import display

from mqns.network.builder import CTRL_DELAY, NetworkBuilder
from mqns.network.fw import Forwarder
from mqns.network.protocol.link_layer import LinkLayerCounters
from mqns.simulator import Simulator
from mqns.utils import log, rng

log.set_default_level("CRITICAL")

plt.rcParams.update({
    'figure.dpi': 110, 'font.size': 11,
    'axes.grid': True, 'grid.alpha': 0.3,
    'axes.spines.top': False, 'axes.spines.right': False,
})

# ── constantes globais ──
SIM_DURATION = 2.0   # duração de cada simulação (s)
SEED_BASE    = 100   # semente base
RUNS         = 3     # execuções por configuração

print("Dependências carregadas com sucesso ✓")
"""))

# ════════════════════════════════════════════════════════════════
# SEÇÃO 1 — SIMULAÇÃO BÁSICA
# ════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 1. Simulação básica — rede linear de 3 nós

### Parâmetros
- **Topologia**: S → R → D, enlaces de 20 km cada
- **Memória**: 3 qubits por canal por direção (buffer-space multiplexing)
- **Tempo de coerência**: T₂ = 20 ms
- **Estratégia de swap**: `asap` (assim que possível)
- **Duração**: 2 segundos de simulação
"""))

cells.append(code("""\
def run_simulation(
    nodes=("S", "R", "D"),
    channel_length=20.0,
    channel_capacity=3,
    t_cohere=0.02,
    swap="asap",
    purif=None,
    seed=42,
):
    \"\"\"Executa uma simulação linear e retorna dicionário de métricas.\"\"\"
    rng.reseed(seed)
    src, dst = nodes[0], nodes[-1]

    net = (
        NetworkBuilder()
        .topo_linear(
            nodes=nodes,
            t_cohere=t_cohere,
            channel_length=channel_length,
            channel_capacity=channel_capacity,
        )
        .proactive_centralized()
        .request(f"{src}-{dst}", swap=swap, purif=purif or {})
        .make_network()
    )
    s = Simulator(0, SIM_DURATION + CTRL_DELAY, accuracy=1_000_000, install_to=(log, net))
    s.run()

    fw = net.get_node(src).get_app(Forwarder)
    ll = LinkLayerCounters.aggregate(net.nodes)
    return {
        "throughput_eps":  fw.cnt.n_consumed / SIM_DURATION,
        "avg_fidelity":    fw.cnt.consumed_avg_fidelity,
        "n_consumed":      fw.cnt.n_consumed,
        "n_entg":          fw.cnt.n_entg,
        "n_eligible":      fw.cnt.n_eligible,
        "n_swapped":       fw.cnt.n_swapped,
        "n_swap_conflict": fw.cnt.n_swap_conflict,
        "n_purif":         sum(fw.cnt.n_purif) if fw.cnt.n_purif else 0,
        "n_cutoff":        sum(fw.cnt.n_cutoff) if fw.cnt.n_cutoff else 0,
        "ll_n_etg":        ll.n_etg,
        "ll_n_attempts":   ll.n_attempts,
        "ll_n_decoh":      ll.n_decoh,
        "decoh_ratio":     ll.decoh_ratio,
    }

print("Executando simulação de demonstração...")
demo = run_simulation(t_cohere=0.02, seed=42)
print(f"Concluído — {demo['n_consumed']} EPRs end-to-end entregues em {SIM_DURATION:.0f}s "
      f"({demo['throughput_eps']:.2f} EPR/s)")
"""))

cells.append(code("""\
# ── Tabela completa de métricas ──
metrics_info = [
    ("throughput_eps",  "Throughput",           "EPR/s", "Pares EPR end-to-end por segundo"),
    ("avg_fidelity",    "Fidelidade média",      "—",     "Qualidade média dos pares entregues (0–1)"),
    ("n_consumed",      "EPRs entregues",        "un.",   "Total de requisições satisfeitas"),
    ("n_entg",          "Entangl. elementares",  "un.",   "EPRs elementares recebidos pelo source"),
    ("n_eligible",      "Qubits elegíveis",      "un.",   "Qubits prontos p/ swap (após purificação)"),
    ("n_swapped",       "Swaps realizados",      "un.",   "Swaps bem-sucedidos"),
    ("n_swap_conflict", "Conflitos de swap",     "un.",   "Swaps abortados por decisão conflitante"),
    ("n_purif",         "Purificações",          "un.",   "Rounds de purificação concluídos"),
    ("n_cutoff",        "Descartes por cutoff",  "un.",   "Qubits descartados por exceder wait-time"),
    ("ll_n_etg",        "Entangl. total rede",   "un.",   "Entanglements em todos os nós"),
    ("ll_n_attempts",   "Tentativas rede",       "un.",   "Total de tentativas de geração EPR"),
    ("ll_n_decoh",      "Decoerências",          "un.",   "Qubits que descoeriram na memória"),
    ("decoh_ratio",     "Taxa decoerência",      "%",     "n_decoh / n_etg"),
]

rows = []
for key, label, unit, desc in metrics_info:
    v = demo[key]
    fmt = f"{v*100:.1f}%" if key == "decoh_ratio" else (f"{v:.4f}" if isinstance(v, float) else str(v))
    rows.append({"Métrica": label, "Valor": fmt, "Unidade": unit, "Descrição": desc})

df_demo = pd.DataFrame(rows)
display(
    df_demo.style
    .set_caption("Métricas completas — demo: S–R–D, t_cohere=20ms, swap=asap, 3 qubits/canal")
    .set_table_styles([
        {"selector": "th", "props": [("background-color","#2c3e50"),("color","white"),("font-weight","bold")]},
        {"selector": "tr:nth-child(even)", "props": [("background-color","#f2f3f4")]},
    ])
    .hide(axis="index")
)
"""))

# ════════════════════════════════════════════════════════════════
# SEÇÃO 2 — EFEITO DO T_COHERE
# ════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 2. Efeito do tempo de coerência (T₂)

O **tempo de coerência** T₂ define por quanto tempo um qubit sobrevive na memória antes de descoerir.

- **T₂ curto** → qubits expiram antes dos swaps → baixo throughput, alta taxa de decoerência
- **T₂ longo** → qubits persistem → mais tempo para coordenar swaps → alto throughput
- A fidelidade cai com T₂ curto porque qubits precisam esperar mais em proporção ao seu tempo de vida

**Configuração**: S–R–D, 3 qubits/canal, 3 runs por ponto, 2s de simulação cada.
"""))

cells.append(code("""\
T_COHERE_VALUES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]  # segundos
rows_t = []

print(f"Varrendo {len(T_COHERE_VALUES)} valores de T₂ x {RUNS} runs = "
      f"{len(T_COHERE_VALUES)*RUNS} simulações...")

for t_cohere in T_COHERE_VALUES:
    batch = [run_simulation(t_cohere=t_cohere, seed=SEED_BASE + i) for i in range(RUNS)]
    rates = [r["throughput_eps"] for r in batch]
    fids  = [r["avg_fidelity"]   for r in batch]
    decoh = [r["decoh_ratio"]    for r in batch]
    rows_t.append({
        "T₂ (ms)":           round(t_cohere * 1000, 1),
        "Throughput (EPR/s)": f"{np.mean(rates):.2f} ± {np.std(rates):.2f}",
        "Fidelidade média":   f"{np.mean(fids):.4f} ± {np.std(fids):.4f}",
        "Taxa decoerência":   f"{np.mean(decoh)*100:.1f}%",
        "_r_mean": np.mean(rates), "_r_std": np.std(rates),
        "_f_mean": np.mean(fids),  "_f_std": np.std(fids),
        "_d_mean": np.mean(decoh),
    })
    print(f"  T₂={t_cohere*1000:5.1f}ms → {np.mean(rates):.2f} EPR/s | "
          f"F={np.mean(fids):.4f} | decoh={np.mean(decoh)*100:.1f}%")

df_t = pd.DataFrame(rows_t)
print("\\nConcluído!")
"""))

cells.append(code("""\
# ── Tabela resumo ──
cols = ["T₂ (ms)", "Throughput (EPR/s)", "Fidelidade média", "Taxa decoerência"]
display(
    df_t[cols].style
    .set_caption("Efeito de T₂ — S–R–D, 3 qubits/canal")
    .set_table_styles([
        {"selector": "th", "props": [("background-color","#1a5276"),("color","white")]},
        {"selector": "tr:nth-child(even)", "props": [("background-color","#eaf4fb")]},
    ])
    .hide(axis="index")
)
"""))

cells.append(code("""\
# ── Gráficos: throughput, fidelidade e decoerência ──
t_ms   = [r["T₂ (ms)"]   for r in rows_t]
r_mean = [r["_r_mean"]   for r in rows_t]
r_std  = [r["_r_std"]    for r in rows_t]
f_mean = [r["_f_mean"]   for r in rows_t]
f_std  = [r["_f_std"]    for r in rows_t]
d_mean = [r["_d_mean"]   for r in rows_t]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
fig.suptitle("Efeito do Tempo de Coerência T₂  —  S–R–D, 3 qubits/canal", fontweight="bold")

ax = axes[0]
ax.errorbar(t_ms, r_mean, yerr=r_std, fmt="o-", color="#2980b9", capsize=5, lw=2)
ax.set_xscale("log"); ax.set_xlabel("T₂ (ms)"); ax.set_ylabel("Throughput (EPR/s)")
ax.set_title("Throughput vs T₂")

ax = axes[1]
ax.errorbar(t_ms, f_mean, yerr=f_std, fmt="s-", color="#27ae60", capsize=5, lw=2)
ax.set_xscale("log"); ax.set_xlabel("T₂ (ms)"); ax.set_ylabel("Fidelidade média")
ax.set_title("Fidelidade vs T₂"); ax.set_ylim(0, 1.05)
ax.axhline(0.5, color="gray", ls="--", lw=1, label="limite útil (0.5)")
ax.legend(fontsize=9)

ax = axes[2]
ax.plot(t_ms, [d*100 for d in d_mean], "^-", color="#e74c3c", lw=2, ms=7)
ax.set_xscale("log"); ax.set_xlabel("T₂ (ms)"); ax.set_ylabel("Taxa decoerência (%)")
ax.set_title("Decoerência vs T₂")
ax.yaxis.set_major_formatter(mticker.PercentFormatter())

plt.tight_layout()
plt.savefig("c:/Users/diego/Desktop/mqns-main/mqns-main/examples/fig_tcohere.png",
            dpi=140, bbox_inches="tight")
plt.show()
"""))

# ════════════════════════════════════════════════════════════════
# SEÇÃO 3 — ESTRATÉGIAS DE SWAP
# ════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 3. Estratégias de swap — rede de 5 nós

Com múltiplos repetidores, a **ordem em que os swaps são executados** impacta diretamente o throughput,\
 pois qubits precisam estar disponíveis nos dois lados ao mesmo tempo.

```
S ──20km── R1 ──25km── R2 ──20km── R3 ──25km── D
```

| Política | SwapSequence (S, R1, R2, R3, D) | Comportamento |
|----------|----------------------------------|---------------|
| `asap`   | `[1, 0, 0, 0, 1]`              | Paralelo — R1, R2, R3 swappam imediatamente |
| `l2r`    | `[3, 0, 1, 2, 3]`              | Sequencial esquerda → direita |
| `r2l`    | `[3, 2, 1, 0, 3]`              | Sequencial direita → esquerda |
| `baln`   | `[2, 0, 1, 0, 2]`              | Árvore balanceada — R1 e R3 primeiro, R2 depois |

> **Nota**: números menores na SwapSequence = swap acontece antes.
"""))

cells.append(code("""\
NODES_5   = ("S", "R1", "R2", "R3", "D")
LENGTHS_5 = [20, 25, 20, 25]
POLICIES  = ["asap", "l2r", "r2l", "baln"]
T_FIXED   = 0.02

def run_sim_5nodes(swap, seed):
    rng.reseed(seed)
    net = (
        NetworkBuilder()
        .topo_linear(
            nodes=NODES_5, t_cohere=T_FIXED,
            channel_length=LENGTHS_5, channel_capacity=3,
        )
        .proactive_centralized()
        .request("S-D", swap=swap)
        .make_network()
    )
    s = Simulator(0, SIM_DURATION + CTRL_DELAY, accuracy=1_000_000, install_to=(log, net))
    s.run()
    fw = net.get_node("S").get_app(Forwarder)
    ll = LinkLayerCounters.aggregate(net.nodes)
    return {
        "throughput_eps": fw.cnt.n_consumed / SIM_DURATION,
        "avg_fidelity":   fw.cnt.consumed_avg_fidelity,
        "n_swapped":      fw.cnt.n_swapped,
        "decoh_ratio":    ll.decoh_ratio,
    }

rows_swap = []
print(f"Comparando {len(POLICIES)} políticas x {RUNS} runs = {len(POLICIES)*RUNS} simulações...")

for policy in POLICIES:
    batch = [run_sim_5nodes(policy, SEED_BASE + i) for i in range(RUNS)]
    rates = [r["throughput_eps"] for r in batch]
    fids  = [r["avg_fidelity"]   for r in batch]
    rows_swap.append({
        "Política":           policy,
        "Throughput (EPR/s)": f"{np.mean(rates):.2f} ± {np.std(rates):.2f}",
        "Fidelidade média":   f"{np.mean(fids):.4f} ± {np.std(fids):.4f}",
        "_r_mean": np.mean(rates), "_r_std": np.std(rates),
        "_f_mean": np.mean(fids),
    })
    print(f"  {policy:5s} → {np.mean(rates):.2f} EPR/s | F={np.mean(fids):.4f}")

df_swap = pd.DataFrame(rows_swap)
print("\\nConcluído!")
"""))

cells.append(code("""\
# ── Tabela + gráfico de barras ──
cols = ["Política", "Throughput (EPR/s)", "Fidelidade média"]
display(
    df_swap[cols].style
    .set_caption("Comparação de estratégias de swap — S–R1–R2–R3–D, T₂=20ms, 3 qubits/canal")
    .set_table_styles([
        {"selector": "th", "props": [("background-color","#6c3483"),("color","white")]},
        {"selector": "tr:nth-child(even)", "props": [("background-color","#f5eef8")]},
    ])
    .hide(axis="index")
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
fig.suptitle("Comparação de Estratégias de Swap  —  5 nós, T₂=20ms", fontweight="bold")

policies = [r["Política"] for r in rows_swap]
colors   = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]

ax1.bar(policies, [r["_r_mean"] for r in rows_swap],
        yerr=[r["_r_std"] for r in rows_swap],
        color=colors, capsize=6, edgecolor="black", lw=0.7)
ax1.set_ylabel("Throughput (EPR/s)"); ax1.set_title("Throughput por política")
ax1.set_xlabel("Estratégia de swap")

ax2.bar(policies, [r["_f_mean"] for r in rows_swap],
        color=colors, edgecolor="black", lw=0.7)
ax2.set_ylabel("Fidelidade média"); ax2.set_title("Fidelidade por política")
ax2.set_xlabel("Estratégia de swap"); ax2.set_ylim(0, 1.0)
ax2.axhline(0.5, color="gray", ls="--", lw=1)

plt.tight_layout()
plt.savefig("c:/Users/diego/Desktop/mqns-main/mqns-main/examples/fig_swap.png",
            dpi=140, bbox_inches="tight")
plt.show()
"""))

# ════════════════════════════════════════════════════════════════
# SEÇÃO 4 — MÚLTIPLAS REQUISIÇÕES
# ════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 4. Múltiplas requisições simultâneas

Neste cenário, **duas requisições independentes** são processadas ao mesmo tempo em caminhos distintos \
(sem nós compartilhados).

```
Alice (A) ──20km── R1 ──20km── Bob (B)     ← Requisição 1: A→B
Carol (C) ──25km── R2 ──25km── Dave (D)    ← Requisição 2: C→D
```

Investigamos como a **capacidade de memória** (qubits por canal) afeta o throughput de cada par \
e o throughput total da rede.

> Mais qubits por canal = mais pares EPR elementares sendo gerados em paralelo = mais requisições satisfeitas por segundo.
"""))

cells.append(code("""\
def run_multi_request(channel_capacity=3, t_cohere=0.02, seed=42):
    \"\"\"Dois pares independentes: A-B via R1, e C-D via R2.\"\"\"
    rng.reseed(seed)
    net = (
        NetworkBuilder()
        .topo(
            channels=[
                ("A-R1", 20),
                ("R1-B", 20),
                ("C-R2", 25),
                ("R2-D", 25),
            ],
            channel_capacity=channel_capacity,
            t_cohere=t_cohere,
        )
        .proactive_centralized()
        .request("A-B")
        .request("C-D")
        .make_network()
    )
    s = Simulator(0, SIM_DURATION + CTRL_DELAY, accuracy=1_000_000, install_to=(log, net))
    s.run()

    fw_a = net.get_node("A").get_app(Forwarder)
    fw_c = net.get_node("C").get_app(Forwarder)
    ll   = LinkLayerCounters.aggregate(net.nodes)
    return {
        "ab_rate":     fw_a.cnt.n_consumed / SIM_DURATION,
        "cd_rate":     fw_c.cnt.n_consumed / SIM_DURATION,
        "total_rate":  (fw_a.cnt.n_consumed + fw_c.cnt.n_consumed) / SIM_DURATION,
        "ab_fid":      fw_a.cnt.consumed_avg_fidelity,
        "cd_fid":      fw_c.cnt.consumed_avg_fidelity,
        "decoh_ratio": ll.decoh_ratio,
    }

CAPACITIES = [1, 2, 3, 4]
rows_mux   = []

print(f"Testando {len(CAPACITIES)} capacidades x {RUNS} runs = {len(CAPACITIES)*RUNS} simulações...")

for cap in CAPACITIES:
    batch    = [run_multi_request(channel_capacity=cap, seed=SEED_BASE + i) for i in range(RUNS)]
    ab_rates = [r["ab_rate"]    for r in batch]
    cd_rates = [r["cd_rate"]    for r in batch]
    tot      = [r["total_rate"] for r in batch]
    ab_fids  = [r["ab_fid"]     for r in batch]
    cd_fids  = [r["cd_fid"]     for r in batch]
    rows_mux.append({
        "Qubits/canal":  cap,
        "A→B (EPR/s)":  f"{np.mean(ab_rates):.2f} ± {np.std(ab_rates):.2f}",
        "C→D (EPR/s)":  f"{np.mean(cd_rates):.2f} ± {np.std(cd_rates):.2f}",
        "Total (EPR/s)": f"{np.mean(tot):.2f} ± {np.std(tot):.2f}",
        "Fid. A→B":     f"{np.mean(ab_fids):.4f}",
        "Fid. C→D":     f"{np.mean(cd_fids):.4f}",
        "_ab":  np.mean(ab_rates), "_ab_s": np.std(ab_rates),
        "_cd":  np.mean(cd_rates), "_cd_s": np.std(cd_rates),
        "_tot": np.mean(tot),      "_tot_s": np.std(tot),
    })
    print(f"  cap={cap}  A→B: {np.mean(ab_rates):.2f} EPR/s | "
          f"C→D: {np.mean(cd_rates):.2f} EPR/s | total: {np.mean(tot):.2f} EPR/s")

df_mux = pd.DataFrame(rows_mux)
print("\\nConcluído!")
"""))

cells.append(code("""\
# ── Tabela múltiplas requisições ──
cols = ["Qubits/canal", "A→B (EPR/s)", "C→D (EPR/s)", "Total (EPR/s)", "Fid. A→B", "Fid. C→D"]
display(
    df_mux[cols].style
    .set_caption("Múltiplas requisições simultâneas: A→B e C→D, T₂=20ms")
    .set_table_styles([
        {"selector": "th", "props": [("background-color","#1e8449"),("color","white")]},
        {"selector": "tr:nth-child(even)", "props": [("background-color","#eafaf1")]},
    ])
    .hide(axis="index")
)

# ── Gráfico agrupado ──
caps  = [r["Qubits/canal"] for r in rows_mux]
ab_m  = [r["_ab"]  for r in rows_mux]; ab_s  = [r["_ab_s"]  for r in rows_mux]
cd_m  = [r["_cd"]  for r in rows_mux]; cd_s  = [r["_cd_s"]  for r in rows_mux]
tot_m = [r["_tot"] for r in rows_mux]; tot_s = [r["_tot_s"] for r in rows_mux]

x = np.arange(len(caps)); w = 0.26
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(x - w, ab_m,  width=w, yerr=ab_s,  label="Req. A→B", color="#2980b9",
       capsize=5, edgecolor="black", lw=0.7)
ax.bar(x,     cd_m,  width=w, yerr=cd_s,  label="Req. C→D", color="#27ae60",
       capsize=5, edgecolor="black", lw=0.7)
ax.bar(x + w, tot_m, width=w, yerr=tot_s, label="Total",     color="#e67e22",
       capsize=5, edgecolor="black", lw=0.7)
ax.set_xticks(x)
ax.set_xticklabels([f"{c} qubit{'s' if c>1 else ''}/canal" for c in caps])
ax.set_ylabel("Throughput (EPR/s)")
ax.set_title("Throughput por requisição vs capacidade de memória\\n(A→R1→B  e  C→R2→D, T₂=20ms)")
ax.legend()
plt.tight_layout()
plt.savefig("c:/Users/diego/Desktop/mqns-main/mqns-main/examples/fig_multireq.png",
            dpi=140, bbox_inches="tight")
plt.show()
"""))

# ════════════════════════════════════════════════════════════════
# SEÇÃO 5 — PAINEL FINAL
# ════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 5. Painel comparativo e referência de métricas

### Métricas nativas do MQNS

#### `ForwarderCounters` — acessado via `node.get_app(Forwarder).cnt`

| Atributo | Tipo | Descrição |
|----------|------|-----------|
| `n_consumed` | `int` | Pares EPR end-to-end entregues **(requisições satisfeitas)** |
| `consumed_avg_fidelity` | `float` | Fidelidade média dos pares consumidos |
| `consumed_fidelity_values` | `list[float]` | Lista completa (requer `cnt.enable_collect_all()`) |
| `n_entg` | `int` | EPRs elementares recebidos da link layer |
| `n_eligible` | `int` | Qubits que completaram purificação |
| `n_swapped` | `int` | Swaps bem-sucedidos (`n_swapped_s + n_swapped_p`) |
| `n_swap_conflict` | `int` | Swaps abortados por conflito paralelo |
| `n_purif[i]` | `list[int]` | Qubits que completaram o round `i` de purificação |
| `n_cutoff` | `list[int]` | Qubits descartados por cutoff por round/lado |

#### `LinkLayerCounters` — via `LinkLayerCounters.aggregate(net.nodes)`

| Atributo | Tipo | Descrição |
|----------|------|-----------|
| `n_etg` | `int` | Entanglements elementares gerados (nó primário) |
| `n_attempts` | `int` | Total de tentativas de geração EPR |
| `n_decoh` | `int` | Qubits que descoeriram antes de serem usados |
| `decoh_ratio` | `float` | `n_decoh / n_etg` — proporção de desperdício |

#### `QuantumMemory` — via `node.memory`

| Atributo | Descrição |
|----------|-----------|
| `capacity` | Capacidade total (qubits alocados) |
| `count` | Qubits atualmente ocupados |
| `find(pred)` | Iterator de qubits filtrados por estado, canal ou path |
"""))

cells.append(code("""\
# ── Painel resumo: os 3 cenários lado a lado ──
fig = plt.figure(figsize=(15, 4.5))
fig.suptitle("Painel Resumo — Cenários 2, 3 e 4", fontsize=13, fontweight="bold")
gs = GridSpec(1, 3, figure=fig, wspace=0.38)

# (a) T_cohere
ax1 = fig.add_subplot(gs[0])
ax1.errorbar(t_ms, r_mean, yerr=r_std, fmt="o-", color="#2980b9", capsize=4, lw=2, ms=5)
ax1.set_xscale("log"); ax1.set_title("(a) Throughput vs T₂\\n3 nós, asap")
ax1.set_xlabel("T₂ (ms)"); ax1.set_ylabel("EPR/s")

# (b) Swap policies
ax2 = fig.add_subplot(gs[1])
ax2.bar(policies, [r["_r_mean"] for r in rows_swap],
        yerr=[r["_r_std"] for r in rows_swap],
        color=colors, capsize=5, edgecolor="black", lw=0.7)
ax2.set_title("(b) Swap: 5 nós, T₂=20ms"); ax2.set_xlabel("Política"); ax2.set_ylabel("EPR/s")

# (c) Multi-req
ax3 = fig.add_subplot(gs[2])
ax3.bar(x - w, ab_m, width=w, label="A→B", color="#2980b9", edgecolor="black", lw=0.7)
ax3.bar(x,     cd_m, width=w, label="C→D", color="#27ae60", edgecolor="black", lw=0.7)
ax3.bar(x + w, tot_m,width=w, label="Total",color="#e67e22", edgecolor="black", lw=0.7)
ax3.set_xticks(x); ax3.set_xticklabels(caps)
ax3.set_title("(c) Multi-req vs capacidade\\nT₂=20ms")
ax3.set_xlabel("Qubits/canal"); ax3.set_ylabel("EPR/s"); ax3.legend(fontsize=9)

plt.tight_layout()
plt.savefig("c:/Users/diego/Desktop/mqns-main/mqns-main/examples/fig_painel.png",
            dpi=140, bbox_inches="tight")
plt.show()
print("Todos os gráficos salvos em examples/fig_*.png")
"""))

# ════════════════════════════════════════════════════════════════
# SALVA O NOTEBOOK
# ════════════════════════════════════════════════════════════════
nb.cells = cells
output = r'c:\Users\diego\Desktop\mqns-main\mqns-main\examples\mqns_demo.ipynb'
with open(output, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"Notebook salvo em: {output}")
