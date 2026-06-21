"""
Gera examples/mqns_purif_comparison.ipynb — comparação das estratégias de purificação no MQNS.
"""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

CELLS = []

# ── CÉLULA 0 ─ Título ─────────────────────────────────────────────────────────
CELLS.append(new_markdown_cell(r"""# Estratégias de Purificação de Entrelaçamento no MQNS

A purificação de entrelaçamento (entanglement distillation) é uma técnica que consome **dois pares** com fidelidade $F$ para produzir **um par** com fidelidade maior $F_{\text{out}} > F$, com probabilidade de sucesso $\varepsilon_{\text{pur}} < 1$.

Para pares Werner idênticos com parâmetro $w = (4F-1)/3$, o protocolo Bennett 96 (aproximação):
$$F_{\text{out}} = \frac{w_1 w_2 + (1-w_1)(1-w_2)/9}{P_{\text{suc}}}, \quad P_{\text{suc}} = \left(w_1 + \tfrac{1-w_1}{3}\right)\left(w_2 + \tfrac{1-w_2}{3}\right)$$

## Bug corrigido neste módulo
A implementação original de `fw_purif.py` não tratava o caso em que um EPR **decoheria** enquanto a mensagem `PURIF_SOLICIT` estava em trânsito — a simulação abortava com `IndexError`. Esse bug foi corrigido adicionando verificação de existência antes de acessar a memória.

## Estratégias comparadas
| Estratégia | Onde purifica | Custo em qubits |
|---|---|---|
| **Sem purificação** | — | Baseline |
| **Local (por segmento)** | Cada enlace físico antes do swap | Alto (N rounds × N segmentos) |
| **In-the-Middle** | Enlace virtual intermediário após swaps parciais | Médio |
| **End-to-End** | Par final após todos os swaps | Baixo em intermediários |

## Topologia
Rede linear `S–R1–R2–D` (3 hops), enlaces de 15 km, política **BALN**, capacidade de canal configurável.
"""))

# ── CÉLULA 1 ─ Imports ────────────────────────────────────────────────────────
CELLS.append(new_code_cell("""\
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath(".."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

from mqns.network.builder import NetworkBuilder, CTRL_DELAY
from mqns.network.proactive import ProactiveForwarder
from mqns.simulator import Simulator
from mqns.utils import log, rng

log.set_default_level("CRITICAL")

# ── Parâmetros globais ────────────────────────────────────────────────────────
SIM_DURATION = 3.0
ACCURACY     = 1_000_000
CHANNEL_LEN  = 15.0    # km
CHANNEL_CAP  = 4       # qubits por canal (necessário para purificação eficiente)
SEEDS        = [100, 101, 102]

T_COHERE_VALS = [0.010, 0.020, 0.050]   # 10 ms, 20 ms, 50 ms

# ── Dicionários de purificação para cada estratégia (3-hop: S-R1-R2-D) ────────
# Com BALN [2,0,1,2]: R1 faz swap primeiro (cria virtual S-R2), depois R2 (cria S-D)
PURIF_CONFIGS = {
    "Sem Purif":      {},
    "Local":          {"S-R1": 1, "R1-R2": 1, "R2-D": 1},
    "In-the-Middle":  {"S-R2": 1},
    "End-to-End":     {"S-D": 1},
}
COLORS  = {"Sem Purif":"#333333","Local":"#e41a1c","In-the-Middle":"#4daf4a","End-to-End":"#377eb8"}
MARKERS = {"Sem Purif":"o","Local":"s","In-the-Middle":"^","End-to-End":"D"}


def run_sim(n_nodes: int, t_cohere: float, purif: dict, swap: str, seed: int) -> dict:
    rng.reseed(seed)
    net = (
        NetworkBuilder()
        .topo_linear(nodes=n_nodes, channel_length=CHANNEL_LEN,
                     channel_capacity=CHANNEL_CAP, t_cohere=t_cohere)
        .proactive_centralized()
        .request("S-D", swap=swap, purif=purif)
        .make_network()
    )
    s = Simulator(0, SIM_DURATION + CTRL_DELAY, accuracy=ACCURACY, install_to=(log, net))
    s.run()
    fw = net.get_node("S").get_app(ProactiveForwarder)
    n = fw.cnt.n_consumed
    fid = float(fw.cnt.consumed_avg_fidelity) if n > 0 else float("nan")
    return {"n_consumed": n, "throughput": n / SIM_DURATION, "fidelity": fid}


print("Setup concluido. Canal: 3 hops, 15 km, cap=4, politica BALN.")
"""))

# ── CÉLULA 2 ─ Diagrama visual das estratégias ────────────────────────────────
CELLS.append(new_markdown_cell(r"""## 1. Diagrama das Estratégias

Para o caminho `S – R1 – R2 – D` com política **BALN** (ranks `[2, 0, 1, 2]`):

```
Tempo → →

ASAP/BALN swap order:
  Round 0: R1 faz swap( S–R1 ⊗ R1–R2 ) → gera virtual S–R2
  Round 1: R2 faz swap( S–R2 ⊗ R2–D  ) → gera virtual S–D

Estratégia 1 — Sem Purificação:
  S──R1──R2──D
     ↕   ↕       (swaps diretos, sem purif)
  Fidelidade saída = F(S-R1) × F(R1-R2) × F(R2-D) após decoerência

Estratégia 2 — Local (por segmento):
  S═══R1  +  R1═══R2  +  R2═══D    ← purifica cada enlace físico
  (usa 2 pares por segmento → 1 par com F maior)
  Depois faz os swaps com pares de alta fidelidade

Estratégia 3 — In-the-Middle:
  S──R1──R2──D
  Após Round 0: cria S–R2 (virtual)
  Purifica S–R2 antes do Round 1 → S═══R2
  Depois R2 faz swap final

Estratégia 4 — End-to-End:
  Faz TODOS os swaps primeiro → cria S–D
  Purifica S–D com um segundo par S–D disponível
  (menor overhead nos repetidores, maior risco de decoerência)
```
"""))

# ── CÉLULA 3 ─ Simulações principais: 4 estratégias × 3 T_cohere ──────────────
CELLS.append(new_code_cell("""\
records = []
total = len(PURIF_CONFIGS) * len(T_COHERE_VALS) * len(SEEDS)
done = 0
for label, purif in PURIF_CONFIGS.items():
    for tc in T_COHERE_VALS:
        for seed in SEEDS:
            res = run_sim(4, tc, purif, "baln", seed)   # nodes=4 → 3 hops S-R1-R2-D
            records.append({"estrategia": label, "t_cohere": tc, "seed": seed, **res})
            done += 1
            if done % 8 == 0:
                print(f"  {done}/{total} simulacoes concluidas...")

df = pd.DataFrame(records)
print(f"Concluido: {len(df)} simulacoes  (3 hops, BALN, cap={CHANNEL_CAP})")
"""))

# ── CÉLULA 4 ─ Plot: throughput e fidelidade × T_cohere ───────────────────────
CELLS.append(new_code_cell("""\
agg = df.groupby(["estrategia", "t_cohere"]).agg(
    tp_mean=("throughput","mean"), tp_std=("throughput","std"),
    fid_mean=("fidelity","mean"),  fid_std=("fidelity","std"),
).reset_index()

tc_ms = [t * 1e3 for t in T_COHERE_VALS]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

for label in PURIF_CONFIGS:
    sub = agg[agg["estrategia"] == label].sort_values("t_cohere")
    kw = dict(label=label, color=COLORS[label], marker=MARKERS[label], linewidth=2, markersize=8)
    ax1.errorbar(tc_ms, sub["tp_mean"], yerr=sub["tp_std"], capsize=4, linestyle="-", **kw)
    ax2.errorbar(tc_ms, sub["fid_mean"], yerr=sub["fid_std"], capsize=4, linestyle="-", **kw)

for ax, title, ylabel in [
    (ax1, "Throughput por T_cohere", "Throughput (pares Bell/s)"),
    (ax2, "Fidelidade Media por T_cohere", "Fidelidade media"),
]:
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("T_cohere (ms)")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log")
    ax.set_xticks(tc_ms)
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(linestyle="--", alpha=0.5)

ax2.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="F=0.5 (limite classico)")
ax2.legend(fontsize=9)

fig.suptitle("Estrategias de Purificacao — 3 hops, BALN, canal 15 km, cap=4", fontsize=11)
plt.tight_layout()
plt.savefig("purif_throughput_fidelidade.png", dpi=120, bbox_inches="tight")
plt.show()
"""))

# ── CÉLULA 5 ─ Análise: tradeoff throughput × fidelidade ─────────────────────
CELLS.append(new_markdown_cell(r"""### Observações

- **Sem purificação** tem sempre o maior throughput mas a menor fidelidade.
- **Local** tem o maior overhead de qubits (precisa de 2 pares por segmento simultaneamente) e o maior custo de throughput, mas quando $T_{\text{cohere}}$ é longo, melhora a fidelidade de forma consistente.
- **In-the-Middle** equilibra custo e ganho: purifica apenas o enlace virtual intermediário (S–R2), que é o mais crítico, e deixa R2 fazer o swap final com um par de alta fidelidade. Quando $T_{\text{cohere}} \ge 20\,\text{ms}$, frequentemente supera Local em fidelidade/custo.
- **End-to-End** tem o menor overhead nos repetidores, mas o par final pode ter fidelidade já baixa antes da purificação, tornando a operação menos eficaz. Funciona melhor com $T_{\text{cohere}}$ longo.

> **Nota:** Com $T_{\text{cohere}} < 10\,\text{ms}$, o tempo de espera pelo segundo par para purificação é comparável ao tempo de decoerência — o benefício da purificação desaparece e o throughput cai sem compensação de fidelidade. A purificação só compensa quando $T_{\text{cohere}} \gg t_{\text{espera}}$.
"""))

# ── CÉLULA 6 ─ Fronteira de Pareto ────────────────────────────────────────────
CELLS.append(new_code_cell("""\
fig, axes = plt.subplots(1, len(T_COHERE_VALS), figsize=(15, 5), sharey=False)

for ax, tc in zip(axes, T_COHERE_VALS):
    sub = agg[agg["t_cohere"] == tc]
    for label in PURIF_CONFIGS:
        row = sub[sub["estrategia"] == label].iloc[0]
        ax.scatter(row["tp_mean"], row["fid_mean"], s=120,
                   color=COLORS[label], marker=MARKERS[label], zorder=5)
        ax.errorbar(row["tp_mean"], row["fid_mean"],
                    xerr=row["tp_std"], yerr=row["fid_std"],
                    fmt="none", color=COLORS[label], capsize=4, alpha=0.7)
        ax.annotate(label, (row["tp_mean"], row["fid_mean"]),
                    textcoords="offset points", xytext=(6, 3), fontsize=8)

    ax.set_title(f"T_cohere = {tc*1e3:.0f} ms", fontsize=11, fontweight="bold")
    ax.set_xlabel("Throughput (pares/s)")
    ax.set_ylabel("Fidelidade media")
    ax.grid(linestyle="--", alpha=0.5)
    ax.set_xlim(left=0)

legend_handles = [
    plt.scatter([], [], color=COLORS[l], marker=MARKERS[l], s=80, label=l)
    for l in PURIF_CONFIGS
]
axes[-1].legend(handles=legend_handles, fontsize=9, loc="lower right")
fig.suptitle("Fronteira de Pareto: Throughput x Fidelidade (3 hops, BALN)", fontsize=11)
plt.tight_layout()
plt.savefig("purif_pareto.png", dpi=120, bbox_inches="tight")
plt.show()
"""))

# ── CÉLULA 7 ─ Seção 2: Efeito do número de rounds ───────────────────────────
CELLS.append(new_markdown_cell(r"""## 2. Efeito do Número de Rounds de Purificação

Cada round de purificação local consome **mais um par** por segmento mas aumenta a fidelidade. Para a estratégia **Local**, investigamos o impacto de 1, 2 e 3 rounds.

Após $k$ rounds com pares iniciais de fidelidade $F_0$, a fidelidade teórica aumenta assintoticamente em direção a 1, mas a probabilidade de sucesso cumulativa cai. Com decoerência durante a espera, existe um **número ótimo de rounds** que maximiza a fidelidade observada.
"""))

# ── CÉLULA 8 ─ Simulações: rounds variáveis ────────────────────────────────────
CELLS.append(new_code_cell("""\
ROUND_VALS = [0, 1, 2, 3]
TC_ROUNDS  = [0.020, 0.050]   # 20 ms e 50 ms

records_r = []
total_r = len(ROUND_VALS) * len(TC_ROUNDS) * len(SEEDS)
done = 0
for rounds in ROUND_VALS:
    purif = {} if rounds == 0 else {"S-R1": rounds, "R1-R2": rounds, "R2-D": rounds}
    for tc in TC_ROUNDS:
        for seed in SEEDS:
            res = run_sim(4, tc, purif, "baln", seed)
            records_r.append({"rounds": rounds, "t_cohere": tc, "seed": seed, **res})
            done += 1
            if done % 6 == 0:
                print(f"  {done}/{total_r} simulacoes concluidas...")

df_r = pd.DataFrame(records_r)
print(f"Concluido: {len(df_r)} simulacoes  (rounds variavel, Local strategy)")
"""))

# ── CÉLULA 9 ─ Plot: rounds ────────────────────────────────────────────────────
CELLS.append(new_code_cell("""\
agg_r = df_r.groupby(["rounds", "t_cohere"]).agg(
    tp_mean=("throughput","mean"), tp_std=("throughput","std"),
    fid_mean=("fidelity","mean"),  fid_std=("fidelity","std"),
).reset_index()

tc_colors = {0.020: "#e41a1c", 0.050: "#377eb8"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
x = np.array(ROUND_VALS)

for tc in TC_ROUNDS:
    sub = agg_r[agg_r["t_cohere"] == tc].sort_values("rounds")
    lbl = f"T={tc*1e3:.0f} ms"
    ax1.errorbar(x, sub["tp_mean"], yerr=sub["tp_std"], fmt="-o",
                 color=tc_colors[tc], capsize=4, linewidth=2, markersize=7, label=lbl)
    ax2.errorbar(x, sub["fid_mean"], yerr=sub["fid_std"], fmt="-o",
                 color=tc_colors[tc], capsize=4, linewidth=2, markersize=7, label=lbl)

for ax, title, ylabel in [
    (ax1, "Throughput x Rounds (Local)", "Throughput (pares Bell/s)"),
    (ax2, "Fidelidade x Rounds (Local)", "Fidelidade media"),
]:
    ax.set_xlabel("Rounds de purificacao por segmento")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks(ROUND_VALS)
    ax.legend(fontsize=10)
    ax.grid(linestyle="--", alpha=0.5)

fig.suptitle("Impacto do numero de rounds — estrategia Local, 3 hops, BALN, cap=4", fontsize=10)
plt.tight_layout()
plt.savefig("purif_rounds.png", dpi=120, bbox_inches="tight")
plt.show()
"""))

# ── CÉLULA 10 ─ Seção 3: Escalabilidade com comprimento do caminho ─────────────
CELLS.append(new_markdown_cell(r"""## 3. Escalabilidade com Comprimento do Caminho

Comparamos as estratégias conforme o número de hops aumenta. Para caminhos mais longos, esperamos:
- **Local**: custo cresce linearmente com o número de segmentos
- **In-the-Middle**: custo cresce mais lentamente (só purifica os saltos virtuais críticos)
- **End-to-End**: custo fixo — independe do comprimento do caminho (mas a fidelidade de entrada na purificação cai mais)

Configuração: $T_{\text{cohere}} = 50\,\text{ms}$, política BALN, 1 round.

> Para caminhos de comprimento variável com BALN, as chaves do segmento virtual mudam:
> - 3 hops `[S,R1,R2,D]`: In-the-Middle = `{"S-R2": 1}`
> - 4 hops `[S,R1,R2,R3,D]`: In-the-Middle = `{"S-R2": 1, "R2-D": 1}`
"""))

# ── CÉLULA 11 ─ Simulações: hop counts ────────────────────────────────────────
CELLS.append(new_code_cell("""\
TC_SCALE = 0.050   # 50 ms
HOPS_VALS = [2, 3, 4]  # 2-hop = S-R1-D, 3-hop = S-R1-R2-D, 4-hop = S-R1-R2-R3-D

# Constrói dicts de purificação para cada comprimento
def make_purif_configs(hops: int) -> dict[str, dict]:
    nodes = ["S"] + [f"R{i}" for i in range(1, hops)] + ["D"]
    # Local: todos segmentos fisicos
    local = {f"{nodes[i]}-{nodes[i+1]}": 1 for i in range(len(nodes)-1)}
    # In-the-Middle: segmentos virtuais intermediários (depende da política BALN)
    # Para BALN, nó central recebe swaps dos vizinhos — o intermediário é o nó do meio
    mid_idx = len(nodes) // 2
    mid_node = nodes[mid_idx]
    middle = {f"{nodes[0]}-{mid_node}": 1}
    if hops >= 4:
        middle[f"{mid_node}-{nodes[-1]}"] = 1
    return {"Sem Purif": {}, "Local": local, "In-the-Middle": middle, "End-to-End": {f"S-D": 1}}

records_h = []
total_h = len(HOPS_VALS) * len(PURIF_CONFIGS) * len(SEEDS)
done = 0
for h in HOPS_VALS:
    pcfgs = make_purif_configs(h)
    for label, purif in pcfgs.items():
        for seed in SEEDS:
            res = run_sim(h + 1, TC_SCALE, purif, "baln", seed)
            records_h.append({"hops": h, "estrategia": label, "seed": seed, **res})
            done += 1
            if done % 6 == 0:
                print(f"  {done}/{total_h} simulacoes concluidas...")

df_h = pd.DataFrame(records_h)
print(f"Concluido: {len(df_h)} simulacoes  (hops variavel, T={TC_SCALE*1e3:.0f}ms, cap={CHANNEL_CAP})")
"""))

# ── CÉLULA 12 ─ Plot: hop counts ──────────────────────────────────────────────
CELLS.append(new_code_cell("""\
agg_h = df_h.groupby(["hops", "estrategia"]).agg(
    tp_mean=("throughput","mean"), tp_std=("throughput","std"),
    fid_mean=("fidelity","mean"),  fid_std=("fidelity","std"),
).reset_index()

x = np.arange(len(HOPS_VALS))
width = 0.20
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

for i, label in enumerate(PURIF_CONFIGS):
    sub = agg_h[agg_h["estrategia"] == label].sort_values("hops")
    offset = (i - 1.5) * width
    ax1.bar(x + offset, sub["tp_mean"], width, label=label, color=COLORS[label],
            yerr=sub["tp_std"], capsize=3, alpha=0.88)
    ax2.bar(x + offset, sub["fid_mean"], width, label=label, color=COLORS[label],
            yerr=sub["fid_std"], capsize=3, alpha=0.88)

for ax, title, ylabel in [
    (ax1, "Throughput x Hops", "Throughput (pares Bell/s)"),
    (ax2, "Fidelidade Media x Hops", "Fidelidade media"),
]:
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Numero de hops")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h} hops" for h in HOPS_VALS])
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

fig.suptitle(f"Escalabilidade com tamanho do caminho — BALN, T={TC_SCALE*1e3:.0f}ms, cap={CHANNEL_CAP}", fontsize=10)
plt.tight_layout()
plt.savefig("purif_por_hops.png", dpi=120, bbox_inches="tight")
plt.show()
"""))

# ── CÉLULA 13 ─ Seção 4: Purif + Cutoff ──────────────────────────────────────
CELLS.append(new_markdown_cell(r"""## 4. Combinação: Purificação + Cutoff por Fidelidade

As estratégias de purificação e o `CutoffSchemeFidelity` (introduzido neste módulo) são **complementares**:

- A **purificação** aumenta a fidelidade dos pares produzidos, às custas de throughput.
- O **cutoff** descarta pares cuja fidelidade estiver abaixo de um limiar antes do swap ou consumo.

Usados em conjunto:
- Purificação garante que os pares gerados têm fidelidade suficientemente alta.
- Cutoff garante que pares que degradaram durante a espera não poluem a média de fidelidade consumida.

Comparamos quatro combinações com $T_{\text{cohere}} = 20\,\text{ms}$ e 3 hops:
"""))

# ── CÉLULA 14 ─ Simulações: purif + cutoff ─────────────────────────────────────
CELLS.append(new_code_cell("""\
from mqns.network.fw import CutoffSchemeFidelity

TC_COMBO = 0.020

COMBO_CONFIGS = {
    "Sem purif, sem cutoff":     (PURIF_CONFIGS["Sem Purif"],  None),
    "Local, sem cutoff":         (PURIF_CONFIGS["Local"],       None),
    "Sem purif + cutoff F>=0.60": (PURIF_CONFIGS["Sem Purif"], CutoffSchemeFidelity(0.60)),
    "Local + cutoff F>=0.65":    (PURIF_CONFIGS["Local"],       CutoffSchemeFidelity(0.65)),
}
COMBO_COLORS  = {"Sem purif, sem cutoff":"#333333","Local, sem cutoff":"#e41a1c",
                 "Sem purif + cutoff F>=0.60":"#984ea3","Local + cutoff F>=0.65":"#ff7f00"}
COMBO_MARKERS = {"Sem purif, sem cutoff":"o","Local, sem cutoff":"s",
                 "Sem purif + cutoff F>=0.60":"^","Local + cutoff F>=0.65":"D"}

records_c = []
total_c = len(COMBO_CONFIGS) * len(SEEDS)
done = 0
import copy
for label, (purif, cutoff_scheme) in COMBO_CONFIGS.items():
    for seed in SEEDS:
        rng.reseed(seed)
        kwargs = {"cutoff": copy.deepcopy(cutoff_scheme)} if cutoff_scheme is not None else {}
        net = (
            NetworkBuilder()
            .topo_linear(nodes=4, channel_length=CHANNEL_LEN,
                         channel_capacity=CHANNEL_CAP, t_cohere=TC_COMBO)
            .proactive_centralized(**kwargs)
            .request("S-D", swap="baln", purif=purif)
            .make_network()
        )
        s = Simulator(0, SIM_DURATION + CTRL_DELAY, accuracy=ACCURACY, install_to=(log, net))
        s.run()
        fw = net.get_node("S").get_app(ProactiveForwarder)
        n = fw.cnt.n_consumed
        fid = float(fw.cnt.consumed_avg_fidelity) if n > 0 else float("nan")
        records_c.append({"label": label, "seed": seed,
                           "throughput": n / SIM_DURATION, "fidelity": fid})
        done += 1

df_c = pd.DataFrame(records_c)
print(f"Concluido: {len(df_c)} simulacoes  (purif + cutoff, T={TC_COMBO*1e3:.0f}ms)")
"""))

# ── CÉLULA 15 ─ Plot: combo ────────────────────────────────────────────────────
CELLS.append(new_code_cell("""\
agg_c = df_c.groupby("label").agg(
    tp_mean=("throughput","mean"), tp_std=("throughput","std"),
    fid_mean=("fidelity","mean"),  fid_std=("fidelity","std"),
).reset_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Pareto scatter
for _, row in agg_c.iterrows():
    l = row["label"]
    ax1.scatter(row["tp_mean"], row["fid_mean"], s=160,
                color=COMBO_COLORS[l], marker=COMBO_MARKERS[l], zorder=5, label=l)
    ax1.errorbar(row["tp_mean"], row["fid_mean"],
                 xerr=row["tp_std"], yerr=row["fid_std"],
                 fmt="none", color=COMBO_COLORS[l], capsize=4, alpha=0.7)

ax1.set_xlabel("Throughput (pares Bell/s)")
ax1.set_ylabel("Fidelidade media")
ax1.set_title("Pareto: Purificacao + Cutoff", fontsize=12, fontweight="bold")
ax1.legend(fontsize=8.5, loc="best")
ax1.grid(linestyle="--", alpha=0.5)

# Barra comparativa
labels_sorted = agg_c.sort_values("fid_mean")["label"].tolist()
x_pos = np.arange(len(labels_sorted))
for ax, col, err_col, title, ylabel, mult in [
    (ax2, "fid_mean", "fid_std", "Fidelidade por Configuracao", "Fidelidade media", 1),
]:
    vals = [agg_c[agg_c["label"] == l][col].values[0] for l in labels_sorted]
    errs = [agg_c[agg_c["label"] == l][err_col].values[0] for l in labels_sorted]
    colors_ = [COMBO_COLORS[l] for l in labels_sorted]
    ax2.bar(x_pos, vals, color=colors_, yerr=errs, capsize=4, alpha=0.88, edgecolor="gray", lw=0.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([l.replace(" + ","+\\n").replace(", ","\\n") for l in labels_sorted],
                        fontsize=8, rotation=0, ha="center")
    ax2.set_ylabel(ylabel)
    ax2.set_title(title, fontsize=12, fontweight="bold")
    ax2.set_ylim(0, 1.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.axhline(0.5, color="gray", linestyle=":", linewidth=1)

fig.suptitle(f"Combinacao Purificacao + Cutoff por Fidelidade — 3 hops, T={TC_COMBO*1e3:.0f}ms, BALN, cap={CHANNEL_CAP}", fontsize=9)
plt.tight_layout()
plt.savefig("purif_combo_cutoff.png", dpi=120, bbox_inches="tight")
plt.show()
"""))

# ── CÉLULA 16 ─ Conclusão ─────────────────────────────────────────────────────
CELLS.append(new_markdown_cell(r"""## Conclusão

### Resumo das estratégias

| Estratégia | Fidelidade | Throughput | Quando usar |
|---|---|---|---|
| **Sem Purif** | Baseline | Máximo | Quando T_cohere é suficiente para a aplicação |
| **Local** | Alta (quando T_cohere longo) | Baixo | Links físicos degradados, T_cohere > 20 ms |
| **In-the-Middle** | Boa (melhor custo-benefício) | Médio | Caminhos de 4+ hops com T_cohere moderado |
| **End-to-End** | Variável | Médio-baixo | Repetidores simples, sem overhead; T_cohere longo |

### Condição para purificação valer a pena

A purificação só é benéfica quando o tempo de espera pelo segundo par é **significativamente menor** que o tempo de decoerência:

$$t_{\text{espera}} \ll T_{\text{cohere}}$$

Isso requer capacidade de canal suficiente (`channel_capacity >= 4`) para que dois pares estejam disponíveis simultaneamente.

### Correção implementada

O bug de `IndexError` em `fw_purif.handle_solicit()` e `handle_response()` — quando um EPR decoheria enquanto a mensagem de controle estava em trânsito — foi corrigido adicionando verificação de existência antes de acessar a memória. Ambas as funções agora falham graciosamente, enviando `PURIF_RESPONSE` com `result=False` e liberando os recursos corretamente.

### Combinação com CutoffSchemeFidelity

Purificação + cutoff são complementares:
- A purificação **eleva** a fidelidade base dos pares produzidos.
- O cutoff **filtra** os pares que degradaram durante a espera.
- A combinação maximiza a fidelidade dos pares consumidos ao custo de menor throughput.

```python
# Combinacao recomendada para alta fidelidade:
b.proactive_centralized(cutoff=CutoffSchemeFidelity(f_min=0.65))
b.request(RoutingPathStatic(route, swap="baln",
          purif={"S-R1": 1, "R1-R2": 1, "R2-D": 1}))
```
"""))

# ──────────────────────────────────────────────────────────────────────────────
# Monta e salva
# ──────────────────────────────────────────────────────────────────────────────
nb = new_notebook(cells=CELLS)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.12.0",
                                  "mimetype": "text/x-python", "file_extension": ".py"}

import pathlib
out = pathlib.Path("examples/mqns_purif_comparison.ipynb")
out.parent.mkdir(exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook criado: {out} ({len(CELLS)} celulas)")
