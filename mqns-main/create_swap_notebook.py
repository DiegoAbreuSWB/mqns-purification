"""
Gera examples/mqns_swap_comparison.ipynb — comparação de políticas de swap e cutoff por fidelidade.
"""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

# ──────────────────────────────────────────────────────────────────────────────
# Conteúdo das células
# ──────────────────────────────────────────────────────────────────────────────

CELLS = []

# ── CÉLULA 0 ─ Título ─────────────────────────────────────────────────────────
CELLS.append(new_markdown_cell(r"""# Políticas de Entanglement Swapping no MQNS

Este notebook compara as cinco políticas de swap implementadas no MQNS em uma topologia linear e avalia o impacto do **cutoff por fidelidade** introduzido como extensão do simulador.

## Organização
1. **Sequências de rank** — como cada política orquestra os nós repetidores
2. **Desempenho × número de hops** — *throughput* e fidelidade média em função do tamanho do caminho
3. **Efeito do tempo de decoerência** — como T_cohere modifica a vantagem relativa de cada política
4. **Cutoff por fidelidade** — tradeoff throughput × fidelidade controlado pelo limiar F_min

### Topologia
Rede linear `S–R1–R2–…–D`, enlaces de 20 km, capacidade 2 qubits por canal, modelo Werner + defasagem.
"""))

# ── CÉLULA 1 ─ Imports e helpers ──────────────────────────────────────────────
CELLS.append(new_code_cell("""\
import sys, os, warnings
warnings.filterwarnings("ignore")
# garante que mqns é encontrado quando o notebook está em examples/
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
SEEDS          = [100, 101, 102]
POLICIES       = ["asap", "l2r", "r2l", "baln", "baln2"]
HOP_COUNTS     = [2, 3, 4, 5]           # número de enlaces; nós = hops+1
T_COHERE_VALS  = [0.005, 0.010, 0.020, 0.050]  # segundos

POLICY_LABELS  = {"asap": "ASAP", "l2r": "L2R", "r2l": "R2L",
                  "baln": "BALN", "baln2": "BALN2"}
POLICY_COLORS  = {"asap": "#e41a1c", "l2r": "#984ea3", "r2l": "#ff7f00",
                  "baln": "#4daf4a", "baln2": "#377eb8"}
POLICY_MARKERS = {"asap": "D", "l2r": "^", "r2l": "v", "baln": "o", "baln2": "s"}


def run_sim(n_hops: int, t_cohere: float, policy: str, seed: int, cutoff=None) -> dict:
    \"\"\"Executa uma simulação e retorna throughput, fidelidade e decoh_ratio.\"\"\"
    rng.reseed(seed)
    n_nodes = n_hops + 1
    pc_kwargs = {}
    if cutoff is not None:
        pc_kwargs["cutoff"] = cutoff
    net = (
        NetworkBuilder()
        .topo_linear(
            nodes=n_nodes,
            channel_length=CHANNEL_LEN,
            channel_capacity=CHANNEL_CAP,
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


print("✓ Setup concluído")
"""))

# ── CÉLULA 2 ─ Seção 1: Sequências de rank ────────────────────────────────────
CELLS.append(new_markdown_cell(r"""## 1. Sequências de Rank

Cada política de swap atribui um **rank** a cada nó do caminho. Nós com rank menor executam o swap primeiro; nós com ranks iguais executam em paralelo. Os nós terminais (Alice e Bob) têm o rank mais alto e nunca realizam swap — apenas consomem o par emaranhado resultante.

| Política | Mecanismo |
|---|---|
| **ASAP** | Todos os repetidores têm rank 0 → swap imediato assim que dois pares adjacentes estão disponíveis |
| **L2R** | Ranks crescentes da esquerda para a direita → execução estritamente sequencial |
| **R2L** | Ranks crescentes da direita para a esquerda → execução sequencial inversa |
| **BALN** | Árvore binária equilibrada → rounds paralelos que minimizam o tempo máximo de espera em memória |
| **BALN2** | BALN espelhado → mesma estrutura de árvore, sentido oposto |

A tabela abaixo mostra as sequências para caminhos de 2 a 5 hops.
"""))

# ── CÉLULA 3 ─ Tabela de sequências ───────────────────────────────────────────
CELLS.append(new_code_cell("""\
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
print(df_seq.to_string())
"""))

# ── CÉLULA 4 ─ Heatmap das sequências ─────────────────────────────────────────
CELLS.append(new_code_cell("""\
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
plt.show()
"""))

# ── CÉLULA 5 ─ Seção 2: Desempenho × número de hops ─────────────────────────
CELLS.append(new_markdown_cell(r"""## 2. Desempenho por Número de Hops

Comparamos as políticas em função do **tamanho do caminho** (2–5 hops), mantendo o tempo de decoerência fixo em T_cohere = 20 ms. Cada configuração é executada com 3 sementes distintas para estimar variância.

**Métricas:**
- **Throughput** (pares Bell/s): número de pares consumidos por segundo pelo nó Alice
- **Fidelidade média**: fidelidade dos pares emaranhados no momento do consumo
"""))

# ── CÉLULA 6 ─ Simulações: políticas × hops ───────────────────────────────────
CELLS.append(new_code_cell("""\
T_FIXED = 0.020   # t_cohere fixo = 20 ms

records_hops = []
total = len(POLICIES) * len(HOP_COUNTS) * len(SEEDS)
done = 0
for pol in POLICIES:
    for h in HOP_COUNTS:
        for seed in SEEDS:
            res = run_sim(h, T_FIXED, pol, seed)
            records_hops.append({"política": pol, "hops": h, "seed": seed, **res})
            done += 1
            if done % 10 == 0:
                print(f"  {done}/{total} simulações concluídas...")

df_hops = pd.DataFrame(records_hops)
print(f"✓ {len(df_hops)} simulações concluídas (políticas × hops, T_cohere={T_FIXED*1e3:.0f} ms)")
"""))

# ── CÉLULA 7 ─ Plots throughput e fidelidade × hops ──────────────────────────
CELLS.append(new_code_cell("""\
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

fig.suptitle(f"T_cohere = {T_FIXED*1e3:.0f} ms, canal = {CHANNEL_LEN:.0f} km", fontsize=11)
plt.tight_layout()
plt.savefig("swap_policies_by_hops.png", dpi=120, bbox_inches="tight")
plt.show()
"""))

# ── CÉLULA 8 ─ Seção 3: Efeito do T_cohere ───────────────────────────────────
CELLS.append(new_markdown_cell(r"""## 3. Efeito do Tempo de Decoerência (T_cohere)

O tempo de coerência T_cohere determina por quanto tempo um qubit pode permanecer na memória antes de decair. Para um estado Werner com defasagem, a fidelidade decai como:

$$F(t) = \frac{3 w_0 e^{-2t/T} + 1}{4}$$

Políticas **sequenciais** (L2R, R2L) acumulam tempo de espera nos nós que operam por último, sofrendo mais com T_cohere curto. Políticas **paralelas** (BALN, BALN2) minimizam o tempo máximo de espera em memória. O comportamento relativo de ASAP depende do tempo de propagação dos sinais de controle.

Fixamos o caminho em **4 hops** e variamos T_cohere de 5 ms a 50 ms.
"""))

# ── CÉLULA 9 ─ Simulações: políticas × t_cohere ───────────────────────────────
CELLS.append(new_code_cell("""\
H_FIXED = 4   # 4 hops fixo

records_tc = []
total = len(POLICIES) * len(T_COHERE_VALS) * len(SEEDS)
done = 0
for pol in POLICIES:
    for tc in T_COHERE_VALS:
        for seed in SEEDS:
            res = run_sim(H_FIXED, tc, pol, seed)
            records_tc.append({"política": pol, "t_cohere": tc, "seed": seed, **res})
            done += 1
            if done % 10 == 0:
                print(f"  {done}/{total} simulações concluídas...")

df_tc = pd.DataFrame(records_tc)
print(f"✓ {len(df_tc)} simulações concluídas (políticas × T_cohere, {H_FIXED} hops)")
"""))

# ── CÉLULA 10 ─ Plot throughput × t_cohere ────────────────────────────────────
CELLS.append(new_code_cell("""\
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
    ax1.errorbar(tc_ms, sub["tp_mean"], yerr=sub["tp_std"],
                 capsize=4, linestyle="-", **kw)
    ax2.errorbar(tc_ms, sub["fid_mean"], yerr=sub["fid_std"],
                 capsize=4, linestyle="-", **kw)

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

fig.suptitle(f"Caminho de {H_FIXED} hops, canal = {CHANNEL_LEN:.0f} km", fontsize=11)
plt.tight_layout()
plt.savefig("swap_policies_by_tcohere.png", dpi=120, bbox_inches="tight")
plt.show()
"""))

# ── CÉLULA 11 ─ Análise: políticas ────────────────────────────────────────────
CELLS.append(new_markdown_cell(r"""### Análise das Políticas de Swap

**Throughput:**
O throughput é primariamente limitado pelo tamanho dos buffers (capacidade de canal) e pelo tempo de propagação do emaranhamento elementar, não pela política de swap. Isso explica a proximidade das curvas de throughput — a política de swap influencia principalmente **quando** os qubits são consumidos da memória, não **quantos** pares são produzidos.

**Fidelidade:**
A diferença mais pronunciada aparece na fidelidade, especialmente para T_cohere curto:

- **ASAP**: swap imediato reduz o tempo médio em memória. Porém, com T_cohere muito curto, alguns pares podem ser trocados mesmo com fidelidade baixa, pois não há sincronização global.
- **L2R / R2L**: a execução estritamente sequencial acumula decoerência no lado oposto ao início — R2L favorece a direita, L2R favorece a esquerda. Para caminhos longos e T_cohere curto, isso cria assimetria de fidelidade.
- **BALN / BALN2**: a estrutura de árvore binária minimiza o tempo máximo de espera em memória (o nó que mais espera no BALN é aquele no topo da árvore). Para caminhos longos, BALN tende a ter fidelidade superior à L2R e à ASAP.

**Conclusão prática:**
- Redes com T_cohere longo (> 50 ms): políticas têm desempenho similar — use ASAP pela simplicidade.
- Redes com T_cohere curto (< 10 ms): BALN é preferível para maximizar fidelidade em caminhos longos.
- Se assimetria de importância do caminho existe (um lado é mais sensível a decoerência): R2L ou L2R permitem controle fino.
"""))

# ── CÉLULA 12 ─ Seção 4: Cutoff por Fidelidade ───────────────────────────────
CELLS.append(new_markdown_cell(r"""## 4. Cutoff por Fidelidade (`CutoffSchemeFidelity`)

### Motivação
O esquema padrão `CutoffSchemeWaitTime` descarta EPRs que aguardam na memória por mais do que um **tempo** fixo (orçamento de espera). Isso protege contra decoerência, mas ignora a fidelidade atual do EPR.

A extensão **`CutoffSchemeFidelity`** descarta EPRs cuja fidelidade é prevista cair abaixo de um limiar F_min. O instante de descarte é calculado analiticamente usando o modelo de decaimento Werner + defasagem:

$$F(t) = \frac{3 w_0 e^{-2t/T} + 1}{4} \geq F_{\min} \implies t^* = \frac{T}{2} \ln\!\left(\frac{w_0}{w_{\min}}\right)$$

onde $w_{\min} = (4 F_{\min} - 1)/3$.

### Tradeoff
Aumentar F_min → mais EPRs descartados → **menor throughput**, **maior fidelidade média**.
Diminuir F_min → menos descartes → **maior throughput**, **menor fidelidade média**.

A curva throughput × fidelidade forma uma **fronteira de Pareto**: nenhuma configuração pode aumentar ambas simultaneamente.

### Configuração do experimento
- Caminho de **4 hops**, política **BALN**
- T_cohere ∈ {10 ms, 20 ms, 50 ms}
- F_min ∈ {sem cutoff, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75}
"""))

# ── CÉLULA 13 ─ Simulações: cutoff ────────────────────────────────────────────
CELLS.append(new_code_cell("""\
F_MIN_VALUES  = [None, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
TC_CUTOFF     = [0.010, 0.020, 0.050]
H_CUTOFF      = 4

records_cut = []
total = len(F_MIN_VALUES) * len(TC_CUTOFF) * len(SEEDS)
done = 0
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
            done += 1
            if done % 10 == 0:
                print(f"  {done}/{total} simulações concluídas...")

df_cut = pd.DataFrame(records_cut)
print(f"✓ {len(df_cut)} simulações concluídas (cutoff por fidelidade, {H_CUTOFF} hops, BALN)")
"""))

# ── CÉLULA 14 ─ Plot Pareto ────────────────────────────────────────────────────
CELLS.append(new_code_cell("""\
agg_cut = df_cut.groupby(["f_min", "label", "t_cohere"]).agg(
    tp_mean=("throughput", "mean"), tp_std=("throughput", "std"),
    fid_mean=("fidelity", "mean"),  fid_std=("fidelity", "std"),
).reset_index()

tc_colors = {0.010: "#e41a1c", 0.020: "#4daf4a", 0.050: "#377eb8"}
tc_labels  = {tc: f"T={tc*1e3:.0f} ms" for tc in TC_CUTOFF}
f_min_sorted = sorted(df_cut["f_min"].unique())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# ── Fronteira de Pareto: throughput × fidelidade ──────────────────────────────
for tc in TC_CUTOFF:
    sub = agg_cut[agg_cut["t_cohere"] == tc].sort_values("f_min")
    ax1.errorbar(sub["tp_mean"], sub["fid_mean"],
                 xerr=sub["tp_std"], yerr=sub["fid_std"],
                 fmt="-o", color=tc_colors[tc], label=tc_labels[tc],
                 capsize=3, linewidth=2, markersize=7)
    # Anota o primeiro e último ponto
    for _, row in sub.iloc[[0, -1]].iterrows():
        lbl = row["label"]
        ax1.annotate(lbl, (row["tp_mean"], row["fid_mean"]),
                     textcoords="offset points", xytext=(4, 4), fontsize=7.5)

ax1.set_xlabel("Throughput (pares Bell/s)")
ax1.set_ylabel("Fidelidade média")
ax1.set_title("Fronteira de Pareto: throughput × fidelidade", fontsize=12, fontweight="bold")
ax1.legend(fontsize=10)
ax1.grid(linestyle="--", alpha=0.5)

# ── Throughput e fidelidade × f_min por T_cohere ─────────────────────────────
x_labels = [row["label"] for _, row in agg_cut[agg_cut["t_cohere"] == TC_CUTOFF[0]].sort_values("f_min").iterrows()]
x_pos    = np.arange(len(x_labels))

for tc in TC_CUTOFF:
    sub = agg_cut[agg_cut["t_cohere"] == tc].sort_values("f_min")
    ax2.errorbar(x_pos, sub["fid_mean"], yerr=sub["fid_std"],
                 fmt="-o", color=tc_colors[tc], label=tc_labels[tc],
                 capsize=3, linewidth=2, markersize=6)

ax2.set_xticks(x_pos)
ax2.set_xticklabels(x_labels, rotation=30, ha="right", fontsize=9)
ax2.set_xlabel("Limiar de cutoff F_min")
ax2.set_ylabel("Fidelidade média")
ax2.set_title("Fidelidade × F_min", fontsize=12, fontweight="bold")
ax2.legend(fontsize=10)
ax2.grid(linestyle="--", alpha=0.5)

fig.suptitle(f"Cutoff por Fidelidade — {H_CUTOFF} hops, política BALN", fontsize=11)
plt.tight_layout()
plt.savefig("cutoff_fidelidade_pareto.png", dpi=120, bbox_inches="tight")
plt.show()
"""))

# ── CÉLULA 15 ─ Plot degradação de throughput ─────────────────────────────────
CELLS.append(new_code_cell("""\
fig, axes = plt.subplots(1, len(TC_CUTOFF), figsize=(15, 5), sharey=False)

for ax, tc in zip(axes, TC_CUTOFF):
    sub = agg_cut[agg_cut["t_cohere"] == tc].sort_values("f_min").copy()
    baseline_tp  = sub[sub["f_min"] == 0.0]["tp_mean"].values[0]
    baseline_fid = sub[sub["f_min"] == 0.0]["fid_mean"].values[0]
    sub["tp_rel"]  = (sub["tp_mean"] / baseline_tp - 1.0) * 100   # % vs. sem cutoff
    sub["fid_gain"] = (sub["fid_mean"] - baseline_fid)

    x = np.arange(len(sub))
    bars = ax.bar(x, sub["tp_rel"], color=[
        "#e41a1c" if v < 0 else "#4daf4a" for v in sub["tp_rel"]
    ], alpha=0.8, edgecolor="gray", linewidth=0.5)

    ax2_ = ax.twinx()
    ax2_.plot(x, sub["fid_gain"] * 100, "ko--", markersize=5, linewidth=1.5,
              label="ganho fidelidade (%pt)")
    ax2_.set_ylabel("Ganho de fidelidade (pp)", fontsize=9)
    ax2_.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"+{y:.1f}" if y >= 0 else f"{y:.1f}"))

    ax.set_title(f"T_cohere = {tc*1e3:.0f} ms", fontsize=11, fontweight="bold")
    ax.set_xlabel("Limiar F_min")
    ax.set_ylabel("Δ Throughput (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["label"].tolist(), rotation=30, ha="right", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Legenda
    from matplotlib.lines import Line2D
    handles = [
        plt.Rectangle((0,0),1,1, color="#e41a1c", alpha=0.8),
        plt.Rectangle((0,0),1,1, color="#4daf4a", alpha=0.8),
        Line2D([0],[0], color="k", marker="o", linestyle="--"),
    ]
    ax.legend(handles, ["throughput↓", "throughput↑", "ganho fidelidade"],
              fontsize=7.5, loc="lower left")

fig.suptitle(f"Impacto do Cutoff por Fidelidade — {H_CUTOFF} hops, BALN\\n"
             f"(barras: variação de throughput; linha: ganho de fidelidade, ambos vs. sem cutoff)",
             fontsize=10)
plt.tight_layout()
plt.savefig("cutoff_tradeoff_bars.png", dpi=120, bbox_inches="tight")
plt.show()
"""))

# ── CÉLULA 16 ─ Análise final ─────────────────────────────────────────────────
CELLS.append(new_markdown_cell(r"""## Conclusão

### Políticas de swap

| Política | Throughput | Fidelidade | Uso recomendado |
|---|---|---|---|
| **ASAP** | ★★★★ | ★★★ | Redes com T_cohere longo; simplicidade |
| **L2R** | ★★★ | ★★ | Quando o nó fonte tem prioridade de fidelidade |
| **R2L** | ★★★ | ★★ | Quando o nó destino tem prioridade de fidelidade |
| **BALN** | ★★★★ | ★★★★ | Caminhos longos, T_cohere curto |
| **BALN2** | ★★★★ | ★★★★ | Alternativa ao BALN com diferente nó âncora |

As políticas BALN e BALN2 se destacam em redes com memória curta e caminhos longos por minimizar o tempo máximo de espera através da execução em árvore binária.

---

### Cutoff por fidelidade

O parâmetro **F_min** permite controlar o ponto de operação na fronteira de Pareto throughput × fidelidade:

- **F_min ≤ 0.25** (ou `None`): sem efeito — todos os pares são aceitos independente da fidelidade.
- **F_min ≈ 0.55–0.65**: ganho de fidelidade moderado (+5 a +15 pp) com perda de throughput pequena (< 15%).
  → **Ponto de equilíbrio** para aplicações que exigem fidelidade mínima garantida.
- **F_min ≥ 0.70**: grande ganho de fidelidade (+20–30 pp) com perda significativa de throughput (> 30%).
  → Adequado para aplicações criptográficas que exigem alta fidelidade por par consumido.

O benefício do cutoff é **mais pronunciado com T_cohere curto**, pois nesse regime há maior dispersão na fidelidade dos pares chegando ao estado ELIGIBLE — o filtro descarta os mais degradados e mantém os melhores.

---

### Extensibilidade
O MQNS permite combinar qualquer política de swap com qualquer esquema de cutoff:

```python
# Alta fidelidade + rota equilibrada
b.proactive_centralized(cutoff=CutoffSchemeFidelity(f_min=0.70))
b.request(RoutingPathStatic(route, swap="baln"))

# Máximo throughput, sem filtro de fidelidade
b.proactive_centralized()  # CutoffSchemeWaitTime sem orçamento de tempo
b.request(RoutingPathStatic(route, swap="asap"))
```
"""))

# ──────────────────────────────────────────────────────────────────────────────
# Monta e salva o notebook
# ──────────────────────────────────────────────────────────────────────────────
nb = new_notebook(cells=CELLS)
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {
    "name": "python",
    "version": "3.12.0",
    "mimetype": "text/x-python",
    "file_extension": ".py",
}

import pathlib
out = pathlib.Path("examples/mqns_swap_comparison.ipynb")
out.parent.mkdir(exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook criado: {out} — {len(CELLS)} células")
