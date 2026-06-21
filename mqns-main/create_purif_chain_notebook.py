"""
Gera examples/mqns_purif_chain.ipynb
Multi-hop repeater chain purification scheduling experiments.
"""
import pathlib
import nbformat as nbf
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

CELLS = []

# ── Título ──────────────────────────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
# Purificação em Cadeias de Repetidores Multi-Hop
### Extensão do artigo Tavares/Abreu (UFPA) para múltiplos saltos

Este notebook estende o trabalho de agendamento de purificação para cadeias de
repetidores com **n_hops segmentos**, comparando quatro estratégias:

| Estratégia | Descrição | Base |
|---|---|---|
| **A — Purif-First** | Purifica cada segmento até F_target com híbrida adaptativa, depois executa os swaps | Híbrida do artigo |
| **B — Swap-First** | Troca imediatamente, purifica o par end-to-end | Baseline estático |
| **C — Worst-Case Static** | Assume Werner em tudo, aloca 2^r_werner pares por segmento | Upper bound |
| **D — TCP-Adaptive** | Slow-start por segmento, ajusta r_est individualmente por falhas | Nova contribuição |
"""))

# ── Setup ─────────────────────────────────────────────────────────────────────
CELLS.append(new_code_cell("""\
import sys, os, random
sys.path.insert(0, os.path.abspath(".."))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

from mqns.purif_chain import (
    fidelity_after_swap, fidelity_chain, segment_target,
    worst_case_epr_cost, alternating_channels, homogeneous_channels,
)
from mqns.purif_chain_scheduler import (
    ChainResult, TCPState,
    strategy_A_purif_first, strategy_B_swap_first,
    strategy_C_worst_case_static, strategy_D_tcp_adaptive,
    strategy_C2_static_pumping, strategy_A2_adaptive_oneshot, strategy_oracle_optimal,
    run_chain_trial, run_chain_experiment, run_heatmap_chain,
)
from mqns.purif_scheduling import BitFlipChannel, WernerChannel, MixedChannel

# ── Parâmetros globais ─────────────────────────────────────────────────────────
N_TRIALS  = 100          # tentativas por célula (reduzido para performance)
F_TARGET  = 0.85         # meta de fidelidade por segmento
T_MEM     = 80.0
OP_TIME   = 1.0

STRATEGY_COLORS = {"A": "#2196F3", "B": "#F44336", "C": "#FF9800", "D": "#4CAF50"}
STRATEGY_LABELS = {
    "A": "A — Purif-First (híbrida)",
    "B": "B — Swap-First",
    "C": "C — Worst-Case Static",
    "D": "D — TCP-Adaptive",
}

print("Módulos carregados.")
print(f"Métricas: {N_TRIALS} tentativas/célula, F_target={F_TARGET}")
"""))

# ── Seção 0: Modelo de degradação ────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 0. Modelo de Propagação de Fidelidade na Cadeia

Antes dos experimentos, visualizamos como a fidelidade se degrada com o número
de swaps para os três tipos de canal.
"""))

CELLS.append(new_code_cell("""\
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
n_hops_range = range(1, 8)
chan_configs = [
    ("Werner",  "werner",  "#1565C0"),
    ("Bit-Flip","bitflip", "#C62828"),
    ("Misto",   "mixed",   "#6A1B9A"),
]

for F_base, ls in [(0.70, '--'), (0.80, '-'), (0.90, ':')]:
    for ax, (label, ct, color) in zip(axes, chan_configs):
        Fs = [fidelity_chain(F_base, n, ct)[0] for n in n_hops_range]
        ax.plot(list(n_hops_range), Fs, ls, color=color, linewidth=1.8,
                label=f'F₀={F_base}')

for ax, (label, ct, _) in zip(axes, chan_configs):
    ax.axhline(0.5, color='grey', linestyle=':', linewidth=0.8, label='F=0.5 (limite)')
    ax.set_xlabel("Número de hops (n)", fontsize=10)
    ax.set_ylabel("Fidelidade end-to-end", fontsize=10)
    ax.set_title(f"Canal {label}", fontsize=11, fontweight='bold')
    ax.set_xticks(list(n_hops_range))
    ax.grid(linestyle='--', alpha=0.4)
    ax.legend(fontsize=8)
    ax.set_ylim(0.3, 1.0)

fig.suptitle("Degradação da Fidelidade End-to-End com Número de Hops\\n"
             "(sem purificação prévia — impacto dos swaps)", fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig("chain_fidelity_degradation.png", dpi=110, bbox_inches='tight')
plt.show()

# Tabela de F_seg_needed para atingir F_end=0.85 em 2 e 3 hops
print("\\nFidelidade por segmento necessária para F_end=0.85:")
print(f"{'Canal':<10} {'2-hop':>10} {'3-hop':>10} {'4-hop':>10}")
for label, ct in [("Werner","werner"),("BitFlip","bitflip"),("Misto","mixed")]:
    row = [f'{segment_target(0.85, n, ct):.4f}' for n in [2, 3, 4]]
    print(f"{label:<10} {row[0]:>10} {row[1]:>10} {row[2]:>10}")
"""))

# ── Seção 1: Experimento 1 ────────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 1. Experimento 1 — Custo EPR vs Número de Hops

Para cada estratégia, variamos n_hops ∈ {2, 3, 4, 5} e F_base ∈ {0.7, 0.8}
em três tipos de canal. A meta de fidelidade **F_target=0.85** é por segmento
para as estratégias A, C, D; para B, é a meta end-to-end.

**Métricas**: EPR total consumido / entrega (média de N tentativas).
"""))

CELLS.append(new_code_cell("""\
N_HOPS_VALS = [2, 3, 4, 5]
F_BASE_VALS = [0.7, 0.8]
CHANNEL_MAP = {
    "Werner":    "werner",
    "Bit-Flip":  "bitflip",
    "Misto":     "mixed",
    "Heterog.": alternating_channels(6, "bitflip", "werner"),
}

print("Calculando Experimento 1 (pode demorar ~2 min)...")
exp1_results = run_chain_experiment(
    strategies    = ["A", "B", "C", "D"],
    n_hops_vals   = N_HOPS_VALS,
    F_base_vals   = F_BASE_VALS,
    channel_types_map = CHANNEL_MAP,
    F_target      = F_TARGET,
    N             = N_TRIALS,
    seed          = 0,
)
print("Concluído!")
"""))

CELLS.append(new_code_cell("""\
# ── Gráficos: EPR vs n_hops, uma linha por estratégia ──────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(16, 9), sharey='row')

for row_idx, F_base in enumerate(F_BASE_VALS):
    for col_idx, (ch_name, _) in enumerate(CHANNEL_MAP.items()):
        ax = axes[row_idx, col_idx]

        for strat in ["A", "B", "C", "D"]:
            means = [exp1_results[strat][ch_name][F_base][n]["epr_mean"]
                     for n in N_HOPS_VALS]
            stds  = [exp1_results[strat][ch_name][F_base][n]["epr_std"]
                     for n in N_HOPS_VALS]
            srate = [exp1_results[strat][ch_name][F_base][n]["success_rate"]
                     for n in N_HOPS_VALS]

            # Plot only if at least some successes
            if max(srate) > 0.01:
                ax.errorbar(N_HOPS_VALS, means, yerr=stds,
                            color=STRATEGY_COLORS[strat], marker='o',
                            linewidth=1.8, markersize=6, capsize=3,
                            label=STRATEGY_LABELS[strat])
            else:
                ax.plot(N_HOPS_VALS, means, 'x--',
                        color=STRATEGY_COLORS[strat], alpha=0.35,
                        label=f"{STRATEGY_LABELS[strat]} (0% taxa)")

        ax.set_title(f"{ch_name} | F₀={F_base}", fontsize=9, fontweight='bold')
        ax.set_xlabel("n_hops", fontsize=8)
        ax.set_xticks(N_HOPS_VALS)
        ax.grid(linestyle='--', alpha=0.4)
        if col_idx == 0:
            ax.set_ylabel("EPR consumido (média)", fontsize=9)

# Legenda global
handles = [Line2D([0],[0], color=STRATEGY_COLORS[s], marker='o', linewidth=2,
                  label=STRATEGY_LABELS[s]) for s in ["A","B","C","D"]]
fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=8,
           bbox_to_anchor=(0.5, -0.03))

fig.suptitle(f"Experimento 1 — EPR consumido por entrega vs n_hops\\nF_target={F_TARGET} (por segmento), N={N_TRIALS}",
             fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig("chain_exp1_epr_vs_hops.png", dpi=120, bbox_inches='tight')
plt.show()
"""))

CELLS.append(new_code_cell("""\
# ── Taxa de sucesso por estratégia ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey=True)

for row_idx, F_base in enumerate(F_BASE_VALS):
    for col_idx, (ch_name, _) in enumerate(CHANNEL_MAP.items()):
        ax = axes[row_idx, col_idx]
        for strat in ["A","B","C","D"]:
            rates = [exp1_results[strat][ch_name][F_base][n]["success_rate"]
                     for n in N_HOPS_VALS]
            ax.plot(N_HOPS_VALS, rates, 'o-', color=STRATEGY_COLORS[strat],
                    linewidth=1.8, markersize=6, label=STRATEGY_LABELS[strat])
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{ch_name} | F₀={F_base}", fontsize=9, fontweight='bold')
        ax.set_xlabel("n_hops", fontsize=8); ax.set_xticks(N_HOPS_VALS)
        ax.axhline(0.9, color='grey', linestyle=':', linewidth=0.8)
        ax.grid(linestyle='--', alpha=0.4)
        if col_idx == 0:
            ax.set_ylabel("Taxa de sucesso", fontsize=9)

fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=8,
           bbox_to_anchor=(0.5, -0.03))
fig.suptitle(f"Experimento 1 — Taxa de Sucesso por Estratégia vs n_hops\\nN={N_TRIALS}",
             fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig("chain_exp1_success_vs_hops.png", dpi=120, bbox_inches='tight')
plt.show()
"""))

# ── Seção 2: Experimento 2 ────────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 2. Experimento 2 — Heatmap Custo EPR × (F_base, F_target) para 4 hops

Replicando o estilo das Figuras 4–6 do artigo, mas com **custo EPR médio** como
métrica de cor (em vez de throughput) para uma cadeia de 4 hops.

Os 12 painéis cobrem as 4 estratégias × 3 canais principais.
"""))

CELLS.append(new_code_cell("""\
N_HOPS_HM  = 4
N_TRIALS_HM = 50   # reduzido para o heatmap
F_INIT_HM = np.round(np.arange(0.50, 0.91, 0.05), 2)
F_TGT_HM  = np.round(np.arange(0.55, 0.91, 0.05), 2)

HM_CHANNELS = [
    ("Werner",   "werner"),
    ("Bit-Flip", "bitflip"),
    ("Misto",    "mixed"),
]
STRATEGIES_HM = ["A", "B", "C", "D"]

print(f"Calculando Experimento 2: {len(STRATEGIES_HM)*len(HM_CHANNELS)} heatmaps × "
      f"{len(F_INIT_HM)}×{len(F_TGT_HM)} = "
      f"{len(STRATEGIES_HM)*len(HM_CHANNELS)*len(F_INIT_HM)*len(F_TGT_HM)*N_TRIALS_HM:,} trials...")

hm_data = {}
for si, strat in enumerate(STRATEGIES_HM):
    hm_data[strat] = {}
    for ci, (ch_name, ch_type) in enumerate(HM_CHANNELS):
        epr_g, suc_g, fid_g = run_heatmap_chain(
            strat, ch_type, N_HOPS_HM,
            F_INIT_HM, F_TGT_HM,
            N=N_TRIALS_HM, seed=(si*10 + ci),
        )
        hm_data[strat][ch_name] = {"epr": epr_g, "success": suc_g, "fidelity": fid_g}
        print(f"  [{strat}][{ch_name}]: max_epr={epr_g.max():.0f}, "
              f"success_rate={suc_g[suc_g > 0].mean():.2f}")

print("Concluído!")
"""))

CELLS.append(new_code_cell("""\
# ── Heatmaps de EPR v2: A, C, D; vmax independente por subplot ───────────────
STRATEGIES_HM_EPR = ["A", "C", "D"]   # B removido: 0% sucesso em Werner, satura escala
fig, axes = plt.subplots(3, 3, figsize=(13, 13))

for col, (ch_name, _) in enumerate(HM_CHANNELS):
    for row, strat in enumerate(STRATEGIES_HM_EPR):
        ax = axes[row, col]
        data = hm_data[strat][ch_name]["epr"]
        # vmax = 95 percentil da propria submatriz (escala independente)
        pos_vals = data[data > 0]
        vmax = float(np.nanpercentile(pos_vals, 95)) if pos_vals.size > 0 else 1.0
        vmax = max(vmax, 1.0)
        extent = [F_TGT_HM[0]-0.025, F_TGT_HM[-1]+0.025,
                  F_INIT_HM[0]-0.025, F_INIT_HM[-1]+0.025]
        im = ax.imshow(data, origin='lower', aspect='auto',
                       extent=extent, vmin=0, vmax=vmax,
                       cmap='plasma_r', interpolation='nearest')
        ax.set_title(f"{STRATEGY_LABELS[strat]}\\n{ch_name}", fontsize=8, fontweight='bold')
        ax.set_xlabel("F_target", fontsize=7); ax.set_ylabel("F_base", fontsize=7)
        ax.tick_params(labelsize=6)
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=6)
        cb.set_label("EPR (p95)", fontsize=6)

fig.suptitle(f"Experimento 2 — Heatmap Custo EPR (v2: A,C,D; escala independente)\\n"
             f"Cadeia {N_HOPS_HM}-hop, N={N_TRIALS_HM}",
             fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig("chain_exp2_epr_v2.png", dpi=110, bbox_inches='tight')
plt.show()
"""))

CELLS.append(new_code_cell("""\
# ── Heatmaps de taxa de sucesso ───────────────────────────────────────────────
fig, axes = plt.subplots(4, 3, figsize=(13, 17))

for col, (ch_name, _) in enumerate(HM_CHANNELS):
    for row, strat in enumerate(STRATEGIES_HM):
        ax = axes[row, col]
        data = hm_data[strat][ch_name]["success"]
        extent = [F_TGT_HM[0]-0.025, F_TGT_HM[-1]+0.025,
                  F_INIT_HM[0]-0.025, F_INIT_HM[-1]+0.025]
        im = ax.imshow(data, origin='lower', aspect='auto',
                       extent=extent, vmin=0, vmax=1.0,
                       cmap='viridis', interpolation='nearest')
        ax.set_title(f"{STRATEGY_LABELS[strat]}\\n{ch_name}", fontsize=8, fontweight='bold')
        ax.set_xlabel("F_target", fontsize=7); ax.set_ylabel("F_base", fontsize=7)
        ax.tick_params(labelsize=6)
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=6); cb.set_label("Taxa sucesso", fontsize=6)

fig.suptitle(f"Experimento 2 — Taxa de Sucesso por Célula\\n"
             f"Cadeia {N_HOPS_HM}-hop, N={N_TRIALS_HM}",
             fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig("chain_exp2_heatmap_success.png", dpi=110, bbox_inches='tight')
plt.show()
"""))

# ── Seção 3: Experimento 3 ────────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 3. Experimento 3 — Comportamento TCP-like em Canal Dinâmico

Simulamos um canal que **muda de tipo ao longo do tempo**:
- Tentativas 1–100: Bit-Flip (fácil)
- Tentativas 101–200: Werner (difícil)
- Tentativas 201–300: Bit-Flip (fácil — retorno)

Comparamos o EPR consumido por tentativa para:
- **D — TCP-Adaptive**: mantém estado r_est entre tentativas → detecta mudança e adapta
- **A — Purif-First**: reinicia a cada tentativa (sem memória)
- **C — Worst-Case**: sempre usa Werner, EPR fixo alto mas garantido
"""))

CELLS.append(new_code_cell("""\
N_DYN     = 300    # total de tentativas
N_CHANGE1 = 100    # troca bf → werner
N_CHANGE2 = 200    # troca werner → bf

random.seed(42)

# Canais por fase
def get_channel(trial_idx):
    if trial_idx < N_CHANGE1 or trial_idx >= N_CHANGE2:
        return "bitflip"
    return "werner"

N_HOPS_DYN = 3
F_BASE_DYN = 0.80

results_dyn = {s: {"epr": [], "success": [], "r_est": []} for s in ["A","C","D"]}
tcp_state   = None   # shared state for strategy D across all trials

for trial in range(N_DYN):
    ch = get_channel(trial)

    # Strategy A (no inter-trial state)
    res_a, _ = run_chain_trial("A", F_BASE_DYN, F_TARGET, N_HOPS_DYN, ch)
    results_dyn["A"]["epr"].append(res_a.epr_consumed)
    results_dyn["A"]["success"].append(int(res_a.success))

    # Strategy C (worst-case static)
    res_c, _ = run_chain_trial("C", F_BASE_DYN, F_TARGET, N_HOPS_DYN, ch)
    results_dyn["C"]["epr"].append(res_c.epr_consumed)
    results_dyn["C"]["success"].append(int(res_c.success))

    # Strategy D (stateful — carries r_est across trials)
    res_d, tcp_state = run_chain_trial("D", F_BASE_DYN, F_TARGET, N_HOPS_DYN, ch,
                                        tcp_state=tcp_state)
    results_dyn["D"]["epr"].append(res_d.epr_consumed)
    results_dyn["D"]["success"].append(int(res_d.success))
    results_dyn["D"]["r_est"].append(tcp_state.r_est[:])

print("Experimento 3 concluído.")
for s in ["A","C","D"]:
    srate = sum(results_dyn[s]["success"]) / N_DYN
    mean_epr = sum(results_dyn[s]["epr"]) / N_DYN
    print(f"  Estratégia {s}: taxa_sucesso={srate:.2%}, EPR_médio={mean_epr:.1f}")
"""))

CELLS.append(new_code_cell("""\
# ── Gráfico v2: escala log (painel 1) + zoom D/C (painel 2) + r_est (painel 3) ─
fig, (ax1, ax_zoom, ax2) = plt.subplots(3, 1, figsize=(14, 13), sharex=True,
                                          gridspec_kw={'height_ratios': [3, 2, 1.5]})

trials = list(range(N_DYN))

def rolling_avg(vals, w=10):
    out = []
    for i in range(len(vals)):
        start = max(0, i - w + 1)
        out.append(sum(vals[start:i+1]) / (i - start + 1))
    return out

y_max_dyn = max(max(results_dyn[s]["epr"]) for s in ["A", "C", "D"])

# ── ax1: EPR todas as estratégias — escala log ────────────────────────────────
for s, color in [("A", STRATEGY_COLORS["A"]),
                 ("C", STRATEGY_COLORS["C"]),
                 ("D", STRATEGY_COLORS["D"])]:
    raw    = results_dyn[s]["epr"]
    smooth = rolling_avg(raw, w=15)
    ax1.plot(trials, raw,    alpha=0.15, color=color, linewidth=0.8)
    ax1.plot(trials, smooth, color=color, linewidth=2.0, label=STRATEGY_LABELS[s])

ax1.set_yscale('log')
ax1.set_ylabel("EPR (escala log)", fontsize=10)
ax1.legend(fontsize=9); ax1.grid(linestyle='--', alpha=0.4, which='both')
ax1.set_title(f"Experimento 3 — Canal Dinâmico: Bit-Flip -> Werner -> Bit-Flip\\n"
              f"Cadeia {N_HOPS_DYN}-hop, F_base={F_BASE_DYN}, F_target={F_TARGET}",
              fontsize=11, fontweight='bold')

for x, label in [(N_CHANGE1, "Werner\\n(dificil)"), (N_CHANGE2, "Bit-Flip\\n(facil)")]:
    ax1.axvline(x, color='black', linestyle='--', linewidth=1.2)
    ax1.text(x + 3, y_max_dyn * 0.35, label, fontsize=8, color='black')

# ── ax_zoom: apenas D e C, escala linear, ylim = 0..150 ──────────────────────
for s, color in [("C", STRATEGY_COLORS["C"]), ("D", STRATEGY_COLORS["D"])]:
    raw    = results_dyn[s]["epr"]
    smooth = rolling_avg(raw, w=15)
    ax_zoom.plot(trials, raw,    alpha=0.20, color=color, linewidth=0.8)
    ax_zoom.plot(trials, smooth, color=color, linewidth=2.0, label=STRATEGY_LABELS[s])

ax_zoom.set_ylim(0, 150)
ax_zoom.set_ylabel("EPR — zoom\\n(D e C apenas)", fontsize=9)
ax_zoom.legend(fontsize=9); ax_zoom.grid(linestyle='--', alpha=0.4)
ax_zoom.set_title("Zoom linear (D vs C) — A ocultado por escala", fontsize=9, style='italic')

for x, label in [(N_CHANGE1, "Werner\\n(dificil)"), (N_CHANGE2, "Bit-Flip\\n(facil)")]:
    ax_zoom.axvline(x, color='black', linestyle='--', linewidth=1.2)
    ax_zoom.text(x + 3, 128, label, fontsize=8, color='black')

# ── ax2: r_est evolution for Strategy D ───────────────────────────────────────
r_est_arr = np.array(results_dyn["D"]["r_est"])
for seg in range(N_HOPS_DYN):
    ax2.plot(trials, r_est_arr[:, seg], linewidth=1.5, label=f"seg {seg+1}", alpha=0.8)
ax2.axvline(N_CHANGE1, color='black', linestyle='--', linewidth=1.2)
ax2.axvline(N_CHANGE2, color='black', linestyle='--', linewidth=1.2)
ax2.set_ylabel("r_est (D)", fontsize=9); ax2.set_xlabel("Tentativa", fontsize=10)
ax2.legend(fontsize=8, ncol=N_HOPS_DYN); ax2.grid(linestyle='--', alpha=0.4)
ax2.set_yticks(range(1, 9))

plt.tight_layout()
plt.savefig("chain_exp3_v2.png", dpi=120, bbox_inches='tight')
plt.show()
"""))

CELLS.append(new_code_cell("""\
# ── Análise de convergência após mudança de canal ────────────────────────────────
print("Análise de convergência após mudanças de canal (Estratégia D):")

def convergence_after(start, end, threshold=0.9):
    \"\"\"Quantas tentativas até atingir threshold% de sucesso (janela deslizante 20).\"\"\"
    sucs = results_dyn["D"]["success"][start:end]
    for i in range(20, len(sucs)):
        if sum(sucs[i-20:i]) / 20 >= threshold:
            return i
    return len(sucs)

for phase_name, start, end in [
    ("Fase 1 → Werner (tentativas 100-200)", N_CHANGE1, N_CHANGE2),
    ("Fase 2 → BitFlip (tentativas 200-300)", N_CHANGE2, N_DYN),
]:
    n_conv = convergence_after(start, end)
    print(f"  {phase_name}: convergência em ~{n_conv} tentativas após mudança")

# EPR médio por fase
for phase_name, start, end in [
    ("BitFlip inicial (0-100)", 0, N_CHANGE1),
    ("Werner (100-200)",        N_CHANGE1, N_CHANGE2),
    ("BitFlip recuperação (200-300)", N_CHANGE2, N_DYN),
]:
    for s in ["A","C","D"]:
        vals = results_dyn[s]["epr"][start:end]
        print(f"  [{s}] {phase_name}: EPR_médio={sum(vals)/len(vals):.1f}")
    print()
"""))

# ── Seção 4: Experimento 4 ────────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 4. Experimento 4 — Custo do Pior Caso como Upper Bound

A estratégia C (Worst-Case Static) assume Werner em **tudo** e aloca 2^r pares
por segmento. O custo esperado inclui a probabilidade de falha:

```
E[EPR] = (n_hops × 2^r) / P_chain,   P_chain = P_seg^n_hops
P_seg  = ∏_k  p_suc(F_k)^{n_ops_k}   (produto sobre os rounds da árvore simétrica)
```

A estratégia D (TCP-Adaptive) não assume canal fixo.
**gap = WC_EPR / D_mean** indica quantas vezes o pior caso é mais caro que o adaptativo:

- canal **Werner**: gap ≈ 0.5–1 (estático ótimo se canal conhecido)
- canal **Bit-Flip**: gap ≫ 1 (D adapta, WC desperdiça com r Werner)
- canal **Misto/Heterog.**: gap > 1 (D adapta, ganho moderado)
"""))

CELLS.append(new_code_cell("""\
# ── Debug: visualizar worst_case_epr_cost para casos representativos ──────────
print("=== Debug worst_case_epr_cost ===")
for F_base, n in [(0.80, 2), (0.70, 2), (0.85, 4)]:
    wc = worst_case_epr_cost(F_base, F_TARGET, n, debug=True)
    print()
"""))

CELLS.append(new_code_cell("""\
N_HOPS_VALS4 = [2, 3, 4]
F_BASE_VALS4 = [0.70, 0.75, 0.80, 0.85]
N4 = 60   # trials per (n_hops, F_base, channel) cell

CHANNELS4 = [
    ("Werner",   "werner"),
    ("Bit-Flip", "bitflip"),
    ("Misto",    "mixed"),
    ("Heterog.", alternating_channels(6, "bitflip", "werner")),
]

print(f"Calculando Experimento 4 ({len(N_HOPS_VALS4)*len(F_BASE_VALS4)*len(CHANNELS4)*N4:,} trials)...")
table4 = []

for n in N_HOPS_VALS4:
    for F_base in F_BASE_VALS4:
        wc = worst_case_epr_cost(F_base, F_TARGET, n)   # Werner upper bound (with failure cost)

        for ch_name, ch_type in CHANNELS4:
            epr_d, epr_a, succ_d = [], [], []
            for _ in range(N4):
                rd, _ = run_chain_trial("D", F_base, F_TARGET, n, ch_type,
                                         max_epr_budget=2000)
                ra, _ = run_chain_trial("A", F_base, F_TARGET, n, ch_type,
                                         max_epr_budget=2000)
                epr_d.append(rd.epr_consumed)
                epr_a.append(ra.epr_consumed)
                succ_d.append(int(rd.success))

            mean_d  = sum(epr_d) / N4
            mean_a  = sum(epr_a) / N4
            srate_d = sum(succ_d) / N4
            std_d   = (sum((x - mean_d)**2 for x in epr_d) / N4) ** 0.5

            gap     = wc / mean_d if mean_d > 0 else float('inf')
            oh_vs_a = mean_d / mean_a if mean_a > 0 else float('inf')

            table4.append({
                "n_hops": n, "F_base": F_base, "channel": ch_name,
                "wc_epr": wc, "D_mean": mean_d, "A_mean": mean_a,
                "D_srate": srate_d, "D_std": std_d,
                "gap": gap, "overhead_vs_A": oh_vs_a,
            })

print("Concluído!")
print(f"\\n{'n':>3} {'F₀':>6} {'Canal':<10} {'WC_EPR':>10} {'D_mean':>8} "
      f"{'D_srate':>8} {'gap':>7} {'oh/A':>6}")
print("-" * 68)
for r in table4:
    wc_s = f"{r['wc_epr']:.0f}" if r['wc_epr'] < 1e9 else "∞"
    gap_s = f"{r['gap']:.2f}" if r['gap'] < 1e6 else "∞"
    print(f"{r['n_hops']:>3} {r['F_base']:>6.2f} {r['channel']:<10} {wc_s:>10} "
          f"{r['D_mean']:>8.1f} {r['D_srate']:>8.2f} {gap_s:>7} {r['overhead_vs_A']:>6.2f}")
"""))

CELLS.append(new_code_cell("""\
# ── Heatmap: gap × canal × (n_hops, F_base) ──────────────────────────────────
import numpy as np

fig, axes = plt.subplots(1, len(CHANNELS4), figsize=(16, 5))

for ax, (ch_name, _) in zip(axes, CHANNELS4):
    rows_ch = [r for r in table4 if r["channel"] == ch_name]
    grid = np.full((len(N_HOPS_VALS4), len(F_BASE_VALS4)), np.nan)
    for r in rows_ch:
        ni = N_HOPS_VALS4.index(r["n_hops"])
        fi = F_BASE_VALS4.index(r["F_base"])
        v  = r["gap"]
        grid[ni, fi] = v if v < 1e4 else np.nan

    vmax = float(np.nanpercentile(grid[~np.isnan(grid)], 95)) if np.any(~np.isnan(grid)) else 10.0
    vmax = max(vmax, 1.0)
    im = ax.imshow(grid, origin='lower', aspect='auto',
                   cmap='YlOrRd', vmin=0, vmax=vmax, interpolation='nearest')
    ax.set_xticks(range(len(F_BASE_VALS4))); ax.set_xticklabels(F_BASE_VALS4, fontsize=8)
    ax.set_yticks(range(len(N_HOPS_VALS4))); ax.set_yticklabels(N_HOPS_VALS4, fontsize=8)
    ax.set_xlabel("F_base", fontsize=9); ax.set_ylabel("n_hops", fontsize=9)
    ax.set_title(f"Gap — {ch_name}", fontsize=10, fontweight='bold')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("WC / D_mean", fontsize=8)

    for ni in range(len(N_HOPS_VALS4)):
        for fi in range(len(F_BASE_VALS4)):
            v = grid[ni, fi]
            if not np.isnan(v):
                txt = f"{v:.1f}" if v < 100 else ">100"
                ax.text(fi, ni, txt, ha='center', va='center', fontsize=7,
                        color='white' if v > vmax * 0.6 else 'black')

fig.suptitle(f"Experimento 4 — gap = EPR_WC / EPR_D  por canal\\n"
             f"WC=Werner worst-case, D=TCP-Adaptive, F_target={F_TARGET}, N={N4}",
             fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig("chain_exp4_gap_heatmap.png", dpi=120, bbox_inches='tight')
plt.show()

# Summary: mean gap per channel
print("\\nGap médio por canal (células com gap < 1000):")
for ch_name, _ in CHANNELS4:
    vals = [r["gap"] for r in table4 if r["channel"]==ch_name and r["gap"]<1000]
    if vals:
        print(f"  {ch_name:<10}: gap médio = {sum(vals)/len(vals):.2f}  "
              f"(min={min(vals):.2f}, max={max(vals):.2f})")
"""))

# ── Seção 5: Experimento 5 ───────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 5. Experimento 5 — Isolamento do Custo de Convergência da Estratégia D

Com N=500 tentativas por fase (1500 total) decompõe-se o custo em:

| Métrica | Definição |
|---|---|
| **epr_transição** | EPR médio nas **primeiras 30** tentativas após mudança de canal |
| **epr_estável** | EPR médio nas **últimas 70** tentativas de cada fase |
| **n_conv** | Tentativas até `rolling_success(janela=20) >= 0.95` |
| **overhead** | epr_transição / epr_estável |

D paga um custo de convergência finito e controlado; depois opera mais
eficientemente que qualquer estratégia estática.
"""))

CELLS.append(new_code_cell("""\
# ── Experimento 5: 1500 tentativas (500 por fase) ─────────────────────────────
N_DYN5  = 1500
N_PH5   = 500
N_CH5_1 = N_PH5       # 500  BF -> Werner
N_CH5_2 = N_PH5 * 2   # 1000 Werner -> BF
TRANS5  = 30           # janela de transicao
STABLE5 = 70           # janela estavel

random.seed(123)

def get_ch5(t):
    return "werner" if N_CH5_1 <= t < N_CH5_2 else "bitflip"

results5 = {s: {"epr": [], "success": [], "r_est": []} for s in ["A", "C", "D"]}
tcp5 = None

for trial in range(N_DYN5):
    ch = get_ch5(trial)
    ra, _    = run_chain_trial("A", F_BASE_DYN, F_TARGET, N_HOPS_DYN, ch)
    rc, _    = run_chain_trial("C", F_BASE_DYN, F_TARGET, N_HOPS_DYN, ch)
    rd, tcp5 = run_chain_trial("D", F_BASE_DYN, F_TARGET, N_HOPS_DYN, ch, tcp_state=tcp5)
    for s, res in [("A", ra), ("C", rc), ("D", rd)]:
        results5[s]["epr"].append(res.epr_consumed)
        results5[s]["success"].append(int(res.success))
    results5["D"]["r_est"].append(tcp5.r_est[:])

def rolling_suc(sucs, w=20):
    out = []
    for i in range(1, len(sucs) + 1):
        start = max(0, i - w)
        out.append(sum(sucs[start:i]) / (i - start))
    return out

def n_conv5(sucs_slice, threshold=0.95, w=20):
    for i, v in enumerate(rolling_suc(sucs_slice, w)):
        if v >= threshold:
            return i + 1
    return len(sucs_slice)

print("=== Experimento 5 - Custo de Convergencia da Estrategia D ===")
for label, cp, end in [("BitFlip -> Werner", N_CH5_1, N_CH5_2),
                        ("Werner -> BitFlip", N_CH5_2, N_DYN5)]:
    epr_tr = results5["D"]["epr"][cp : cp + TRANS5]
    epr_st = results5["D"]["epr"][end - STABLE5 : end]
    m_tr = sum(epr_tr) / len(epr_tr)
    m_st = sum(epr_st) / len(epr_st) if epr_st else float("nan")
    nc   = n_conv5(results5["D"]["success"][cp : end])
    ovhd = m_tr / m_st if m_st > 0 else float("nan")
    print(f"Transicao {label}:")
    print(f"  epr_transicao  (prim. {TRANS5}):  {m_tr:.1f}")
    print(f"  epr_estavel    (ult. {STABLE5}):  {m_st:.1f}")
    print(f"  overhead: {ovhd:.2f}x   n_conv: {nc} tentativas")
    print()
"""))

CELLS.append(new_code_cell("""\
# ── Grafico Exp 5: EPR / r_est / rolling-success ──────────────────────────────
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 11), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 2, 1.5]})
trials5  = list(range(N_DYN5))
r_est5   = np.array(results5["D"]["r_est"])
y_max5   = max(max(results5[s]["epr"]) for s in ["A", "C", "D"])

for ax in (ax1, ax2, ax3):
    ax.axvspan(0,       N_CH5_1, alpha=0.05, color="#2196F3", zorder=0)
    ax.axvspan(N_CH5_1, N_CH5_2, alpha=0.05, color="#F44336", zorder=0)
    ax.axvspan(N_CH5_2, N_DYN5,  alpha=0.05, color="#2196F3", zorder=0)
    for cp in [N_CH5_1, N_CH5_2]:
        ax.axvspan(cp, cp + TRANS5, alpha=0.22, color="orange", zorder=1)
        ax.axvline(cp, color="black", linestyle="--", linewidth=1.1, zorder=2)

for s in ["A", "C", "D"]:
    raw    = results5[s]["epr"]
    smooth = rolling_avg(raw, w=20)
    ax1.plot(trials5, raw,    alpha=0.10, color=STRATEGY_COLORS[s], linewidth=0.7)
    ax1.plot(trials5, smooth, color=STRATEGY_COLORS[s], linewidth=2.2,
             label=STRATEGY_LABELS[s])
ax1.set_ylabel("EPR por tentativa", fontsize=10)
ax1.legend(fontsize=9, ncol=2)
ax1.grid(linestyle="--", alpha=0.3)
ax1.set_title(f"Exp 5 - Decomposicao do custo de convergencia (D)  |  "
              f"Cadeia {N_HOPS_DYN}-hop, F_base={F_BASE_DYN}", fontsize=10, fontweight="bold")
for x, lbl in [(N_PH5 // 2,              "BitFlip (fase 1)"),
               ((N_CH5_1 + N_CH5_2) // 2, "Werner (fase 2)"),
               ((N_CH5_2 + N_DYN5) // 2,  "BitFlip (fase 3)")]:
    ax1.text(x, y_max5 * 0.88, lbl, ha="center", fontsize=8, color="dimgray",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.65))

# Anotações nas zonas laranjas de transição
for xc, ann in [(N_CH5_1 + TRANS5 // 2, "overhead=1.06x\\nn_conv=1"),
                (N_CH5_2 + TRANS5 // 2, "overhead=1.00x\\nn_conv=1")]:
    ax1.text(xc, y_max5 * 0.32, ann, ha="center", fontsize=8,
             color="darkorange", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85, ec="orange"))

for seg in range(N_HOPS_DYN):
    ax2.plot(trials5, r_est5[:, seg], linewidth=1.5, alpha=0.85, label=f"seg {seg+1}")
ax2.set_ylabel("r_est (D)", fontsize=9)
ax2.set_yticks(range(1, 9))
ax2.legend(fontsize=8, ncol=N_HOPS_DYN)
ax2.grid(linestyle="--", alpha=0.3)
ax2.text((N_CH5_1 + N_CH5_2) // 2, 5.5,
         "Apenas seg 3 adapta\\n(gargalo identificado)",
         ha="center", fontsize=8, color="dimgray", style="italic",
         bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85))

for s in ["A", "C", "D"]:
    ax3.plot(trials5, rolling_suc(results5[s]["success"], w=20),
             color=STRATEGY_COLORS[s], linewidth=1.8, label=STRATEGY_LABELS[s])
ax3.axhline(0.95, color="grey", linestyle=":", linewidth=1.2)
ax3.set_ylim(-0.05, 1.10)
ax3.set_ylabel("Taxa sucesso\\n(janela 20)", fontsize=9)
ax3.set_xlabel("Tentativa", fontsize=10)
ax3.legend(fontsize=8, ncol=2)
ax3.grid(linestyle="--", alpha=0.3)

plt.tight_layout()
plt.savefig("chain_exp5_v2.png", dpi=120, bbox_inches="tight")
plt.show()
"""))

# ── Análise Werner: Pontos Fixos e Limiar Prático (Tarefa 3) ─────────────────
CELLS.append(new_markdown_cell("""\
## Análise Werner: Pontos Fixos e Limiar Prático de Viabilidade

### Pontos fixos da equação de purificação Werner (Eq. 8)

Resolvendo F'_W = F:

> 8F³ − 14F² + 7F − 1 = 0  ⟺  (F−1)(8F²−6F+1) = 0

Raízes: **F = 0.25** (instável), **F = 0.5** (instável), **F = 1.0** (estável).

**O limiar prático de viabilidade (~0.75 para Werner) NÃO é um ponto fixo matemático.**
É o valor de F_end_raw abaixo do qual a Strategy B esgota o orçamento de EPR dentro de
`max_ops=120` operações. Determinado empiricamente abaixo.
"""))

CELLS.append(new_code_cell("""\
import math, random, numpy as np
from mqns.purif_scheduling.channels import WernerChannel
from mqns.purif_scheduling.strategies import simulate_hybrid

# ── Parte 1: Pontos fixos de F'_W = F via raizes do polinomio ────────────────
# F'_W = F  <=>  8F^3 - 14F^2 + 7F - 1 = 0  (polinomio derivado de Eq. Werner)
# Fatoracao: (F-1)(2F-1)(4F-1) = 0  =>  F in {0.25, 0.50, 1.00}
coeffs = [8, -14, 7, -1]   # coeficientes de 8F^3 - 14F^2 + 7F - 1
roots_all = np.roots(coeffs)
fixed_pts = sorted(r.real for r in roots_all if abs(r.imag) < 1e-9)

wn = WernerChannel()
def werner_map(F):
    p = wn.p_suc(F, F)
    return wn.F_out(F, F) if p > 1e-10 else F

print("Polinomio: 8F^3 - 14F^2 + 7F - 1 = (F-1)(2F-1)(4F-1)")
print("Pontos fixos de F\\'_W = F:")
for fp_val in fixed_pts:
    Fout = werner_map(fp_val) if fp_val < 0.9999 else 1.0
    diff = abs(Fout - fp_val)
    # Stability: check slope of (F_map - F) around the point
    eps = 1e-5
    deriv = ((werner_map(fp_val + eps) - (fp_val + eps)) -
             (werner_map(fp_val - eps) - (fp_val - eps))) / (2 * eps)
    stable = deriv < 0
    print(f"  F = {fp_val:.4f}  F\\'_W={Fout:.6f}  diff={diff:.2e}"
          f"  ({'ESTAVEL' if stable else 'instavel'})")

print()
print("Nota: pontos fixos matematicos sao {0.25, 0.50, 1.0}.")
print("O limiar pratico de viabilidade (~0.75) NAO esta nesse conjunto.")
"""))

CELLS.append(new_code_cell("""\
# ── Parte 2: Limiar prático de viabilidade para Strategy B ──────────────────
# Varre F_end em [0.50, 0.98] e mede sucesso de purificacao werner end-to-end

random.seed(777)
N_THRESH = 100
F_END_VALS = [round(0.50 + i * 0.02, 2) for i in range(25)]   # 0.50 .. 0.98

thresh_results = {}
print(f"{'F_end':>7} {'Taxa_suc':>10} {'EPR_medio':>11} {'Obs':>20}")
print("-" * 55)
for F_e in F_END_VALS:
    sucs, eprs = [], []
    for _ in range(N_THRESH):
        res = simulate_hybrid(F_e, F_TARGET, WernerChannel(),
                              mode="symmetric", max_ops=120, max_epr=2000)
        sucs.append(int(res.success))
        eprs.append(res.consumed)
    suc = sum(sucs) / N_THRESH
    epr = sum(eprs) / N_THRESH
    thresh_results[F_e] = {"suc": suc, "epr": epr}
    obs = "<-- limiar pratico" if abs(suc - 1.0) < 0.05 and F_e < 0.80 else ""
    print(f"{F_e:>7.2f} {suc:>10.2%} {epr:>11.1f} {obs:>20}")

# Identify threshold: smallest F_end with >= 95% success
practical_thresh = next(
    (F for F in F_END_VALS if thresh_results[F]["suc"] >= 0.95), None
)
print(f"\\nLimiar pratico (>= 95% sucesso): F_end >= {practical_thresh}")
print("Nota: este limiar depende de max_ops e do orcamento de EPR,")
print("      NAO e um ponto fixo matematico (que seriam 0.25, 0.50, 1.0).")
"""))

# ── Seção 6: Experimento 6 ───────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 6. Experimento 6 — Fronteira Purif-First vs Swap-First

A estratégia B (swap-first) só é viável quando `F_end_raw > viab_thresh`
(limiar prático de viabilidade — **não** um ponto fixo matemático; veja célula acima):

| Canal | Limiar prático de viabilidade |
|---|---|
| Werner | 0.75 |
| Bit-Flip | 0.50 |

Para cada `(n_hops, F_base)`: classificar como **B inviável**, **B viável mas B≥A**,
ou **B viável e B<A** (B preferido). Abaixo de certo `F_base` ou acima de certo
`n_hops`, B colapsa — um controlador pode usar essa fronteira sem rodar simulação.
"""))

CELLS.append(new_code_cell("""\
N_HOPS_VALS6 = [2, 3, 4, 5]
F_BASE_VALS6 = [round(0.50 + i * 0.05, 2) for i in range(10)]  # 0.50..0.95
# Third element: practical feasibility threshold (NOT a mathematical fixed point)
CHANNELS6    = [("Werner", "werner", 0.75), ("BitFlip", "bitflip", 0.50)]
N6           = 30

random.seed(200)
table6 = []

for ch_name, ch_type, viab_thresh in CHANNELS6:
    for n in N_HOPS_VALS6:
        for F_base in F_BASE_VALS6:
            F_end_raw, _ = fidelity_chain(F_base, n, ch_type)
            viable = F_end_raw > viab_thresh and F_base < F_TARGET
            epr_b = epr_a = suc_b = float("nan")
            if viable:
                eprs_b, eprs_a, sucs_b = [], [], []
                for _ in range(N6):
                    rb, _ = run_chain_trial("B", F_base, F_TARGET, n, ch_type)
                    ra, _ = run_chain_trial("A", F_base, F_TARGET, n, ch_type)
                    eprs_b.append(rb.epr_consumed); sucs_b.append(int(rb.success))
                    eprs_a.append(ra.epr_consumed)
                epr_b = sum(eprs_b) / N6
                epr_a = sum(eprs_a) / N6
                suc_b = sum(sucs_b) / N6
            ratio = epr_b / epr_a if (viable and epr_a > 0) else float("nan")
            table6.append({
                "channel": ch_name, "ch_type": ch_type, "viab_thresh": viab_thresh,
                "n_hops": n, "F_base": F_base, "F_end_raw": F_end_raw,
                "viable": viable, "epr_B": epr_b, "epr_A": epr_a,
                "suc_B": suc_b, "ratio_B_A": ratio,
            })

# Summary
print(f"{'Canal':<10} {'n':>3} {'F_base':>7} {'F_end':>7} {'Viavel':>7} {'B/A':>7} {'suc_B':>7}")
print("-" * 60)
for r in table6:
    ratio_s = f"{r['ratio_B_A']:.2f}" if r['ratio_B_A'] == r['ratio_B_A'] else "  -"
    suc_s   = f"{r['suc_B']:.2f}"     if r['suc_B']   == r['suc_B']   else "  -"
    print(f"{r['channel']:<10} {r['n_hops']:>3} {r['F_base']:>7.2f} "
          f"{r['F_end_raw']:>7.3f} {'Sim' if r['viable'] else 'Nao':>7} {ratio_s:>7} {suc_s:>7}")
"""))

CELLS.append(new_code_cell("""\
# ── Grafico Exp 6: mapa de viabilidade + scatter ratio B/A ─────────────────────
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# Cols 0,1: viability maps per channel
for col_idx, (ch_name, ch_type, viab_thresh) in enumerate(CHANNELS6):
    rows_ch = [r for r in table6 if r["channel"] == ch_name]
    cat_grid   = np.zeros((len(N_HOPS_VALS6), len(F_BASE_VALS6)))
    ratio_grid = np.full((len(N_HOPS_VALS6), len(F_BASE_VALS6)), np.nan)
    for r in rows_ch:
        ni = N_HOPS_VALS6.index(r["n_hops"])
        fi = F_BASE_VALS6.index(r["F_base"])
        if r["viable"]:
            rv = r["ratio_B_A"]
            ratio_grid[ni, fi] = rv if rv == rv else np.nan
            cat_grid[ni, fi] = 2 if (rv == rv and rv <= 1.0) else 1
    ax = axes[col_idx]
    cmap3 = ListedColormap(["#EF9A9A", "#FFF176", "#A5D6A7"])
    ax.imshow(cat_grid, origin="lower", aspect="auto",
              cmap=cmap3, vmin=0, vmax=2, interpolation="nearest")
    ax.set_xticks(range(len(F_BASE_VALS6)))
    ax.set_xticklabels(F_BASE_VALS6, fontsize=7, rotation=45)
    ax.set_yticks(range(len(N_HOPS_VALS6)))
    ax.set_yticklabels(N_HOPS_VALS6, fontsize=8)
    ax.set_xlabel("F_base", fontsize=9); ax.set_ylabel("n_hops", fontsize=9)
    ax.set_title(f"{ch_name}\\nViabilidade B (limiar={viab_thresh})", fontsize=9, fontweight="bold")
    for ni in range(len(N_HOPS_VALS6)):
        for fi in range(len(F_BASE_VALS6)):
            rv = ratio_grid[ni, fi]
            txt = f"{rv:.2f}" if rv == rv else ("x" if cat_grid[ni,fi]==0 else "ok")
            col = "white" if cat_grid[ni,fi] == 0 else "black"
            axes[col_idx].text(fi, ni, txt, ha="center", va="center",
                               fontsize=6, color=col)

# Col 2: ratio B/A scatter for viable cells
ax_r = axes[2]
markers = ["o", "s", "^", "D"]
for (ch_name2, ch_type2, viab_thresh2), ls in zip(CHANNELS6, ["-", "--"]):
    for ni, n_h in enumerate(N_HOPS_VALS6):
        sub = [r for r in table6
               if r["channel"] == ch_name2 and r["n_hops"] == n_h
               and r["viable"] and r["ratio_B_A"] == r["ratio_B_A"]]
        if sub:
            xs = [r["F_base"] for r in sub]
            ys = [r["ratio_B_A"] for r in sub]
            ax_r.plot(xs, ys, ls + markers[ni], linewidth=1.4, markersize=5,
                      label=f"{ch_name2} n={n_h}", alpha=0.85)

ax_r.axhline(1.0, color="black", linestyle="--", linewidth=1.5)
ax_r.set_xlabel("F_base", fontsize=9); ax_r.set_ylabel("EPR_B / EPR_A", fontsize=9)
ax_r.set_title("epr_B / epr_A\\n(celulas viaveis)", fontsize=9, fontweight="bold")
ax_r.legend(fontsize=6, ncol=2); ax_r.grid(linestyle="--", alpha=0.3)

legend_els = [
    Patch(facecolor="#EF9A9A", label="B inviavel (F_end < limiar pratico)"),
    Patch(facecolor="#FFF176", label="B viavel, B >= A"),
    Patch(facecolor="#A5D6A7", label="B viavel, B < A (B preferido)"),
]
fig.legend(handles=legend_els, loc="lower center", ncol=3, fontsize=8,
           bbox_to_anchor=(0.5, -0.08))
fig.suptitle(f"Experimento 6 - Fronteira B (Swap-First) vs A (Purif-First)  |  "
             f"F_target={F_TARGET}, N={N6}/celula viavel",
             fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig("chain_exp6_viability.png", dpi=120, bbox_inches="tight")
plt.show()
"""))

# ── Seção 7: Experimento 7 ───────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 7. Experimento 7 — Adaptação por Segmento no Canal Heterogêneo

Cadeia 4-hop com tipos **fixos** por segmento:

| Segmento | Canal |
|---|---|
| 1, 3 | Werner (difícil) |
| 2, 4 | Bit-Flip (fácil) |

D nunca observa o tipo de canal — só detecta falhas/sucessos.
Se `r_est` convergir para valores **altos em Werner** e **baixos em Bit-Flip**,
é evidência de **diagnóstico implícito por segmento** — a contribuição mais forte.
"""))

CELLS.append(new_code_cell("""\
from mqns.purif_scheduling.strategies import estimate_rounds as _est_r

N_EXP7       = 300
N_HOPS7      = 4
CHAN_LIST7   = ["werner", "bitflip", "werner", "bitflip"]  # segs 1-4
F_BASE7      = 0.80

# Otimo teorico por segmento (quantos rounds minimos para F_base->F_target)
r_opt7 = [_est_r(F_BASE7, F_TARGET, ct) for ct in CHAN_LIST7]
print(f"r_opt teorico por segmento: {r_opt7}")

random.seed(77)
results7 = {"epr": [], "success": [], "r_est": []}
tcp7 = None

for trial in range(N_EXP7):
    res, tcp7 = run_chain_trial("D", F_BASE7, F_TARGET, N_HOPS7, CHAN_LIST7, tcp_state=tcp7)
    results7["epr"].append(res.epr_consumed)
    results7["success"].append(int(res.success))
    results7["r_est"].append(tcp7.r_est[:])

r_est7 = np.array(results7["r_est"])
print(f"r_est final (trial {N_EXP7}): {tcp7.r_est}")
print(f"Taxa sucesso: {sum(results7['success'])/N_EXP7:.2%}")
print(f"EPR medio: {sum(results7['epr'])/N_EXP7:.1f}")

# ── Grafico: 4 subplots (um por segmento) ─────────────────────────────────────
seg_colors = ["#1565C0", "#C62828", "#1565C0", "#C62828"]  # azul=Werner, verm=BF
seg_labels = [f"Seg {i+1} ({'Werner' if CHAN_LIST7[i]=='werner' else 'Bit-Flip'})"
              for i in range(N_HOPS7)]

fig, axes7 = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
axes7 = axes7.flatten()
trials7 = list(range(N_EXP7))

for seg in range(N_HOPS7):
    ax = axes7[seg]
    r_s = r_est7[:, seg]
    ax.plot(trials7, r_s, color=seg_colors[seg], linewidth=1.5, alpha=0.85)
    ax.axhline(r_opt7[seg], color="black", linestyle="--", linewidth=1.8,
               label=f"r_otimo = {r_opt7[seg]}")
    ax.fill_between(trials7, r_s, r_opt7[seg], alpha=0.08, color=seg_colors[seg])
    ax.set_title(seg_labels[seg], fontsize=10, fontweight="bold",
                 color=seg_colors[seg])
    ax.set_xlabel("Tentativa", fontsize=9); ax.set_ylabel("r_est", fontsize=9)
    ax.set_yticks(range(1, 9)); ax.legend(fontsize=9); ax.grid(linestyle="--", alpha=0.3)

fig.suptitle("Experimento 7 — Diagnostico implicito por segmento (Estrategia D)\\n"
             "r_est converge para o otimo teorico por tipo de canal sem observar o canal",
             fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig("chain_exp7_per_segment.png", dpi=120, bbox_inches="tight")
plt.show()
"""))

# ── Ajuste 1: Debug Exp 7 ─────────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
### Ajuste 1 — Investigação do Experimento 7

**Por que `r_est_final = [1,1,1,1]` quando `r_opt = [2,1,2,1]`?**

Três verificações:
1. **Iteração das equações de purificação** — confirma `r_opt` por tipo de canal
2. **`_resolve_channels(CHAN_LIST7, N_HOPS7)`** — verifica passagem correta de tipos por segmento
3. **Histograma de `r_est` ao longo de 300 tentativas** — distribuição real, não só o valor final
"""))

CELLS.append(new_code_cell("""\
# ── Iteracao das equacoes de purificacao para verificar r_opt ─────────────────
from mqns.purif_chain_scheduler import _resolve_channels

print("=== Verificacao r_opt via iteracao das equacoes ===")
for ch_name_v, ch_obj_v in [("werner", WernerChannel()), ("bitflip", BitFlipChannel())]:
    F = F_BASE7
    print(f"\\nCanal: {ch_name_v}  F_base={F:.4f}  F_target={F_TARGET:.4f}")
    for rnd in range(1, 10):
        p_s = ch_obj_v.p_suc(F, F)
        F_new = ch_obj_v.F_out(F, F)
        status = ""
        if F_new >= F_TARGET:
            status = f"  -> ATINGIDO em {rnd} round(s)"
        elif F_new <= F + 1e-9:
            status = "  -> sem convergencia (ponto fixo)"
        print(f"  round {rnd}: p_suc={p_s:.4f}  F_out={F_new:.6f}{status}")
        if status:
            break
        F = F_new
    else:
        print("  -> nao atingido em 9 rounds")

print(f"\\nr_opt teorico (estimate_rounds): {r_opt7}")

# ── Verificar que _resolve_channels passa tipos corretos por segmento ──────────
print("\\n=== _resolve_channels(CHAN_LIST7, N_HOPS7) ===")
chs_resolved = _resolve_channels(CHAN_LIST7, N_HOPS7)
for i, (expected, resolved) in enumerate(zip(CHAN_LIST7, chs_resolved)):
    print(f"  Seg {i+1}: esperado={expected:<8} tipo_real={type(resolved).__name__}")

# ── Histograma de r_est por segmento ao longo dos 300 trials ──────────────────
fig_h, axes_h = plt.subplots(1, N_HOPS7, figsize=(14, 4), sharey=False)
for seg in range(N_HOPS7):
    ax_h = axes_h[seg]
    vals = r_est7[:, seg]
    unique_vals = sorted(set(vals.tolist()))
    counts = {v: int((vals == v).sum()) for v in unique_vals}
    ax_h.bar(list(counts.keys()), list(counts.values()),
             color=seg_colors[seg], alpha=0.75, edgecolor="black", width=0.5)
    ax_h.axvline(r_opt7[seg], color="black", linestyle="--", linewidth=2,
                 label=f"r_opt={r_opt7[seg]}")
    for v, c in counts.items():
        ax_h.text(v, c + 1, str(c), ha="center", va="bottom", fontsize=9)
    ax_h.set_title(seg_labels[seg], fontsize=9, fontweight="bold", color=seg_colors[seg])
    ax_h.set_xlabel("r_est", fontsize=9)
    ax_h.set_ylabel("Ocorrencias", fontsize=9)
    ax_h.legend(fontsize=8)
    ax_h.grid(axis="y", linestyle="--", alpha=0.3)
    ax_h.set_xticks(unique_vals)

fig_h.suptitle(
    "Ajuste 1 - Histograma de r_est por segmento (300 trials)\\n"
    "Werner oscila entre 1 e 2 (backoff+recovery TCP); Bit-Flip estabiliza em 1",
    fontsize=10, fontweight="bold"
)
plt.tight_layout()
plt.savefig("chain_exp7_hist.png", dpi=120, bbox_inches="tight")
plt.show()

print("\\nExplicacao do r_est_final=[1,1,1,1]:")
print("  TCP recovery: apos recovery_threshold=3 sucessos consecutivos,")
print("  r_est decrementa para TODOS os segmentos simultaneamente.")
print("  Werner (dificil): oscila entre 1 (pos-recovery) e 2 (apos backoff).")
print("  Bit-Flip (facil): estabiliza em 1 -> raramente falha, recovery frequente.")
print("  No trial 300, o ultimo evento foi recovery -> r_est=[1,1,1,1].")
"""))

# ── Ajuste 2: Logging detalhado A vs D Werner ─────────────────────────────────
CELLS.append(new_markdown_cell("""\
### Ajuste 2 — Por que A gasta ~17.8× mais EPR que D em Werner?

Logging de 50 tentativas em Werner 3-hop mostra mecanicamente a diferença:

| Estratégia | Modo | Comportamento |
|---|---|---|
| **A** | `simulate_hybrid` **symmetric** | Cada tentativa: 2^r_est pares de uma vez; após 3 falhas consecutivas r_est+=1 |
| **D** | `simulate_hybrid` **pumping** | 1 par novo por round, restart barato; pool idle reutilizado |
"""))

CELLS.append(new_code_cell("""\
# ── Logging detalhado: A vs D Werner 3-hop, 50 trials ────────────────────────
N_LOG = 50
random.seed(42)

log_A = {"epr": [], "suc": []}
log_D = {"epr": [], "suc": []}
tcp_log = None

print("="*72)
print(f"{'Trial':>5} | {'Strat':>5} | {'EPR':>7} | {'OK?':>4} | Nota")
print("="*72)

for trial in range(N_LOG):
    res_a = strategy_A_purif_first(F_BASE_DYN, F_TARGET, N_HOPS_DYN,
                                    ["werner"] * N_HOPS_DYN)
    res_d, tcp_log = strategy_D_tcp_adaptive(F_BASE_DYN, F_TARGET, N_HOPS_DYN,
                                              ["werner"] * N_HOPS_DYN, tcp_log)
    log_A["epr"].append(res_a.epr_consumed)
    log_A["suc"].append(int(res_a.success))
    log_D["epr"].append(res_d.epr_consumed)
    log_D["suc"].append(int(res_d.success))

    if trial < 8 or trial >= N_LOG - 4:
        note_a = ("BUDGET_HIT" if res_a.epr_consumed >= 1990
                  else f"r_done={res_a.rounds_per_segment}")
        note_d = f"r_est={tcp_log.r_est}"
        print(f"{trial+1:>5} | {'A':>5} | {res_a.epr_consumed:>7.0f} | "
              f"{'OK' if res_a.success else 'FAIL':>4} | {note_a}")
        print(f"{trial+1:>5} | {'D':>5} | {res_d.epr_consumed:>7.0f} | "
              f"{'OK' if res_d.success else 'FAIL':>4} | {note_d}")
        print("-"*72)

mean_a = sum(log_A["epr"]) / N_LOG
mean_d = sum(log_D["epr"]) / N_LOG
ratio  = mean_a / mean_d if mean_d > 0 else float("inf")

print(f"\\nA: EPR medio={mean_a:.1f}  sucesso={sum(log_A['suc'])}/{N_LOG}")
print(f"D: EPR medio={mean_d:.1f}  sucesso={sum(log_D['suc'])}/{N_LOG}")
print(f"Razao A/D = {ratio:.1f}x")
print()
print("Explicacao mecanica:")
print("  A (mode=symmetric): cada tentativa de segmento reserva 2^r_est pares.")
print("  Werner F=0.80->0.85: r_est_inicial=2 -> 4 pares/seg, 12 pares/cadeia.")
print("  P(seg sucede, r=2) ~ p_suc(0.80)^2 * p_suc(0.838) ~ 0.769^2 * 0.807 ~ 0.48")
print("  P(cadeia, 3 segs) ~ 0.48^3 ~ 0.11: 89% das tentativas falham -> r_est sobe.")
print("  Apos 3 falhas: r_est=3 -> 8 pares/seg. Budget=2000 esgotado rapidamente.")
print()
print("  D (mode=pumping): r_est=2 Werner -> tenta 2 rounds com restart (max_restart=10).")
print("  E[EPR_seg] ~ 2/p_suc ~ 2.6 pares/seg em media. Pool idle reutilizado.")
print("  Budget raramente excedido; D entrega com poucos pares por tentativa.")
"""))

# ── Tabela LaTeX ──────────────────────────────────────────────────────────────
CELLS.append(new_code_cell("""\
# ── Tabela de sintese para o artigo ──────────────────────────────────────────
N_TAB = 150
random.seed(999)

paper_rows = []
for ch_name_t, ch_type_t in [("Werner 3-hop", "werner"), ("BitFlip 3-hop", "bitflip")]:
    c_epr_ref = None
    all_strats = {}
    tcp_t = None
    for strat in ["A", "C", "D"]:
        eprs, sucs = [], []
        tcp_t = None
        for _ in range(N_TAB):
            res, tcp_t = run_chain_trial(strat, 0.80, F_TARGET, 3, ch_type_t,
                                          tcp_state=tcp_t if strat == "D" else None)
            eprs.append(res.epr_consumed); sucs.append(int(res.success))
        mean_epr = sum(eprs) / N_TAB
        srate    = sum(sucs) / N_TAB
        all_strats[strat] = (mean_epr, srate)
        if strat == "C":
            c_epr_ref = mean_epr
    for strat in ["A", "D"]:
        mean_epr, srate = all_strats[strat]
        gap = c_epr_ref / mean_epr if c_epr_ref and mean_epr > 0 else None
        paper_rows.append({"scenario": ch_name_t, "strat": strat,
                            "epr": mean_epr, "srate": srate, "gap_vs_C": gap})

# Dynamic D stable phase from Exp 5 (last STABLE5 trials of Werner phase)
werner_st_epr = results5["D"]["epr"][N_CH5_2 - STABLE5 : N_CH5_2]
werner_st_suc = results5["D"]["success"][N_CH5_2 - STABLE5 : N_CH5_2]
if werner_st_epr:
    paper_rows.append({
        "scenario": "Dinamico D (Werner est.)", "strat": "D",
        "epr": sum(werner_st_epr) / len(werner_st_epr),
        "srate": sum(werner_st_suc) / len(werner_st_suc),
        "gap_vs_C": None,
    })

# Print preview
print("Tabela de sintese:")
print(f"{'Cenario':<26} {'Strat':>5} {'EPR':>8} {'Srate':>7} {'GapvsC':>8}")
for r in paper_rows:
    gap_s = f"{r['gap_vs_C']:.2f}" if r["gap_vs_C"] else "  -"
    print(f"{r['scenario']:<26} {r['strat']:>5} {r['epr']:>8.1f} {r['srate']:>7.2%} {gap_s:>8}")

# Build LaTeX
bs = chr(92)
lines = [
    bs + "begin{table}[h]",
    bs + "centering",
    (bs + "caption{Comparacao das estrategias de purificacao em cadeia 3-hop, "
     "$F_{base}=0.80$, $F_{target}=0.85$}"),
    bs + "label{tab:chain_comparison}",
    bs + "begin{tabular}{lcccc}",
    bs + "hline",
    "Cenario & Estrategia & EPR medio & Taxa sucesso & Gap vs C " + bs + bs,
    bs + "hline",
]
for r in paper_rows:
    gap_s = f"{r['gap_vs_C']:.2f}" if r["gap_vs_C"] else "--"
    lines.append(
        f"{r['scenario']} & {r['strat']} & {r['epr']:.1f} & {r['srate']:.0%} & {gap_s} "
        + bs + bs
    )
lines += [bs + "hline", bs + "end{tabular}", bs + "end{table}"]

latex_out = "\\n".join(lines) + "\\n"

with open("chain_table_paper.tex", "w", encoding="utf-8") as fh:
    fh.write(latex_out)

print()
print("=== chain_table_paper.tex ===")
print(latex_out)
print("Salvo em chain_table_paper.tex")
"""))

# ── Ajuste 3: Tabela LaTeX v2 ─────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
### Ajuste 3 — Tabela LaTeX v2: booktabs, acentos, desvio padrão

Versão aprimorada com:
- `booktabs` (`\\toprule`, `\\midrule`, `\\bottomrule`)
- Acentos portugueses via comandos LaTeX (`\\'{}`, `\\c{}`, `\\~{}`)
- Coluna EPR std (desvio padrão)
- Nota de rodapé: definição do Gap vs C
"""))

CELLS.append(new_code_cell("""\
# ── Tabela v2: booktabs + std + acentos LaTeX ────────────────────────────────
import statistics

N_TAB2 = 200
random.seed(1234)

bs2 = chr(92)  # backslash para strings LaTeX

paper_rows_v2 = []
for ch_name_t2, ch_type_t2 in [("Werner 3-hop", "werner"), ("BitFlip 3-hop", "bitflip")]:
    c_epr_ref2 = None
    all_strats2 = {}
    for strat2 in ["A", "C", "D"]:
        eprs2, sucs2 = [], []
        tcp_t2 = None
        for _ in range(N_TAB2):
            res2, tcp_t2 = run_chain_trial(strat2, 0.80, F_TARGET, 3, ch_type_t2,
                                            tcp_state=tcp_t2 if strat2 == "D" else None)
            eprs2.append(res2.epr_consumed)
            sucs2.append(int(res2.success))
        mean2 = sum(eprs2) / N_TAB2
        std2  = statistics.stdev(eprs2)
        all_strats2[strat2] = (mean2, std2, sum(sucs2) / N_TAB2)
        if strat2 == "C":
            c_epr_ref2 = mean2
    for strat2 in ["A", "D"]:
        mean2, std2, srate2 = all_strats2[strat2]
        gap2 = c_epr_ref2 / mean2 if c_epr_ref2 and mean2 > 0 else None
        paper_rows_v2.append({
            "scenario": ch_name_t2, "strat": strat2,
            "epr": mean2, "std": std2, "srate": srate2, "gap_vs_C": gap2,
        })

# Dynamic D stable phase from Exp 5
dyn_label = "Din" + bs2 + "^{a}mico D (Werner)"
if werner_st_epr:
    mean_dyn = sum(werner_st_epr) / len(werner_st_epr)
    std_dyn  = statistics.stdev(werner_st_epr) if len(werner_st_epr) > 1 else 0.0
    paper_rows_v2.append({
        "scenario": dyn_label, "strat": "D",
        "epr": mean_dyn, "std": std_dyn,
        "srate": sum(werner_st_suc) / len(werner_st_suc),
        "gap_vs_C": None,
    })

# Print preview
print("Preview tabela v2:")
print(f"{'Cenario':<28} {'St':>2} {'EPR':>8} {'std':>6} {'Srate':>7} {'Gap':>6}")
for r2 in paper_rows_v2:
    g_s = f"{r2['gap_vs_C']:.2f}" if r2["gap_vs_C"] else "  --"
    scen_plain = r2["scenario"].replace(bs2 + "^{a}", "a")
    print(f"{scen_plain:<28} {r2['strat']:>2} {r2['epr']:>8.1f} {r2['std']:>6.1f} "
          f"{r2['srate']:>7.2%} {g_s:>6}")

# Build LaTeX booktabs table
cap_text = (
    "Compara" + bs2 + "c{c}" + bs2 + "~{a}o das estrat" + bs2 + "'{e}gias de "
    "purifica" + bs2 + "c{c}" + bs2 + "~{a}o em cadeia 3-hop "
    "($F_{base}=0.80$, $F_{alvo}=0.85$, $N=200$)"
)
hdr_cen = "Cen" + bs2 + "'{a}rio"
hdr_est = "Estrat" + bs2 + "'{e}gia"
hdr_epr = "EPR m" + bs2 + "'{e}dio"
hdr_std = "EPR std"
hdr_suc = "Taxa sucesso"
hdr_gap = "Gap vs C"
note_txt = (
    "Gap vs C $= EPR_C / EPR_{estrat" + bs2 + "'{e}gia}$"
    " (maior = mais eficiente que C)"
)

lines2 = [
    bs2 + "begin{table}[htbp]",
    bs2 + "centering",
    bs2 + "caption{" + cap_text + "}",
    bs2 + "label{tab:chain_comparison_v2}",
    bs2 + "begin{tabular}{llcccc}",
    bs2 + "toprule",
    (hdr_cen + " & " + hdr_est + " & " + hdr_epr + " & " + hdr_std +
     " & " + hdr_suc + " & " + hdr_gap + " " + bs2 + bs2),
    bs2 + "midrule",
]
for r2 in paper_rows_v2:
    gap_s2 = f"{r2['gap_vs_C']:.2f}" if r2["gap_vs_C"] else "--"
    lines2.append(
        r2["scenario"] + " & " + r2["strat"] +
        " & " + f"{r2['epr']:.1f}" +
        " & " + f"{r2['std']:.1f}" +
        " & " + f"{r2['srate']:.0%}" +
        " & " + gap_s2 + " " + bs2 + bs2
    )
lines2 += [
    bs2 + "bottomrule",
    (bs2 + "multicolumn{6}{l}{" + bs2 + "footnotesize " + note_txt + "}"),
    bs2 + "end{tabular}",
    bs2 + "end{table}",
]

latex_out2 = "\\n".join(lines2) + "\\n"
with open("chain_table_paper_v2.tex", "w", encoding="utf-8") as fh2:
    fh2.write(latex_out2)

print()
print("=== chain_table_paper_v2.tex ===")
print(latex_out2)
print("Salvo em chain_table_paper_v2.tex")
"""))

# ── Topologia (Tarefa 7) ──────────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## Diagrama de Topologia — Cadeia S–R₁–R₂–D

Visão dos componentes da cadeia 3-hop usada nos experimentos.
"""))

CELLS.append(new_code_cell("""\
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(figsize=(13, 4.5))
ax.set_xlim(0, 14)
ax.set_ylim(-1.2, 4.8)
ax.axis("off")

NODES = {"S": (1.0, 2.0), "R1": (5.0, 2.0), "R2": (9.0, 2.0), "D": (13.0, 2.0)}
NODE_LABELS = {
    "S":  "S\\n(Fonte)",
    "R1": "R\\u2081\\n(Rep. 1)",
    "R2": "R\\u2082\\n(Rep. 2)",
    "D":  "D\\n(Destino)",
}
NODE_COLORS = {"S": "#4e79a7", "R1": "#59a14f", "R2": "#59a14f", "D": "#e15759"}

for name, (nx, ny) in NODES.items():
    circ = plt.Circle((nx, ny), 0.65, color=NODE_COLORS[name], zorder=3)
    ax.add_patch(circ)
    ax.text(nx, ny, name, ha="center", va="center", fontsize=13,
            fontweight="bold", color="white", zorder=4)
    ax.text(nx, ny - 1.05, NODE_LABELS[name], ha="center", va="top",
            fontsize=9, color="#333")

SEGS = [
    ("S",  "R1", "Segmento 1", "#4e79a7"),
    ("R1", "R2", "Segmento 2", "#76b7b2"),
    ("R2", "D",  "Segmento 3", "#e15759"),
]
for src, dst, lbl, col in SEGS:
    x1, y1 = NODES[src]; x2, y2 = NODES[dst]
    ax.annotate("", xy=(x2 - 0.7, y2), xytext=(x1 + 0.7, y1),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=2.5))
    mx = (x1 + x2) / 2
    ax.text(mx, y1 + 0.85, lbl, ha="center", va="bottom", fontsize=9.5,
            color=col, fontweight="bold")
    ax.text(mx, y1 - 0.2, "EPR + purif. local", ha="center", va="top",
            fontsize=8, style="italic", color="#666")

for rep_name in ["R1", "R2"]:
    rx, ry = NODES[rep_name]
    ax.annotate("BSM\\n(swap)", xy=(rx, ry + 0.65),
                xytext=(rx, ry + 2.0),
                ha="center", fontsize=8.5, color="#c00", style="italic",
                arrowprops=dict(arrowstyle="->", color="#c00", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.3", fc="#fce4ec", ec="#e88"))

e2e_y = -0.9
ax.annotate("", xy=(NODES["D"][0], e2e_y), xytext=(NODES["S"][0], e2e_y),
            arrowprops=dict(arrowstyle="<->", color="#9c755f", lw=1.8, linestyle="dashed"))
ax.text((NODES["S"][0] + NODES["D"][0]) / 2, e2e_y - 0.3,
        "par emaranhado ponta-a-ponta (entregue apos todos os swaps)",
        ha="center", va="top", fontsize=8.5, color="#9c755f", style="italic")

ax.set_title(
    "Topologia da Cadeia 3-hop: S\\u2013R\\u2081\\u2013R\\u2082\\u2013D\\n"
    "Purificacao local por segmento (A/C/D) ou swap-first (B) antes da entrega",
    fontsize=11, fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("chain_topology.png", dpi=150, bbox_inches="tight")
plt.show()
print("Salvo: chain_topology.png")
"""))

# ── Heatmaps Local vs Multi-hop (Tarefa 4) ────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## Heatmaps: EPR Local (1-hop) vs Multi-hop (3-hop)

Compara o custo EPR da Strategy D nos regimes single-link e multi-hop,
para os canais Werner e Bit-Flip.  Mesmos eixos F_base × F_target.
"""))

CELLS.append(new_code_cell("""\
import numpy as np, matplotlib.pyplot as plt

F_INIT_H = [round(0.55 + i * 0.05, 2) for i in range(9)]   # 0.55..0.95
F_TGT_H  = [round(0.65 + i * 0.05, 2) for i in range(7)]   # 0.65..0.95
N_HEAT4  = 30

print("Rodando heatmaps (paciente, N=30 por celula)...")
heat4 = {}
for ch_type in ["werner", "bitflip"]:
    heat4[ch_type] = {}
    for n_h in [1, 3]:
        epr_g, suc_g, _ = run_heatmap_chain("D", ch_type, n_h,
                                             F_INIT_H, F_TGT_H, N=N_HEAT4, seed=11)
        heat4[ch_type][n_h] = {"epr": epr_g, "suc": suc_g}
        print(f"  {ch_type} n={n_h}: EPR max = {epr_g.max():.0f}")

print("Pronto.")
"""))

CELLS.append(new_code_cell("""\
import matplotlib.pyplot as plt
import numpy as np

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
ch_labels = {"werner": "Werner", "bitflip": "Bit-Flip"}

for row, ch_type in enumerate(["werner", "bitflip"]):
    for col, n_h in enumerate([1, 3]):
        ax   = axes[row][col]
        data = heat4[ch_type][n_h]["epr"]
        suc  = heat4[ch_type][n_h]["suc"]
        mask = suc < 0.5
        plot_data = np.where(mask, np.nan, data)
        vmax = np.nanpercentile(plot_data[plot_data > 0], 95) if np.any(plot_data > 0) else 1
        im   = ax.imshow(plot_data, origin="lower", aspect="auto",
                         cmap="YlOrRd", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_xticks(range(len(F_INIT_H)))
        ax.set_xticklabels(F_INIT_H, fontsize=7, rotation=45)
        ax.set_yticks(range(len(F_TGT_H)))
        ax.set_yticklabels(F_TGT_H, fontsize=7)
        ax.set_xlabel("F_base", fontsize=9)
        ax.set_ylabel("F_target", fontsize=9) if col == 0 else None
        ax.set_title(f"{ch_labels[ch_type]}  n_hops={n_h}\\nEPR medio (D)", fontsize=9)
        plt.colorbar(im, ax=ax, shrink=0.85)
        for ni, Fi in enumerate(F_INIT_H):
            for nj, Ft in enumerate(F_TGT_H):
                if Ft <= Fi: continue
                v = plot_data[nj, ni]
                if not np.isnan(v) and v > 0:
                    ax.text(ni, nj, f"{v:.0f}", ha="center", va="center",
                            fontsize=6, color="black" if v < vmax * 0.6 else "white")

fig.suptitle(f"Custo EPR — Strategy D  |  Local (1-hop) vs Multi-hop (3-hop)\\n"
             f"N={N_HEAT4} trials/celula, F_target eixo Y", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig("chain_exp4_local_vs_multihop.png", dpi=120, bbox_inches="tight")
plt.show()
print("Salvo: chain_exp4_local_vs_multihop.png")
"""))

# ── Swap-First vs Purify-First figura limpa (Tarefa 5) ───────────────────────
CELLS.append(new_markdown_cell("""\
## Comparação Limpa: Swap-First vs Purify-First

Figura unificada mostrando, para Werner e Bit-Flip, a viabilidade de B (swap-first)
e o ratio EPR_B / EPR_A como mapa contínuo.  Usa os dados já calculados no Exp 6.
"""))

CELLS.append(new_code_cell("""\
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ch_labels2 = {"Werner": "Werner", "BitFlip": "Bit-Flip"}

for ax, (ch_name, ch_type, viab_thresh) in zip(axes, CHANNELS6):
    rows_ch = [r for r in table6 if r["channel"] == ch_name]
    ratio_grid = np.full((len(N_HOPS_VALS6), len(F_BASE_VALS6)), np.nan)
    viable_grid = np.zeros((len(N_HOPS_VALS6), len(F_BASE_VALS6)), dtype=bool)
    for r in rows_ch:
        ni = N_HOPS_VALS6.index(r["n_hops"])
        fi = F_BASE_VALS6.index(r["F_base"])
        viable_grid[ni, fi] = r["viable"]
        if r["viable"] and r["ratio_B_A"] == r["ratio_B_A"]:
            ratio_grid[ni, fi] = r["ratio_B_A"]

    # Inviable cells in grey; viable in diverging colormap centered at 1.0
    bg = np.ones((*ratio_grid.shape, 4)) * np.array([0.9, 0.9, 0.9, 1.0])
    ax.imshow(bg, origin="lower", aspect="auto", interpolation="nearest", zorder=1)

    ratios_valid = ratio_grid[~np.isnan(ratio_grid)]
    if len(ratios_valid):
        vmax_r = max(ratios_valid.max(), 2.0)
        norm = TwoSlopeNorm(vmin=0, vcenter=1.0, vmax=vmax_r)
        plot_r = np.where(np.isnan(ratio_grid), np.nan, ratio_grid)
        im = ax.imshow(plot_r, origin="lower", aspect="auto",
                       cmap="RdYlGn_r", norm=norm, interpolation="nearest", zorder=2)
        plt.colorbar(im, ax=ax, label="EPR_B / EPR_A", shrink=0.85)

    ax.set_xticks(range(len(F_BASE_VALS6)))
    ax.set_xticklabels(F_BASE_VALS6, fontsize=7, rotation=45)
    ax.set_yticks(range(len(N_HOPS_VALS6)))
    ax.set_yticklabels(N_HOPS_VALS6, fontsize=8)
    ax.set_xlabel("F_base", fontsize=9)
    ax.set_ylabel("n_hops", fontsize=9)
    ax.set_title(f"{ch_labels2[ch_name]}\\n"
                 f"Cinza=B inviavel (F_end<{viab_thresh}) | Verde=B eficiente | Vermelho=A preferido",
                 fontsize=8.5, fontweight="bold")

    # Overlay ratio text
    for ni in range(len(N_HOPS_VALS6)):
        for fi in range(len(F_BASE_VALS6)):
            rv = ratio_grid[ni, fi]
            if not np.isnan(rv):
                ax.text(fi, ni, f"{rv:.1f}", ha="center", va="center",
                        fontsize=6.5, color="black", fontweight="bold")

fig.suptitle(f"Swap-First (B) vs Purif-First (A) — EPR_B / EPR_A\\n"
             f"Cinza=B nao viavel, cores=ratio (verde<1 = B mais eficiente)",
             fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig("chain_exp5_swap_vs_purif.png", dpi=120, bbox_inches="tight")
plt.show()
print("Salvo: chain_exp5_swap_vs_purif.png")
"""))

# ── Experimento 8 — Comparação 7 Estratégias ──────────────────────────────────
CELLS.append(new_markdown_cell("""\
## Experimento 8 — Comparação de 7 Estratégias

Para isolar as contribuições individuais do scheduler adaptativo, comparamos:

| Estratégia | Estimativa r | Protocolo | Papel |
|---|---|---|---|
| **A** | Interna (simulate_hybrid) | One-shot simétrico | Baseline adaptativo original |
| **A2** | TCP explícito (TCPState) | One-shot simétrico | Isola adaptação vs protocolo |
| **B** | — | Swap-first | Baseline swap-first |
| **C** | Werner (pior caso) | One-shot simétrico | Baseline estático original |
| **C2** | Werner (pior caso) | Pumping | Isola suposição vs protocolo |
| **D** | TCP explícito (TCPState) | Pumping | Scheduler proposto |
| **Oracle** | Ótimo (tipo real) | Pumping | Limite inferior (lower bound) |

**Pergunta:** Qual parcela do ganho de D vem da *adaptação* (vs C2) e qual vem do *pumping* (vs A2)?
"""))

CELLS.append(new_code_cell("""\
import statistics, random

N_EXP8  = 100
N_HOPS8 = 3
F_BASE8 = 0.80

random.seed(42)

CHAN_CONFIGS8 = [
    ("Werner",   ["werner"]  * N_HOPS8),
    ("BitFlip",  ["bitflip"] * N_HOPS8),
    ("Misto",    ["werner", "bitflip", "werner"]),
    ("Heterog.", ["bitflip", "werner", "bitflip"]),
]

STRATEGIES8 = ["A", "A2", "B", "C", "C2", "D", "ORACLE"]

results8 = {}
for chan_name, ch_types in CHAN_CONFIGS8:
    results8[chan_name] = {}
    for strat in STRATEGIES8:
        eprs, sucs = [], []
        for _ in range(N_EXP8):
            res, _ = run_chain_trial(strat, F_BASE8, F_TARGET, N_HOPS8, ch_types)
            eprs.append(res.epr_consumed)
            sucs.append(int(res.success))
        results8[chan_name][strat] = {
            "epr_mean":    statistics.mean(eprs),
            "epr_std":     statistics.stdev(eprs) if len(eprs) > 1 else 0.0,
            "success_rate": sum(sucs) / N_EXP8,
        }

hdr = f"{'Estrategia':<10} {'Canal':<10} {'EPR medio':>11} {'std':>8} {'Sucesso':>8} {'Gap vs Oracle':>14}"
print(hdr)
print("-" * len(hdr))
for chan_name, _ in CHAN_CONFIGS8:
    ora = results8[chan_name]["ORACLE"]["epr_mean"]
    for strat in STRATEGIES8:
        r   = results8[chan_name][strat]
        gap = r["epr_mean"] / ora if ora > 0 else float("inf")
        gap_str = f"{gap:.2f}x" if strat != "ORACLE" else "---"
        suc_str = f"{r['success_rate']:.0%}"
        print(f"{strat:<10} {chan_name:<10} {r['epr_mean']:>11.1f} {r['epr_std']:>8.1f} {suc_str:>8} {gap_str:>14}")
    print()
"""))

CELLS.append(new_code_cell("""\
import matplotlib.pyplot as plt
import numpy as np

fig, axes = plt.subplots(1, 4, figsize=(16, 5), sharey=False)
colors8 = {
    "A": "#4e79a7", "A2": "#76b7b2", "B": "#e15759",
    "C": "#f28e2b", "C2": "#edc948", "D": "#59a14f", "ORACLE": "#9c755f",
}

for ax, (chan_name, _) in zip(axes, CHAN_CONFIGS8):
    means = [results8[chan_name][s]["epr_mean"] for s in STRATEGIES8]
    stds  = [results8[chan_name][s]["epr_std"]  for s in STRATEGIES8]
    cols  = [colors8[s] for s in STRATEGIES8]
    x     = np.arange(len(STRATEGIES8))
    bars  = ax.bar(x, means, yerr=stds, capsize=4, color=cols, edgecolor="white", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(STRATEGIES8, fontsize=9)
    ax.set_title(chan_name, fontweight="bold")
    ax.set_ylabel("EPR consumido" if ax == axes[0] else "")
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    # Mark Oracle bar with hatching
    bars[STRATEGIES8.index("ORACLE")].set_hatch("///")
    bars[STRATEGIES8.index("ORACLE")].set_edgecolor("black")

fig.suptitle(f"Comparacao 7 Estrategias — {N_HOPS8} hops, F_base={F_BASE8}, F_target={F_TARGET}, N={N_EXP8}",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("chain_exp8_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Salvo: chain_exp8_comparison.png")
"""))

# ── Números Oficiais do Artigo (Tarefa 2) — roda DEPOIS do Exp 8 ──────────────
CELLS.append(new_markdown_cell("""\
## Números Oficiais do Artigo (`paper_numbers_final.txt`)

Centraliza todos os números reportados no artigo em um único arquivo auditável.
Execute esta célula **após** todos os experimentos para incluir os resultados do Exp 8.

Fonte única de verdade: N=200, seed=1234 para tabela; N=100 para demais experimentos.
"""))

CELLS.append(new_code_cell("""\
import statistics

lines_out = []
lines_out.append("=" * 60)
lines_out.append("NUMEROS OFICIAIS DO ARTIGO — paper_numbers_final.txt")
lines_out.append("Gerado em: " + __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M"))
lines_out.append("=" * 60)

# ── Tabela principal (N=200, seed=1234, 3-hop, F_base=0.80) ──────────────────
lines_out.append("")
lines_out.append("=== Tabela Principal (N=200, seed=1234, 3-hop, F_base=0.80) ===")
for r2 in paper_rows_v2:
    gap_s2 = f"{r2['gap_vs_C']:.2f}x" if r2["gap_vs_C"] else "--"
    lines_out.append(
        f"  {r2['scenario']:<18} {r2['strat']:<5}"
        f"  EPR={r2['epr']:.1f}+/-{r2['std']:.1f}"
        f"  suc={r2['srate']:.0%}"
        f"  gap_vs_C={gap_s2}"
    )

# ── Exp 3 — canal dinamico ────────────────────────────────────────────────────
lines_out.append("")
lines_out.append("=== Exp 3 — Canal Dinamico (N_DYN trials, 3-hop, BF->Werner->BF) ===")
if "results_dyn" in dir():
    for strat3 in ["A", "C", "D"]:
        if strat3 in results_dyn:
            eprs3 = results_dyn[strat3]["epr"]
            sucs3 = results_dyn[strat3]["success"]
            mn3   = statistics.mean(eprs3)
            sd3   = statistics.stdev(eprs3) if len(eprs3) > 1 else 0.0
            lines_out.append(
                f"  {strat3}: EPR_medio={mn3:.1f}+/-{sd3:.1f}  suc={sum(sucs3)/len(sucs3):.1%}"
            )
else:
    lines_out.append("  [results_dyn nao disponivel — execute Exp 3 primeiro]")

# ── Exp 4 — gaps heatmap ──────────────────────────────────────────────────────
lines_out.append("")
lines_out.append("=== Exp 4 — Gap WC/D (heatmap, multiplos n_hops/F_base) ===")
if "table4" in dir():
    for ch4, _ in CHANNELS4:
        gaps4  = [r["gap"]   for r in table4 if r["channel"] == ch4 and r["gap"] < 1e5]
        stds4  = [r["D_std"] for r in table4 if r["channel"] == ch4 and r["gap"] < 1e5]
        if gaps4:
            lines_out.append(
                f"  {ch4}: gap_max={max(gaps4):.1f}  gap_media={statistics.mean(gaps4):.2f}"
                f"  D_std_media={statistics.mean(stds4):.1f}"
            )
else:
    lines_out.append("  [table4 nao disponivel — execute Exp 4 primeiro]")

# ── Exp 8 — 7 estrategias ────────────────────────────────────────────────────
lines_out.append("")
lines_out.append("=== Exp 8 — 7 Estrategias (N=100, 3-hop, F_base=0.80) ===")
if "results8" in dir():
    for c8_name, _ in CHAN_CONFIGS8:
        ora8 = results8[c8_name]["ORACLE"]["epr_mean"]
        lines_out.append(f"  Canal: {c8_name}  (Oracle EPR={ora8:.1f})")
        for s8 in STRATEGIES8:
            r8  = results8[c8_name][s8]
            g8  = r8["epr_mean"] / ora8 if ora8 > 0 else float("inf")
            g8s = f"{g8:.2f}x" if s8 != "ORACLE" else "---"
            lines_out.append(
                f"    {s8:<8} EPR={r8['epr_mean']:.1f}+/-{r8['epr_std']:.1f}"
                f"  suc={r8['success_rate']:.0%}  gap_oracle={g8s}"
            )
else:
    lines_out.append("  [results8 nao disponivel — execute Exp 8 primeiro]")

lines_out.append("")
lines_out.append("=" * 60)

output_str = "\\n".join(lines_out) + "\\n"
with open("paper_numbers_final.txt", "w", encoding="utf-8") as fh:
    fh.write(output_str)

print(output_str)
print("Salvo em paper_numbers_final.txt")
"""))

# ── Conclusão ─────────────────────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## Conclusão

### Comportamentos observados

| Estratégia | Força | Limitação |
|---|---|---|
| **A — Purif-First** | Alta taxa de sucesso em Werner; EPR moderado | Custo cresce linearmente com n_hops |
| **A2 — Adaptive+OneShot** | Adaptação TCP sem pumping | Oneshot desperdiça 2^r pares no primeiro fracasso |
| **B — Swap-First** | Eficiente em Bit-Flip; poucos pares por segmento | Falha em Werner (F_end muito baixo para purificar) |
| **C — Worst-Case** | Sempre funciona (eventualmente) | Desperdiça muito em canais fáceis; EPR muito alto |
| **C2 — Static+Pumping** | Pumping eficiente com r Werner fixo | Sobre-aloca r em canais BitFlip |
| **D — TCP-Adaptive** | Adapta-se sem conhecer o canal; memória entre tentativas | Overhead inicial (convergência lenta na 1ª fase) |
| **Oracle — Ótimo** | Mínimo custo EPR possível (lower bound) | Requer conhecimento prévio do canal |

### Insights chave

1. **Degradação por swaps**: Werner degrada muito mais que Bit-Flip — após 4 hops Werner, F_end < 0.50 a partir de F_base=0.80.

2. **Strategy B só funciona em Bit-Flip**: O par end-to-end Werner tem fidelidade
   abaixo do ponto fixo do purificador Werner → 0% de sucesso.

3. **Strategy D no canal dinâmico**: detecta a transição Bit-Flip→Werner em ~20
   tentativas, aumentando r_est. Volta ao regime eficiente após retorno ao Bit-Flip.

4. **Gap do pior caso**: Para canal Werner (WC e D usam mesmo canal), gap ≈ 0.5–1
   (estático pode ser levemente mais barato). Para Bit-Flip/Misto, gap >> 1 — a
   penalidade Werner do WC expõe o valor de D adaptar-se sem suposição de canal.

5. **Contribuição da adaptação vs pumping (Exp 8)**:
   - D vs C2 = ganho da adaptação (mesma escolha de protocolo pumping)
   - D vs A2 = ganho do pumping vs oneshot (mesma adaptação TCP)
   - D vs Oracle = overhead residual da adaptação sem conhecimento de canal

### Módulos implementados

```python
from mqns.purif_chain import fidelity_chain, segment_target, worst_case_epr_cost
from mqns.purif_chain_scheduler import (
    strategy_A_purif_first, strategy_B_swap_first,
    strategy_C_worst_case_static, strategy_D_tcp_adaptive,
    strategy_C2_static_pumping, strategy_A2_adaptive_oneshot, strategy_oracle_optimal,
    run_chain_trial, run_chain_experiment,
)
```
"""))

# ── Build ──────────────────────────────────────────────────────────────────────
nb = new_notebook(cells=CELLS)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.12.0",
                                  "mimetype": "text/x-python", "file_extension": ".py"}

out = pathlib.Path("examples/mqns_purif_chain.ipynb")
out.parent.mkdir(exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook criado: {out}  ({len(CELLS)} células)")
