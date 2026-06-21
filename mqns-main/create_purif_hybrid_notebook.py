"""
Gera examples/mqns_purif_hybrid.ipynb reproduzindo as Figuras 4, 5, 6 do artigo:
"Estratégia de Agendamento de Purificação Híbrida..." (Tavares, Abreu et al., UFPA)
"""
import pathlib
import nbformat as nbf
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

CELLS = []

# ── Título ─────────────────────────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""# Estratégia de Agendamento de Purificação Híbrida
### Reprodução das Figuras 4, 5, 6 — Tavares, Abreu et al. (UFPA)

Este notebook implementa e compara as três estratégias de agendamento de purificação do artigo:

| Estratégia | Estimativa de rodadas | Base |
|---|---|---|
| **Simétrica** | Fixa (por tipo de canal assumido) | 2^r pares reservados |
| **Pumping** | Fixa (por tipo de canal assumido) | 1 par novo por rodada |
| **Híbrida** | Dinâmica (sem conhecimento do canal) | Adapta pumping ou simétrica |

**Métricas avaliadas:**
- *Throughput*: pares purificados com sucesso em N tentativas independentes.
- *Desperdício (waste)*: pares EPR reservados mas não utilizados por tentativa.
"""))

# ── Setup ──────────────────────────────────────────────────────────────────────
CELLS.append(new_code_cell("""\
import sys, os
sys.path.insert(0, os.path.abspath(".."))

import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from mqns.purif_scheduling import (
    BitFlipChannel, WernerChannel, MixedChannel, CHANNELS,
    estimate_rounds, simulate_symmetric, simulate_pumping, simulate_hybrid,
    run_heatmap, plot_heatmap,
)

# ── Parâmetros globais ─────────────────────────────────────────────────────────
N_TRIALS  = 500          # tentativas por célula do heatmap
T_MEM     = 80.0         # slots de tempo para decoerência (memória quântica)
OP_TIME   = 1.0          # slots por operação de purificação
CONSEC_TH = 3            # falhas consecutivas antes de incrementar r_est (híbrida)

F_INIT = np.round(np.arange(0.50, 0.96, 0.05), 2)   # Y axis
F_TGT  = np.round(np.arange(0.55, 0.96, 0.05), 2)   # X axis

print(f"Grade: {len(F_INIT)} x {len(F_TGT)} = {len(F_INIT)*len(F_TGT)} células")
print(f"Tentativas por célula: {N_TRIALS}")
print(f"Total de simulações por heatmap: {N_TRIALS * len(F_INIT) * len(F_TGT):,}")
"""))

# ── Seção 1: Modelos de canal ──────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 1. Modelos de Canal e Fórmulas de Purificação

As equações abaixo (do artigo) governam a fidelidade e probabilidade de sucesso por rodada:

**Canal Bit-Flip** (Equações 3–5):
$$p_{\\text{suc}} = F_1 F_2 + (1-F_1)(1-F_2) \\qquad F' = \\frac{F_1 F_2}{p_{\\text{suc}}}$$

**Canal Werner** (Equações 6–8):
$$p_{\\text{suc}} = \\left(F + \\frac{1-F}{3}\\right)^2 + \\left(\\frac{2(1-F)}{3}\\right)^2 \\qquad F' = \\frac{F^2 + \\frac{1}{9}(1-F)^2}{p_{\\text{suc}}}$$

**Canal Misto**: aplica bit-flip ou Werner aleatoriamente (50/50) a cada operação.
"""))

CELLS.append(new_code_cell("""\
# Curvas de fidelidade esperada (trajetórias determinísticas) por tipo de canal
F_vals = np.linspace(0.5, 0.95, 50)
bf = BitFlipChannel()
wn = WernerChannel()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for F0, color in zip([0.60, 0.70, 0.80], ['#e41a1c','#377eb8','#4daf4a']):
    # Simulate 4 rounds (deterministic expected value)
    traj_bf, traj_wn = [F0], [F0]
    for _ in range(4):
        traj_bf.append(bf.F_out(traj_bf[-1], traj_bf[-1]))
        traj_wn.append(wn.F_out(traj_wn[-1], traj_wn[-1]))
    axes[0].plot(range(len(traj_bf)), traj_bf, 'o-', color=color, label=f'F₀={F0}')
    axes[1].plot(range(len(traj_wn)), traj_wn, 'o-', color=color, label=f'F₀={F0}')

for ax, title in [(axes[0], 'Bit-Flip: Fidelidade por rodada'), (axes[1], 'Werner: Fidelidade por rodada')]:
    ax.set_xlabel("Rodada de purificação")
    ax.set_ylabel("Fidelidade esperada")
    ax.set_title(title, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(linestyle='--', alpha=0.5)
    ax.set_ylim(0.5, 1.0)

plt.tight_layout()
plt.savefig("purif_canal_trajetorias.png", dpi=110, bbox_inches='tight')
plt.show()
print("Nota: Werner melhora menos por rodada que Bit-Flip, "
      "exigindo mais rodadas para a mesma fidelidade alvo.")
"""))

# ── Seção 2: Figura 4 — Sobredimensionamento ──────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 2. Cenário de Sobredimensionamento (Figura 4 do artigo)

O agendador **assume canal Werner** para estimar r — o número máximo de rodadas que aloca.
Quando o canal real é **bit-flip** (mais fácil), o agendador sobre-dimensiona:
reserva mais pares EPR do que o necessário, mas o throughput se mantém alto.

> *"O throughput é mantido em níveis elevados, porém [...] existe um desperdício de recursos."* — Seção 5.1
"""))

CELLS.append(new_code_cell("""\
def mk_sym(assumed):
    def fn(F0, Ft, ch):
        r = estimate_rounds(F0, Ft, assumed)
        return simulate_symmetric(F0, Ft, r, ch, T_MEM, OP_TIME)
    return fn

def mk_pump(assumed):
    def fn(F0, Ft, ch):
        r = estimate_rounds(F0, Ft, assumed)
        return simulate_pumping(F0, Ft, r, ch, T_MEM, OP_TIME)
    return fn

print("Calculando Figura 4 — Sobredimensionamento (Werner assumido)...")
configs_fig4 = [
    (mk_pump("werner"), CHANNELS["werner"],  "Pumping — Canal Werner"),
    (mk_sym ("werner"), CHANNELS["werner"],  "Simétrica — Canal Werner"),
    (mk_pump("werner"), CHANNELS["bitflip"], "Pumping — Canal Bitflip"),
    (mk_sym ("werner"), CHANNELS["bitflip"], "Simétrica — Canal Bitflip"),
]

grids_fig4 = []
for i, (fn, ch, label) in enumerate(configs_fig4):
    tp, wa = run_heatmap(fn, ch, F_INIT, F_TGT, N=N_TRIALS, seed=i*7)
    grids_fig4.append((tp, wa, label))
    print(f"  [{i+1}/4] {label}: max throughput = {int(tp.max())}")

print("Concluido!")
"""))

CELLS.append(new_code_cell("""\
vmax4 = max(g[0].max() for g in grids_fig4)
fig, axes = plt.subplots(2, 2, figsize=(11, 9))

for ax, (tp, _, label) in zip(axes.flat, grids_fig4):
    plot_heatmap(ax, tp, F_INIT, F_TGT, label, vmax=vmax4, cmap="viridis")

fig.suptitle("Figura 4 — Sobredimensionamento: canal assumido Werner\\n"
             "Fidelidade Inicial (Eixo Y) · Fidelidade Alvo (Eixo X) · Throughput (cor)",
             fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig("purif_fig4_sobredimensionamento.png", dpi=120, bbox_inches='tight')
plt.show()
"""))

# ── Seção 3: Figura 5 — Subdimensionamento ────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 3. Cenário de Subdimensionamento (Figura 5 do artigo)

O agendador **assume canal Bit-Flip** para estimar r.
Quando o canal real é **Werner** ou **misto** (mais exigente), o número de rodadas
é insuficiente, causando falha frequente e colapso do throughput.

> *"O throughput cai drasticamente quando o número de rodadas é insuficiente."* — Seção 5.2
"""))

CELLS.append(new_code_cell("""\
print("Calculando Figura 5 — Subdimensionamento (Bit-Flip assumido)...")
configs_fig5 = [
    (mk_pump("bitflip"), CHANNELS["werner"], "Pumping — Canal Werner"),
    (mk_sym ("bitflip"), CHANNELS["werner"], "Simétrica — Canal Werner"),
    (mk_pump("bitflip"), CHANNELS["mixed"],  "Pumping — Canal Misto"),
    (mk_sym ("bitflip"), CHANNELS["mixed"],  "Simétrica — Canal Misto"),
]

grids_fig5 = []
for i, (fn, ch, label) in enumerate(configs_fig5):
    tp, wa = run_heatmap(fn, ch, F_INIT, F_TGT, N=N_TRIALS, seed=42 + i*7)
    grids_fig5.append((tp, wa, label))
    print(f"  [{i+1}/4] {label}: max throughput = {int(tp.max())}")

print("Concluido!")
"""))

CELLS.append(new_code_cell("""\
# Use same vmax as Figure 4 for direct visual comparison
fig, axes = plt.subplots(2, 2, figsize=(11, 9))

for ax, (tp, _, label) in zip(axes.flat, grids_fig5):
    plot_heatmap(ax, tp, F_INIT, F_TGT, label, vmax=vmax4, cmap="viridis")

fig.suptitle("Figura 5 — Subdimensionamento: canal assumido Bit-Flip\\n"
             "Fidelidade Inicial (Eixo Y) · Fidelidade Alvo (Eixo X) · Throughput (cor)",
             fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig("purif_fig5_subdimensionamento.png", dpi=120, bbox_inches='tight')
plt.show()
"""))

# ── Seção 4: Figura 6 — Estratégia Híbrida ────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 4. Estratégia Híbrida Proposta (Figura 6 do artigo)

A estratégia híbrida:
1. **Não assume o tipo de canal** — começa com r_est = 1.
2. Detecta falhas consecutivas e **incrementa r_est** progressivamente.
3. **Reutiliza pares EPR ociosos** de tentativas anteriores.
4. Funciona com base de pumping ou simétrica.

> *"A estratégia proposta se destaca pela sua adaptabilidade, ajustando-se dinamicamente às condições dos canais quânticos."* — Seção 5.3
"""))

CELLS.append(new_code_cell("""\
def mk_hybrid(mode):
    def fn(F0, Ft, ch):
        return simulate_hybrid(F0, Ft, ch, mode=mode,
                               T_mem=T_MEM, op_time=OP_TIME,
                               consec_fail_threshold=CONSEC_TH)
    return fn

print("Calculando Figura 6 — Estratégia Híbrida...")
configs_fig6 = [
    (mk_hybrid("pumping"),   CHANNELS["bitflip"], "Proposta+Pumping — Bitflip"),
    (mk_hybrid("symmetric"), CHANNELS["bitflip"], "Proposta+Simétrica — Bitflip"),
    (mk_hybrid("pumping"),   CHANNELS["werner"],  "Proposta+Pumping — Werner"),
    (mk_hybrid("symmetric"), CHANNELS["werner"],  "Proposta+Simétrica — Werner"),
    (mk_hybrid("pumping"),   CHANNELS["mixed"],   "Proposta+Pumping — Misto"),
    (mk_hybrid("symmetric"), CHANNELS["mixed"],   "Proposta+Simétrica — Misto"),
]

grids_fig6 = []
for i, (fn, ch, label) in enumerate(configs_fig6):
    tp, wa = run_heatmap(fn, ch, F_INIT, F_TGT, N=N_TRIALS, seed=100 + i*7)
    grids_fig6.append((tp, wa, label))
    print(f"  [{i+1}/6] {label}: max throughput = {int(tp.max())}")

print("Concluido!")
"""))

CELLS.append(new_code_cell("""\
fig, axes = plt.subplots(3, 2, figsize=(11, 14))

for ax, (tp, _, label) in zip(axes.flat, grids_fig6):
    plot_heatmap(ax, tp, F_INIT, F_TGT, label, vmax=vmax4, cmap="viridis")

fig.suptitle("Figura 6 — Estratégia Híbrida Proposta\\n"
             "Fidelidade Inicial (Eixo Y) · Fidelidade Alvo (Eixo X) · Throughput (cor)",
             fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig("purif_fig6_hibrida.png", dpi=120, bbox_inches='tight')
plt.show()
"""))

# ── Seção 5: Comparação direta ─────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 5. Comparação Direta: Sobredimensionamento × Subdimensionamento × Híbrida

Para um canal Werner (o caso mais desafiador), comparamos as 3 estratégias
lado a lado com a **mesma escala de cor** para evidenciar:
- Sobredimensionamento (Werner assumido, canal Werner): correto → referência
- Subdimensionamento (Bit-Flip assumido, canal Werner): colapso
- Híbrida (sem conhecimento, canal Werner): recuperação
"""))

CELLS.append(new_code_cell("""\
# Extract Werner results from previous grids (each entry = (throughput, waste, label))
tp_over_pump  = grids_fig4[0][0]   # pumping Werner-assumed Werner-channel
tp_under_pump = grids_fig5[0][0]   # pumping BitFlip-assumed Werner-channel
tp_hyb_pump   = grids_fig6[2][0]   # hybrid pumping Werner-channel

tp_over_sym   = grids_fig4[1][0]
tp_under_sym  = grids_fig5[1][0]
tp_hyb_sym    = grids_fig6[3][0]

vmax_cmp = max(tp_over_pump.max(), tp_over_sym.max())

fig, axes = plt.subplots(2, 3, figsize=(14, 9))
combos = [
    (tp_over_pump,  "Pumping\\nSobre-dim. (Werner↔Werner)",  axes[0,0]),
    (tp_under_pump, "Pumping\\nSub-dim. (Bitflip→Werner)",   axes[0,1]),
    (tp_hyb_pump,   "Pumping\\nHíbrida (sem conhecimento)",  axes[0,2]),
    (tp_over_sym,   "Simétrica\\nSobre-dim. (Werner↔Werner)",axes[1,0]),
    (tp_under_sym,  "Simétrica\\nSub-dim. (Bitflip→Werner)", axes[1,1]),
    (tp_hyb_sym,    "Simétrica\\nHíbrida (sem conhecimento)",axes[1,2]),
]
for tp, label, ax in combos:
    plot_heatmap(ax, tp, F_INIT, F_TGT, label, vmax=vmax_cmp, cmap="viridis")

fig.suptitle("Comparação Direta — Canal Werner\\nMesma escala de cor para comparação justa",
             fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig("purif_comparacao_werner.png", dpi=120, bbox_inches='tight')
plt.show()
"""))

# ── Seção 6: Desperdício de EPR ────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## 6. Análise de Desperdício de Pares EPR

A métrica de **desperdício** (waste) — pares EPR reservados mas não utilizados por tentativa —
é um diferencial da estratégia híbrida: ela reaproveitia pares ociosos em vez de descartá-los.
"""))

CELLS.append(new_code_cell("""\
# Waste grids for pumping on Werner channel
_, wa_over,  _ = grids_fig4[0]   # sobre-dim, pumping, Werner
_, wa_under, _ = grids_fig5[0]   # sub-dim, pumping, Werner
_, wa_hyb,   _ = grids_fig6[2]   # hybrid pumping, Werner

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
vmax_w = max(wa_over.max(), wa_under.max(), wa_hyb.max())

for ax, wa, title in [
    (axes[0], wa_over,  "Pumping\\nSobre-dim. (Werner↔Werner)"),
    (axes[1], wa_under, "Pumping\\nSub-dim. (Bitflip→Werner)"),
    (axes[2], wa_hyb,   "Pumping\\nHíbrida"),
]:
    im = ax.imshow(wa, origin='lower', aspect='auto',
                   extent=[F_TGT[0]-0.025, F_TGT[-1]+0.025,
                            F_INIT[0]-0.025, F_INIT[-1]+0.025],
                   vmin=0, vmax=vmax_w, cmap='plasma', interpolation='nearest')
    ax.set_xlabel("Fidelidade Alvo", fontsize=8)
    ax.set_ylabel("Fidelidade Inicial", fontsize=8)
    ax.set_title(title, fontsize=9, fontweight='bold')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Pares idle/tentativa')

fig.suptitle("Desperdício de Pares EPR (Idle) — Canal Werner, Pumping Base",
             fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig("purif_waste_epr.png", dpi=110, bbox_inches='tight')
plt.show()

# Summary statistics
print("Média de pares ociosos por tentativa (Werner channel):")
print(f"  Sobredimensionamento: {wa_over [wa_over  > 0].mean():.2f}")
print(f"  Subdimensionamento:   {wa_under[wa_under > 0].mean():.2f}")
print(f"  Híbrida:              {wa_hyb  [wa_hyb   > 0].mean():.2f}")
"""))

# ── Conclusão ──────────────────────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## Conclusão

### Reprodução das figuras do artigo

| Figura | Cenário | Observação |
|---|---|---|
| **Fig. 4** | Sobredimensionamento (Werner→Werner e Werner→BitFlip) | Throughput alto; desperdício de pares no caso BitFlip |
| **Fig. 5** | Subdimensionamento (BitFlip→Werner e BitFlip→Misto) | Colapso do throughput — rodadas insuficientes |
| **Fig. 6** | Híbrida s/ conhecimento do canal | Recupera throughput em todos os cenários |

### Comportamentos observados

1. **Canal Werner é mais difícil**: precisa de mais rodadas para a mesma melhoria de fidelidade que bit-flip.
2. **Sobredimensionamento** (Werner assumido): alto throughput para qualquer canal real, mas desperdício de pares EPR.
3. **Subdimensionamento** (Bit-Flip assumido): colapso quando o canal é Werner ou misto — a fidelidade alvo não é atingida dentro do número limitado de rodadas.
4. **Estratégia Híbrida**:
   - Começa com r_est = 1 (mínimo overhead).
   - Incrementa r_est após `consec_fail_threshold` falhas consecutivas.
   - Reaproveita pares ociosos, reduzindo desperdício.
   - Recupera throughput comparável ao sobredimensionamento sem assumir o canal.

### Implementação no módulo `mqns.purif_scheduling`

```python
from mqns.purif_scheduling import (
    BitFlipChannel, WernerChannel, MixedChannel,
    estimate_rounds, simulate_symmetric, simulate_pumping, simulate_hybrid,
    run_heatmap, plot_heatmap,
)

# Simétrica com canal Werner assumido
r = estimate_rounds(F_base=0.7, F_target=0.85, channel_name="werner")
res = simulate_symmetric(0.7, 0.85, r, WernerChannel())

# Híbrida sem conhecimento do canal
res = simulate_hybrid(0.7, 0.85, WernerChannel(), mode="pumping")
```
"""))

# ── Build & save ───────────────────────────────────────────────────────────────
nb = new_notebook(cells=CELLS)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.12.0",
                                  "mimetype": "text/x-python", "file_extension": ".py"}

out = pathlib.Path("examples/mqns_purif_hybrid.ipynb")
out.parent.mkdir(exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook criado: {out} ({len(CELLS)} células)")
