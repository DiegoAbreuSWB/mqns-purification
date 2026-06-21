"""
Heatmap evaluation: run N trials for each (F_initial, F_target) cell,
returning throughput (successes) and waste (idle EPRs) grids.
"""
from __future__ import annotations

import random
from typing import Callable

import numpy as np

from .channels import Channel
from .strategies import PurResult


def run_heatmap(
    trial_fn: Callable[[float, float, Channel], PurResult],
    actual_channel: Channel,
    F_init_vals: np.ndarray,
    F_tgt_vals: np.ndarray,
    N: int = 500,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (throughput, waste) 2-D arrays (shape n_init × n_tgt).
    throughput[i,j] = number of successes out of N trials.
    waste[i,j]      = average idle (wasted) EPR pairs per trial.
    Cells where F_tgt <= F_init are set to 0.
    """
    random.seed(seed)
    n_i = len(F_init_vals)
    n_j = len(F_tgt_vals)
    tp = np.zeros((n_i, n_j))
    wa = np.zeros((n_i, n_j))

    for i, Fi in enumerate(F_init_vals):
        for j, Ft in enumerate(F_tgt_vals):
            if Ft <= Fi:
                continue
            ok = 0
            idle_sum = 0
            for _ in range(N):
                res = trial_fn(Fi, Ft, actual_channel)
                if res.success:
                    ok += 1
                idle_sum += res.idle_left
            tp[i, j] = ok
            wa[i, j] = idle_sum / N

    return tp, wa


def plot_heatmap(
    ax,
    data: np.ndarray,
    F_init_vals: np.ndarray,
    F_tgt_vals: np.ndarray,
    title: str,
    vmax: float | None = None,
    cmap: str = "viridis",
    colorbar: bool = True,
) -> None:
    """
    Render a heatmap in the style of Figures 4-6 of the paper.
    Origin='lower' so low F values are at the bottom-left corner.
    """
    import matplotlib.pyplot as plt

    vmax = vmax or (data.max() if data.max() > 0 else 1)

    extent = [
        F_tgt_vals[0]  - 0.025,
        F_tgt_vals[-1] + 0.025,
        F_init_vals[0] - 0.025,
        F_init_vals[-1]+ 0.025,
    ]
    im = ax.imshow(
        data, origin="lower", aspect="auto",
        extent=extent, vmin=0, vmax=vmax,
        cmap=cmap, interpolation="nearest",
    )
    ax.set_xlabel("Fidelidade Alvo", fontsize=8)
    ax.set_ylabel("Fidelidade Inicial", fontsize=8)
    ax.set_title(title, fontsize=8, fontweight="bold")
    ax.tick_params(labelsize=7)
    if colorbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=7)
        cb.set_label("Throughput", fontsize=7)
