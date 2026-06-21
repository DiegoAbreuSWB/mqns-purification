"""
Fidelity propagation model for multi-hop repeater chains.

Provides deterministic (expected-value) fidelity functions for:
  - Entanglement swap between two pairs
  - End-to-end fidelity after n_hops swaps
  - Required per-segment fidelity to achieve a given end-to-end target
  - Worst-case (Werner) EPR cost upper bound

Reference: extends Tavares, Abreu et al. UFPA to multi-hop chains.
"""
from __future__ import annotations

import math
from typing import Sequence


# ── Swap fidelity formulas ────────────────────────────────────────────────────

def fidelity_after_swap(
    F1: float,
    F2: float,
    channel_type_1: str = "werner",
    channel_type_2: str = "werner",
) -> tuple[float, str]:
    """
    Expected fidelity of the virtual pair produced by a BSM (entanglement swap)
    between two pairs with fidelities F1 (channel_type_1) and F2 (channel_type_2).

    For Bell-diagonal states the result follows from the Pauli-error convolution:
      Werner–Werner (or any Werner involved):
        F_out = F1·F2 + (1−F1)(1−F2)/3
      BitFlip–BitFlip:
        F_out = F1·F2 + (1−F1)(1−F2)
      Mixed: weighted average of both formulas.

    Returns (F_out, effective_type).
    """
    t1, t2 = channel_type_1.lower(), channel_type_2.lower()

    if t1 == "bitflip" and t2 == "bitflip":
        F_out = F1 * F2 + (1 - F1) * (1 - F2)
        out_type = "bitflip"
    elif t1 == "mixed" or t2 == "mixed":
        # Mixed: average of Werner and BitFlip formulas (p_bf = 0.5)
        F_wn = F1 * F2 + (1 - F1) * (1 - F2) / 3
        F_bf = F1 * F2 + (1 - F1) * (1 - F2)
        F_out = 0.5 * F_wn + 0.5 * F_bf
        out_type = "mixed"
    else:
        # Werner (or Werner × BitFlip heterogeneous)
        F_out = F1 * F2 + (1 - F1) * (1 - F2) / 3
        out_type = "werner"

    return float(F_out), out_type


# ── Chain fidelity (deterministic expected values) ────────────────────────────

def fidelity_chain_from_segments(
    seg_fidelities: Sequence[float],
    seg_types: Sequence[str],
    swap_order: str = "sequential",
) -> tuple[float, str]:
    """
    End-to-end fidelity given the actual per-segment fidelities and channel types.

    swap_order:
      "sequential" — left-to-right binary chain: (((F1⊗F2)⊗F3)⊗F4)…
      "nested"     — balanced binary tree (minimises worst-case depth)
      "opportunistic" — alias for "nested"
    """
    segs = list(zip(seg_fidelities, seg_types))
    n = len(segs)

    if n == 1:
        return segs[0]

    if swap_order == "sequential":
        F, t = segs[0]
        for F2, t2 in segs[1:]:
            F, t = fidelity_after_swap(F, F2, t, t2)
        return F, t

    # "nested" / "opportunistic" — balanced binary tree
    return _nested_swap(segs)


def _nested_swap(segs: list[tuple[float, str]]) -> tuple[float, str]:
    if len(segs) == 1:
        return segs[0]
    mid = len(segs) // 2
    left  = _nested_swap(segs[:mid])
    right = _nested_swap(segs[mid:])
    return fidelity_after_swap(*left, *right)


def fidelity_chain(
    F_base: float,
    n_hops: int,
    channel_types: Sequence[str] | str,
    swap_order: str = "sequential",
) -> tuple[float, str]:
    """
    Expected end-to-end fidelity when ALL segments start at F_base.

    channel_types can be:
      - a list/sequence of per-segment types (length n_hops)
      - a single string applied to all segments
    """
    if isinstance(channel_types, str):
        types = [channel_types] * n_hops
    else:
        types = list(channel_types)
        # pad with "werner" if shorter than n_hops
        types += ["werner"] * max(0, n_hops - len(types))

    segs = [(F_base, types[i]) for i in range(n_hops)]
    return fidelity_chain_from_segments([F_base] * n_hops, types[:n_hops], swap_order)


# ── Required per-segment fidelity (binary search) ────────────────────────────

def segment_target(
    F_target_end: float,
    n_hops: int,
    channel_types: Sequence[str] | str,
    swap_order: str = "sequential",
) -> float:
    """
    Minimum per-segment fidelity such that fidelity_chain(F_seg, …) ≥ F_target_end.

    Uses binary search (60 iterations → precision ~1e-18).
    Returns 1.0 if the target is unreachable even at F_seg→1.
    """
    if n_hops == 1:
        return F_target_end

    # Quick feasibility check
    F_max, _ = fidelity_chain(1.0 - 1e-9, n_hops, channel_types, swap_order)
    if F_max < F_target_end:
        return 1.0   # unreachable

    lo, hi = F_target_end, 1.0 - 1e-9
    for _ in range(60):
        mid = (lo + hi) / 2
        F_end, _ = fidelity_chain(mid, n_hops, channel_types, swap_order)
        if F_end >= F_target_end:
            hi = mid
        else:
            lo = mid
    return hi


# ── Worst-case EPR cost (analytical upper bound) ──────────────────────────────

def worst_case_epr_cost(
    F_base: float,
    F_target: float,
    n_hops: int,
    swap_order: str = "sequential",
    per_segment: bool = True,
    debug: bool = False,
) -> float:
    """
    Expected EPR cost upper bound using the Werner worst-case model.

    Models Strategy C behaviour: symmetric one-shot per segment, retry the full
    chain on any segment failure.  All segments must succeed in the same chain
    attempt, so:

        P_chain = P_seg ^ n_hops
        E[EPR]  = (n_hops × 2^r) / P_chain

    where P_seg is the probability that ONE symmetric attempt succeeds for a
    single segment, computed from the Werner trajectory:

        P_seg = ∏_{k=0}^{r-1}  p_suc(F_k)^{n_ops_k}
        n_ops_k = 2^(r-1-k)   (ops at round k in the symmetric binary tree)
        F_0 = F_base,  F_{k+1} = Werner.F_out(F_k, F_k)

    Returns float('inf') when the target is unreachable (Werner fixed-point
    ceiling or > 15 rounds needed).

    debug=True prints r, per-level F/n_ops/p_suc, P_seg, and total cost.
    """
    from mqns.purif_scheduling.strategies import estimate_rounds
    from mqns.purif_scheduling.channels import WernerChannel

    if per_segment:
        F_seg = F_target
    else:
        F_seg = segment_target(F_target, n_hops, "werner", swap_order)

    if F_seg >= 1.0 - 1e-6:
        return float("inf")

    r = estimate_rounds(F_base, F_seg, "werner")
    if r >= 15:
        return float("inf")
    if r == 0:
        # Already above target — just the raw pairs for swaps
        return float(n_hops)

    wn = WernerChannel()
    F = F_base
    P_seg = 1.0
    rows: list[tuple] = []
    for k in range(r):
        n_ops_k = 2 ** (r - 1 - k)
        p_k = wn.p_suc(F, F)
        P_seg *= p_k ** n_ops_k
        rows.append((k, F, n_ops_k, p_k))
        F = wn.F_out(F, F)

    if debug:
        print(f"worst_case_epr_cost: F_base={F_base:.3f} -> F_seg={F_seg:.3f}, r={r}")
        for k, Fk, nops, pk in rows:
            print(f"  rnd {k}: F={Fk:.4f}, n_ops={nops}, p_suc={pk:.4f}")
        cost_seg = (2 ** r) / P_seg if P_seg > 1e-300 else float("inf")
        P_chain = P_seg ** n_hops
        total = float(n_hops * (2 ** r)) / P_chain if P_chain > 1e-300 else float("inf")
        print(f"  P_seg={P_seg:.4e}, cost/seg={cost_seg:.1f}")
        print(f"  P_chain={P_chain:.4e}, E[EPR_total]={total:.1f}")

    if P_seg < 1e-300:
        return float("inf")

    P_chain = P_seg ** n_hops
    if P_chain < 1e-300:
        return float("inf")

    return float(n_hops * (2 ** r) / P_chain)


# ── Convenience: heterogeneous channel list helpers ───────────────────────────

def alternating_channels(n_hops: int, type_a: str = "bitflip", type_b: str = "werner") -> list[str]:
    """Returns [type_a, type_b, type_a, type_b, …] for n_hops segments."""
    return [type_a if i % 2 == 0 else type_b for i in range(n_hops)]


def homogeneous_channels(n_hops: int, channel_type: str = "werner") -> list[str]:
    return [channel_type] * n_hops
