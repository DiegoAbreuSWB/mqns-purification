"""
Scheduling strategies for multi-hop purification chains.

Four strategies compete to deliver an end-to-end pair with fidelity ≥ F_target
across n_hops entanglement-swap segments:

  A  Purif-First   — hybrid adaptive per segment (simulate_hybrid), then swap
  B  Swap-First    — swap immediately, then purify end-to-end with hybrid
  C  Worst-Case    — static Werner allocation (simulate_symmetric), then swap
  D  TCP-Adaptive  — TCP slow-start per segment with per-segment r_est tracking

All functions return a ChainResult for ONE delivery attempt.
EPR consumed includes failed sub-attempts (realistic cost).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from mqns.purif_scheduling.channels import (
    BitFlipChannel, WernerChannel, MixedChannel, Channel, CHANNELS,
)
from mqns.purif_scheduling.strategies import (
    estimate_rounds, simulate_symmetric, simulate_pumping, simulate_hybrid,
)
from mqns.purif_chain import (
    fidelity_after_swap, fidelity_chain_from_segments, worst_case_epr_cost,
)


# ── Result type ────────────────────────────────────────────────────────────────

@dataclass
class ChainResult:
    success:             bool
    fidelity:            float    # end-to-end fidelity achieved
    epr_consumed:        int      # total new EPR pairs drawn from source
    epr_wasted:          int      # idle pairs at end (reserved but unused)
    rounds_per_segment:  list[int]
    n_attempts:          int      # chain-level attempts until success (or max)


# ── Internal helpers ───────────────────────────────────────────────────────────

def _resolve_channels(channel_types, n_hops: int) -> list[Channel]:
    """Build list of Channel objects from names or Channel instances."""
    if isinstance(channel_types, str):
        channel_types = [channel_types] * n_hops
    result = []
    for ct in channel_types[:n_hops]:
        if isinstance(ct, Channel):
            result.append(ct)
        else:
            result.append(CHANNELS.get(ct.lower(), WernerChannel()))
    # pad
    while len(result) < n_hops:
        result.append(WernerChannel())
    return result


def _chan_name(ch: Channel) -> str:
    if isinstance(ch, BitFlipChannel): return "bitflip"
    if isinstance(ch, MixedChannel):   return "mixed"
    return "werner"


def _do_swaps(seg_fidelities: list[float], channels: list[Channel]) -> tuple[float, str]:
    types = [_chan_name(c) for c in channels]
    return fidelity_chain_from_segments(seg_fidelities, types, "sequential")


# ── Strategy A — Purif-First (hybrid adaptive per segment) ────────────────────

def strategy_A_purif_first(
    F_base:          float,
    F_target:        float,
    n_hops:          int,
    channel_types,
    T_mem:           float = 80.0,
    op_time:         float = 1.0,
    max_seg_fails:   int   = 5,
    max_epr_budget:  int   = 2000,
) -> ChainResult:
    """
    Purify each segment to F_target using simulate_hybrid (symmetric mode,
    Werner-agnostic), then perform swaps. Repeats per-segment purification
    up to max_seg_fails times if a segment fails.
    Aborts early and returns failure if total EPR exceeds max_epr_budget.
    """
    channels = _resolve_channels(channel_types, n_hops)
    total_consumed = 0
    total_wasted   = 0

    seg_fidelities = []
    rounds_per_seg = []

    for seg, ch in enumerate(channels):
        if total_consumed >= max_epr_budget:
            # Budget exhausted — fill remaining segments with raw F_base
            remaining = n_hops - len(seg_fidelities)
            seg_fidelities.extend([F_base] * remaining)
            rounds_per_seg.extend([0]       * remaining)
            break

        seg_consumed = 0
        seg_success  = False

        for _ in range(max_seg_fails):
            remaining = max_epr_budget - total_consumed - seg_consumed
            if remaining <= 0:
                break
            res = simulate_hybrid(
                F_base, F_target, ch,
                mode="symmetric", T_mem=T_mem, op_time=op_time,
                max_epr=remaining,
            )
            seg_consumed     += res.consumed
            total_wasted     += res.idle_left

            if res.success:
                seg_fidelities.append(res.fidelity)
                rounds_per_seg.append(res.rounds_done)
                seg_success = True
                break

        total_consumed += seg_consumed
        if not seg_success:
            seg_fidelities.append(F_base)
            rounds_per_seg.append(0)

    # All segments attempted — execute swaps regardless (report final quality)
    all_ok = all(f >= F_target for f in seg_fidelities)
    F_end, _ = _do_swaps(seg_fidelities, channels)

    return ChainResult(
        success=all_ok,
        fidelity=F_end,
        epr_consumed=total_consumed,
        epr_wasted=total_wasted,
        rounds_per_segment=rounds_per_seg,
        n_attempts=1,
    )


# ── Strategy B — Swap-First ────────────────────────────────────────────────────

def strategy_B_swap_first(
    F_base:    float,
    F_target:  float,
    n_hops:    int,
    channel_types,
    T_mem:     float = 80.0,
    op_time:   float = 1.0,
    n_epr_raw: int   = 1,       # EPR pairs per segment before swap (raw, no purif)
) -> ChainResult:
    """
    Immediately swap all n_hops raw pairs (no purification) to get the
    end-to-end pair, then purify end-to-end up to F_target with hybrid.

    EPR cost = n_hops (raw pairs for swaps) + pairs consumed by end-to-end purif.
    The end-to-end pair is Werner (worst-case type after accumulated noise).
    """
    channels  = _resolve_channels(channel_types, n_hops)
    seg_types = [_chan_name(c) for c in channels]

    # Raw swap: start from F_base on each segment
    F_end, eff_type = fidelity_chain_from_segments(
        [F_base] * n_hops, seg_types, "sequential"
    )

    epr_raw = n_hops * n_epr_raw   # one EPR pair per segment needed for swaps

    # End-to-end purification
    # Use Werner channel (conservative) for the accumulated pair
    purif_ch = WernerChannel() if eff_type in ("werner", "mixed") else BitFlipChannel()

    res = simulate_hybrid(
        F_end, F_target, purif_ch,
        mode="symmetric", T_mem=T_mem, op_time=op_time,
    )

    return ChainResult(
        success=res.success,
        fidelity=res.fidelity if res.success else F_end,
        epr_consumed=epr_raw + res.consumed,
        epr_wasted=res.idle_left,
        rounds_per_segment=[res.rounds_done] + [0] * (n_hops - 1),
        n_attempts=1,
    )


# ── Strategy C — Worst-Case Static (Werner allocation) ────────────────────────

def strategy_C_worst_case_static(
    F_base:        float,
    F_target:      float,
    n_hops:        int,
    channel_types,
    T_mem:         float = 80.0,
    op_time:       float = 1.0,
    max_chain_tries: int = 30,
) -> ChainResult:
    """
    Worst-case static allocation: per segment, allocate 2^r_werner pairs
    (r_werner = Werner estimate for F_base→F_target), run simulate_symmetric
    (one-shot). Retry the CHAIN if any segment fails.

    This is the "never fails eventually but may waste" approach — uses Werner
    rounds even on BitFlip channels, leading to over-allocation there.
    """
    channels    = _resolve_channels(channel_types, n_hops)
    r_per_seg   = [estimate_rounds(F_base, F_target, "werner")] * n_hops
    total_cons  = 0
    total_waste = 0

    for attempt in range(max_chain_tries):
        seg_fidelities = []
        attempt_cons   = 0
        success_all    = True

        for seg, ch in enumerate(channels):
            r = r_per_seg[seg]
            res = simulate_symmetric(F_base, F_target, r, ch, T_mem, op_time)
            attempt_cons   += res.consumed
            total_waste    += res.idle_left

            if res.success:
                seg_fidelities.append(res.fidelity)
            else:
                seg_fidelities.append(F_base)
                success_all = False

        total_cons += attempt_cons

        if success_all:
            F_end, _ = _do_swaps(seg_fidelities, channels)
            return ChainResult(
                success=True,
                fidelity=F_end,
                epr_consumed=total_cons,
                epr_wasted=total_waste,
                rounds_per_segment=r_per_seg[:],
                n_attempts=attempt + 1,
            )

    # Last attempt result
    F_end, _ = _do_swaps(seg_fidelities, channels)
    return ChainResult(
        success=False,
        fidelity=F_end,
        epr_consumed=total_cons,
        epr_wasted=total_waste,
        rounds_per_segment=r_per_seg[:],
        n_attempts=max_chain_tries,
    )


# ── Strategy D — TCP-like Adaptive ────────────────────────────────────────────

@dataclass
class TCPState:
    """Per-segment TCP state, preserved across chain attempts."""
    r_est:               list[int]
    consec_success:      int             = 0
    consec_fail:         list[int]       = field(default_factory=list)
    total_successes:     int             = 0
    total_attempts:      int             = 0
    history:             list[int]       = field(default_factory=list)

    @classmethod
    def initial(cls, n_hops: int, initial_rounds: int = 1) -> "TCPState":
        return cls(
            r_est          = [initial_rounds] * n_hops,
            consec_fail    = [0] * n_hops,
            history        = [],
        )


def strategy_D_tcp_adaptive(
    F_base:               float,
    F_target:             float,
    n_hops:               int,
    channel_types,
    state:                TCPState | None = None,
    T_mem:                float           = 80.0,
    op_time:              float           = 1.0,
    initial_rounds:       int             = 1,
    max_rounds:           int             = 8,
    backoff_factor:       int             = 2,
    recovery_threshold:   int             = 3,
    max_chain_attempts:   int             = 40,
    max_epr_budget:       int             = 2000,
) -> tuple[ChainResult, TCPState]:
    """
    TCP slow-start inspired adaptive strategy.

    - Starts with r_est=initial_rounds per segment (optimistic / "slow start").
    - On failure of segment i: r_est[i] *= backoff_factor (up to max_rounds).
    - On consecutive failures across ALL segments: backoff all (TCP timeout).
    - After `recovery_threshold` consecutive successes: r_est[i] = max(1, r_est[i]−1).
    - Maintains state across calls (stateful version for Experiment 3).

    Returns (ChainResult, updated_state).
    """
    channels = _resolve_channels(channel_types, n_hops)

    if state is None:
        state = TCPState.initial(n_hops, initial_rounds)

    total_consumed = 0
    total_wasted   = 0
    last_seg_fidelities = [F_base] * n_hops

    for attempt in range(max_chain_attempts):
        if total_consumed >= max_epr_budget:
            F_end, _ = _do_swaps(last_seg_fidelities, channels)
            return ChainResult(
                success=False,
                fidelity=F_end,
                epr_consumed=total_consumed,
                epr_wasted=total_wasted,
                rounds_per_segment=state.r_est[:],
                n_attempts=attempt,
            ), state

        seg_fidelities = []
        attempt_cons   = 0
        failed_segs    = []

        for seg, ch in enumerate(channels):
            r = state.r_est[seg]
            # Use pumping (restart allowed, up to r rounds per attempt, max_restart=10)
            res = simulate_pumping(F_base, F_target, r, ch, T_mem, op_time, max_restart=10)
            attempt_cons  += res.consumed
            total_wasted  += res.idle_left

            if res.success:
                seg_fidelities.append(res.fidelity)
                state.consec_fail[seg] = 0
            else:
                seg_fidelities.append(F_base)
                failed_segs.append(seg)
                state.consec_fail[seg] += 1

        total_consumed     += attempt_cons
        last_seg_fidelities = seg_fidelities[:]
        state.total_attempts += 1

        # TCP backoff — per segment
        for seg in failed_segs:
            new_r = min(state.r_est[seg] * backoff_factor, max_rounds)
            state.r_est[seg] = new_r

        # TCP timeout — all segments failing simultaneously → backoff all
        all_failing = len(failed_segs) == n_hops
        if all_failing:
            for seg in range(n_hops):
                state.r_est[seg] = min(state.r_est[seg] * backoff_factor, max_rounds)
            state.consec_success = 0

        if not failed_segs:
            F_end, _ = _do_swaps(seg_fidelities, channels)
            state.consec_success += 1
            state.total_successes += 1
            state.history.append(attempt_cons)

            # TCP recovery — try to reduce r_est after sustained success
            if state.consec_success >= recovery_threshold:
                for seg in range(n_hops):
                    state.r_est[seg] = max(initial_rounds, state.r_est[seg] - 1)
                state.consec_success = 0

            result = ChainResult(
                success=True,
                fidelity=F_end,
                epr_consumed=total_consumed,
                epr_wasted=total_wasted,
                rounds_per_segment=state.r_est[:],
                n_attempts=attempt + 1,
            )
            return result, state

        state.consec_success = 0
        state.history.append(attempt_cons)

    # Exhausted attempts
    F_end, _ = _do_swaps(seg_fidelities, channels)
    result = ChainResult(
        success=False,
        fidelity=F_end,
        epr_consumed=total_consumed,
        epr_wasted=total_wasted,
        rounds_per_segment=state.r_est[:],
        n_attempts=max_chain_attempts,
    )
    return result, state


# ── Strategy C2 — Static-Werner + Pumping ─────────────────────────────────────

def strategy_C2_static_pumping(
    F_base:             float,
    F_target:           float,
    n_hops:             int,
    channel_types,
    T_mem:              float = 80.0,
    op_time:            float = 1.0,
    max_chain_attempts: int   = 40,
    max_epr_budget:     int   = 2000,
) -> ChainResult:
    """
    Static Werner r* + pumping protocol.

    Uses Werner worst-case r* estimate (like C) but executes pumping per segment
    (like D) instead of one-shot symmetric.  Isolates the assumption effect:
      C  = Werner estimate + one-shot
      C2 = Werner estimate + pumping
      D  = adaptive estimate + pumping
    """
    channels  = _resolve_channels(channel_types, n_hops)
    r_per_seg = [estimate_rounds(F_base, F_target, "werner")] * n_hops
    total_cons  = 0
    total_waste = 0
    last_segs   = [F_base] * n_hops

    for attempt in range(max_chain_attempts):
        if total_cons >= max_epr_budget:
            break

        seg_fidelities = []
        attempt_cons   = 0
        success_all    = True

        for seg, ch in enumerate(channels):
            r   = r_per_seg[seg]
            res = simulate_pumping(F_base, F_target, r, ch, T_mem, op_time, max_restart=10)
            attempt_cons += res.consumed
            total_waste  += res.idle_left

            if res.success:
                seg_fidelities.append(res.fidelity)
            else:
                seg_fidelities.append(F_base)
                success_all = False

        total_cons += attempt_cons
        last_segs   = seg_fidelities[:]

        if success_all:
            F_end, _ = _do_swaps(seg_fidelities, channels)
            return ChainResult(
                success=True,
                fidelity=F_end,
                epr_consumed=total_cons,
                epr_wasted=total_waste,
                rounds_per_segment=r_per_seg[:],
                n_attempts=attempt + 1,
            )

    F_end, _ = _do_swaps(last_segs, channels)
    return ChainResult(
        success=False,
        fidelity=F_end,
        epr_consumed=total_cons,
        epr_wasted=total_waste,
        rounds_per_segment=r_per_seg[:],
        n_attempts=max_chain_attempts,
    )


# ── Strategy A2 — Adaptive (TCP) + One-shot ───────────────────────────────────

def strategy_A2_adaptive_oneshot(
    F_base:             float,
    F_target:           float,
    n_hops:             int,
    channel_types,
    state:              TCPState | None = None,
    T_mem:              float           = 80.0,
    op_time:            float           = 1.0,
    initial_rounds:     int             = 1,
    max_rounds:         int             = 8,
    backoff_factor:     int             = 2,
    recovery_threshold: int             = 3,
    max_chain_attempts: int             = 40,
    max_epr_budget:     int             = 2000,
) -> tuple[ChainResult, TCPState]:
    """
    TCP-adaptive r_est tracking (same as D) + one-shot symmetric per segment.

    Isolates the protocol effect:
      A  = internal adaptive r_est + one-shot (simulate_hybrid)
      A2 = explicit TCPState r_est  + one-shot (simulate_symmetric)
      D  = explicit TCPState r_est  + pumping  (simulate_pumping)
    """
    channels = _resolve_channels(channel_types, n_hops)

    if state is None:
        state = TCPState.initial(n_hops, initial_rounds)

    total_consumed = 0
    total_wasted   = 0
    last_seg_fidelities = [F_base] * n_hops

    for attempt in range(max_chain_attempts):
        if total_consumed >= max_epr_budget:
            F_end, _ = _do_swaps(last_seg_fidelities, channels)
            return ChainResult(
                success=False,
                fidelity=F_end,
                epr_consumed=total_consumed,
                epr_wasted=total_wasted,
                rounds_per_segment=state.r_est[:],
                n_attempts=attempt,
            ), state

        seg_fidelities = []
        attempt_cons   = 0
        failed_segs    = []

        for seg, ch in enumerate(channels):
            r = state.r_est[seg]
            # One-shot consumes 2^r pairs upfront — check budget before attempting
            if total_consumed + attempt_cons + 2 ** r > max_epr_budget:
                seg_fidelities.append(F_base)
                failed_segs.append(seg)
                state.consec_fail[seg] += 1
                continue
            res = simulate_symmetric(F_base, F_target, r, ch, T_mem, op_time)
            attempt_cons += res.consumed
            total_wasted += res.idle_left

            if res.success:
                seg_fidelities.append(res.fidelity)
                state.consec_fail[seg] = 0
            else:
                seg_fidelities.append(F_base)
                failed_segs.append(seg)
                state.consec_fail[seg] += 1

        total_consumed      += attempt_cons
        last_seg_fidelities  = seg_fidelities[:]
        state.total_attempts += 1

        # TCP backoff — per failing segment
        for seg in failed_segs:
            state.r_est[seg] = min(state.r_est[seg] * backoff_factor, max_rounds)

        # TCP timeout — all segments failing → double backoff on all
        if len(failed_segs) == n_hops:
            for seg in range(n_hops):
                state.r_est[seg] = min(state.r_est[seg] * backoff_factor, max_rounds)
            state.consec_success = 0

        if not failed_segs:
            F_end, _ = _do_swaps(seg_fidelities, channels)
            state.consec_success  += 1
            state.total_successes += 1
            state.history.append(attempt_cons)

            if state.consec_success >= recovery_threshold:
                for seg in range(n_hops):
                    state.r_est[seg] = max(initial_rounds, state.r_est[seg] - 1)
                state.consec_success = 0

            return ChainResult(
                success=True,
                fidelity=F_end,
                epr_consumed=total_consumed,
                epr_wasted=total_wasted,
                rounds_per_segment=state.r_est[:],
                n_attempts=attempt + 1,
            ), state

        state.consec_success = 0
        state.history.append(attempt_cons)

    F_end, _ = _do_swaps(seg_fidelities, channels)
    return ChainResult(
        success=False,
        fidelity=F_end,
        epr_consumed=total_consumed,
        epr_wasted=total_wasted,
        rounds_per_segment=state.r_est[:],
        n_attempts=max_chain_attempts,
    ), state


# ── Strategy Oracle — Per-segment Optimal (lower bound) ───────────────────────

def strategy_oracle_optimal(
    F_base:             float,
    F_target:           float,
    n_hops:             int,
    channel_types,
    T_mem:              float = 80.0,
    op_time:            float = 1.0,
    max_chain_attempts: int   = 40,
    max_epr_budget:     int   = 2000,
) -> ChainResult:
    """
    Oracle lower bound: knows the real channel type per segment and uses the
    optimal r*_τ (Werner→r*_w, BitFlip→r*_bf) directly.  Executes pumping.

    No estimation overhead — this is the minimum achievable EPR cost given
    the pumping protocol.
    """
    channels  = _resolve_channels(channel_types, n_hops)
    r_per_seg = [
        estimate_rounds(F_base, F_target, _chan_name(ch))
        for ch in channels
    ]
    total_cons  = 0
    total_waste = 0
    last_segs   = [F_base] * n_hops

    for attempt in range(max_chain_attempts):
        if total_cons >= max_epr_budget:
            break

        seg_fidelities = []
        attempt_cons   = 0
        success_all    = True

        for seg, ch in enumerate(channels):
            r   = r_per_seg[seg]
            res = simulate_pumping(F_base, F_target, r, ch, T_mem, op_time, max_restart=10)
            attempt_cons += res.consumed
            total_waste  += res.idle_left

            if res.success:
                seg_fidelities.append(res.fidelity)
            else:
                seg_fidelities.append(F_base)
                success_all = False

        total_cons += attempt_cons
        last_segs   = seg_fidelities[:]

        if success_all:
            F_end, _ = _do_swaps(seg_fidelities, channels)
            return ChainResult(
                success=True,
                fidelity=F_end,
                epr_consumed=total_cons,
                epr_wasted=total_waste,
                rounds_per_segment=r_per_seg[:],
                n_attempts=attempt + 1,
            )

    F_end, _ = _do_swaps(last_segs, channels)
    return ChainResult(
        success=False,
        fidelity=F_end,
        epr_consumed=total_cons,
        epr_wasted=total_waste,
        rounds_per_segment=r_per_seg[:],
        n_attempts=max_chain_attempts,
    )


# ── Experiment runner ──────────────────────────────────────────────────────────

def run_chain_trial(
    strategy:      str,
    F_base:        float,
    F_target:      float,
    n_hops:        int,
    channel_types,
    tcp_state:     TCPState | None = None,
    **kwargs,
) -> tuple[ChainResult, TCPState | None]:
    """
    Dispatch to the correct strategy and return (result, tcp_state).
    tcp_state is only meaningful for strategy 'D'.
    """
    strategy = strategy.upper()

    if strategy == "A":
        return strategy_A_purif_first(F_base, F_target, n_hops, channel_types, **kwargs), None
    elif strategy == "B":
        return strategy_B_swap_first(F_base, F_target, n_hops, channel_types, **kwargs), None
    elif strategy == "C":
        return strategy_C_worst_case_static(F_base, F_target, n_hops, channel_types, **kwargs), None
    elif strategy == "D":
        result, new_state = strategy_D_tcp_adaptive(
            F_base, F_target, n_hops, channel_types, state=tcp_state, **kwargs
        )
        return result, new_state
    elif strategy == "C2":
        return strategy_C2_static_pumping(F_base, F_target, n_hops, channel_types, **kwargs), None
    elif strategy == "A2":
        result, new_state = strategy_A2_adaptive_oneshot(
            F_base, F_target, n_hops, channel_types, state=tcp_state, **kwargs
        )
        return result, new_state
    elif strategy == "ORACLE":
        return strategy_oracle_optimal(F_base, F_target, n_hops, channel_types, **kwargs), None
    else:
        raise ValueError(f"Unknown strategy '{strategy}'. Use A, A2, B, C, C2, D, or ORACLE.")


def run_chain_experiment(
    strategies:    list[str],
    n_hops_vals:   list[int],
    F_base_vals:   list[float],
    channel_types_map: dict,     # e.g. {"Werner": "werner", "BitFlip": "bitflip", …}
    F_target:      float = 0.85,
    N:             int   = 100,
    seed:          int   = 0,
) -> dict:
    """
    Run Experiment 1: EPR cost vs n_hops for multiple strategies/channels.

    Returns a nested dict:
      results[strategy][channel_name][F_base][n_hops] = {
          'epr_mean', 'epr_std', 'success_rate', 'fidelity_mean'
      }
    """
    random.seed(seed)
    results: dict = {}

    for strat in strategies:
        results[strat] = {}
        for ch_name, ch_types in channel_types_map.items():
            results[strat][ch_name] = {}
            for F_base in F_base_vals:
                results[strat][ch_name][F_base] = {}
                for n_hops in n_hops_vals:
                    eprs, fids, successes = [], [], []
                    for _ in range(N):
                        res, _ = run_chain_trial(strat, F_base, F_target,
                                                  n_hops, ch_types)
                        eprs.append(res.epr_consumed)
                        fids.append(res.fidelity)
                        successes.append(int(res.success))

                    import math as _math
                    mean_epr = sum(eprs) / N
                    std_epr  = _math.sqrt(sum((x - mean_epr)**2 for x in eprs) / N)
                    results[strat][ch_name][F_base][n_hops] = {
                        "epr_mean":    mean_epr,
                        "epr_std":     std_epr,
                        "success_rate": sum(successes) / N,
                        "fidelity_mean": sum(fids) / N,
                    }

    return results


def run_heatmap_chain(
    strategy:      str,
    channel_types,
    n_hops:        int,
    F_init_vals,
    F_tgt_vals,
    N:             int   = 50,
    seed:          int   = 0,
) -> tuple:
    """
    Runs N trials per (F_init, F_tgt) cell for a chain of n_hops.
    Returns (epr_grid, success_grid, fidelity_grid).
    epr_grid[i,j] = mean EPR consumed over N trials.
    """
    import numpy as np
    random.seed(seed)
    n_i, n_j = len(F_init_vals), len(F_tgt_vals)
    epr_grid  = np.zeros((n_i, n_j))
    suc_grid  = np.zeros((n_i, n_j))
    fid_grid  = np.zeros((n_i, n_j))

    for i, Fi in enumerate(F_init_vals):
        for j, Ft in enumerate(F_tgt_vals):
            if Ft <= Fi:
                continue
            eprs, sucs, fids = [], [], []
            for _ in range(N):
                res, _ = run_chain_trial(strategy, Fi, Ft, n_hops, channel_types)
                eprs.append(res.epr_consumed)
                sucs.append(int(res.success))
                fids.append(res.fidelity)
            epr_grid[i, j] = sum(eprs) / N
            suc_grid[i, j] = sum(sucs) / N
            fid_grid[i, j] = sum(fids) / N

    return epr_grid, suc_grid, fid_grid
