"""
Purification scheduling strategies (Tavares, Abreu et al., UFPA).

Symmetric  — reserves 2^r pairs upfront; ONE SHOT per attempt (no per-op retry);
             if any operation fails the attempt fails. Success probability ≈ ∏ p_suc.
Pumping    — 1 new pair per round, sequential; restarts allowed (up to max_restart);
             pre-scheduled future pairs are reused on restart.
Hybrid     — no prior channel knowledge; adaptive r_est; pair reuse pool; calls
             the same one-shot symmetric or pumping internally.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .channels import Channel, BitFlipChannel, WernerChannel


# ── helpers ───────────────────────────────────────────────────────────────────

def _decay(F: float, dt: float, T_mem: float) -> float:
    if T_mem <= 0 or dt <= 0:
        return F
    return F * math.exp(-dt / T_mem)


def estimate_rounds(F_base: float, F_target: float, channel_name: str) -> int:
    """
    Deterministic round estimate (homogeneous symmetric trajectory).
    Returns 0 if F_base >= F_target; 15 if unreachable within 15 rounds.
    """
    if F_base >= F_target:
        return 0
    ch: Channel = BitFlipChannel() if channel_name == "bitflip" else WernerChannel()
    F = F_base
    for r in range(1, 16):
        F_new = ch.F_out(F, F)
        if F_new <= F + 1e-9:
            return 15
        F = F_new
        if F >= F_target:
            return r
    return 15


# ── result type ───────────────────────────────────────────────────────────────

@dataclass
class PurResult:
    success:     bool
    fidelity:    float
    consumed:    int   # new EPR pairs drawn from source
    reused:      int   # idle pairs reused
    ops:         int   # purification operations attempted
    rounds_done: int
    idle_left:   int = 0   # unused pairs at end (waste)


# ── Symmetric strategy  (ONE SHOT, no per-op retry) ──────────────────────────

def simulate_symmetric(
    F_base: float,
    F_target: float,
    r_est: int,
    channel: Channel,
    T_mem: float = 100.0,
    op_time: float = 1.0,
) -> PurResult:
    """
    Symmetric scheduling — one shot, no retry.
    Reserves 2^r_est pairs; runs r_est parallel rounds.
    If any operation fails → attempt fails immediately.
    Success probability ≈ product of per-round p_suc values.
    Decoherence applied during inter-op synchronisation.
    """
    if r_est <= 0:
        ok = F_base >= F_target
        return PurResult(ok, F_base, 0, 0, 0, 0)

    n_initial = 2 ** r_est
    consumed = n_initial
    ops = 0
    t = 0.0
    pairs = [(F_base, 0.0)] * n_initial   # (fidelity, time_ready)

    for rnd in range(r_est):
        n_ops = len(pairs) // 2
        if n_ops == 0:
            break

        results: list[tuple[float, float]] = []
        t_round_end = t

        for k in range(n_ops):
            F1, ta1 = pairs[2 * k]
            F2, ta2 = pairs[2 * k + 1]
            F1 = _decay(F1, t - ta1, T_mem)
            F2 = _decay(F2, t - ta2, T_mem)

            ops += 1
            t_end = t + op_time
            ok, F_out = channel.attempt(F1, F2)

            if not ok:
                # No retry: fail immediately
                return PurResult(False, F_base, consumed, 0, ops, rnd, 0)

            results.append((F_out, t_end))
            t_round_end = max(t_round_end, t_end)

        # Synchronise: decohere early completions to round_end
        pairs = [
            (_decay(f, t_round_end - td, T_mem), t_round_end)
            for f, td in results
        ]
        t = t_round_end

        best = max(f for f, _ in pairs)
        if best >= F_target:
            idle = len(pairs) - 1
            return PurResult(True, best, consumed, 0, ops, rnd + 1, idle)

    best = max((f for f, _ in pairs), default=F_base)
    idle = max(0, len(pairs) - 1)
    return PurResult(best >= F_target, best, consumed, 0, ops, r_est, idle)


# ── Pumping strategy  (WITH restart, pre-scheduled pair reuse) ────────────────

def simulate_pumping(
    F_base: float,
    F_target: float,
    r_est: int,
    channel: Channel,
    T_mem: float = 100.0,
    op_time: float = 1.0,
    max_restart: int = 30,
) -> PurResult:
    """
    Pumping scheduling — restart allowed.
    Each attempt: 1 anchor pair + 1 new pair per round (r_est rounds).
    On failure: restart; pairs pre-scheduled for future rounds are saved
    in an idle pool and reused in the next attempt.
    """
    if r_est <= 0:
        ok = F_base >= F_target
        return PurResult(ok, F_base, 0, 0, 0, 0)

    consumed = 0
    reused   = 0
    ops      = 0
    t        = 0.0
    idle: list[tuple[float, float]] = []   # (fidelity, t_created)

    def _get() -> float:
        nonlocal consumed, reused
        if idle:
            Fp, tp = idle.pop(0)
            Fd = _decay(Fp, t - tp, T_mem)
            if Fd > F_base * 0.6:
                reused += 1
                return Fd
        consumed += 1
        return F_base

    for _ in range(max_restart):
        cur_F = _get()     # anchor pair

        failed_at = -1
        for rnd in range(r_est):
            ops += 1
            F2 = _get()
            t += op_time
            ok, F_out = channel.attempt(cur_F, F2)

            if ok:
                cur_F = F_out
                if cur_F >= F_target:
                    return PurResult(True, cur_F, consumed, reused,
                                     ops, rnd + 1, len(idle))
            else:
                if cur_F > F_base * 0.9:
                    idle.append((cur_F, t))
                failed_at = rnd
                break

        if failed_at < 0:
            # Completed r_est rounds without reaching F_target
            # (fidelity plateaued below target — restart again)
            pass

    return PurResult(False, F_base, consumed, reused, ops, 0, len(idle))


# ── Hybrid strategy  (adaptive r_est, no channel assumption) ─────────────────

def simulate_hybrid(
    F_base: float,
    F_target: float,
    channel: Channel,
    mode: str = "pumping",           # "pumping" | "symmetric"
    T_mem: float = 100.0,
    op_time: float = 1.0,
    consec_fail_threshold: int = 3,
    max_ops: int = 120,
    max_epr: int | None = None,      # hard cap on EPR pairs consumed; None = no cap
) -> PurResult:
    """
    Hybrid adaptive strategy — no prior channel knowledge.
    Starts with r_est=1 and increments after `consec_fail_threshold` consecutive
    failures.  Maintains an idle pool for EPR pair reuse.

    With mode='pumping':   uses pumping logic (restarts allowed).
    With mode='symmetric': uses one-shot symmetric logic per attempt.
    """
    r_est  = 1
    consec = 0
    total_consumed = 0
    total_reused   = 0
    total_ops      = 0
    t              = 0.0
    idle: list[tuple[float, float]] = []

    def _get() -> float:
        nonlocal total_consumed, total_reused
        if idle:
            Fp, tp = idle.pop(0)
            Fd = _decay(Fp, t - tp, T_mem)
            if Fd > F_base * 0.6:
                total_reused += 1
                return Fd
        total_consumed += 1
        return F_base

    while total_ops < max_ops:
        if mode == "pumping":
            ok, final_F, d_ops = _attempt_pumping(
                r_est, F_base, F_target, channel, _get, idle, t, op_time
            )
        else:
            # For symmetric, all 2^r_est pairs are consumed upfront; check budget first.
            if max_epr is not None and total_consumed + 2 ** r_est > max_epr:
                break
            ok, final_F, d_ops = _attempt_symmetric(
                r_est, F_base, F_target, channel, _get, t, op_time, T_mem
            )

        total_ops += d_ops
        t += d_ops * op_time

        if ok:
            return PurResult(True, final_F, total_consumed, total_reused,
                             total_ops, r_est, len(idle))

        consec += 1
        if consec >= consec_fail_threshold:
            r_est = min(r_est + 1, 8)
            consec = 0
            # Buffer extra pairs proportional to updated estimate
            for _ in range(r_est):
                idle.append((F_base, t))
                total_consumed += 1

    return PurResult(False, F_base, total_consumed, total_reused,
                     total_ops, 0, len(idle))


def _attempt_pumping(r_est, F_base, F_target, channel, get_fn, idle, t_ref, op_time):
    """One pumping attempt. Returns (success, F, n_ops)."""
    cur = get_fn()
    n_ops = 0
    for rnd in range(r_est):
        F2 = get_fn()
        n_ops += 1
        ok, F_out = channel.attempt(cur, F2)
        if ok:
            cur = F_out
            if cur >= F_target:
                return True, cur, n_ops
        else:
            if cur > F_base * 0.9:
                idle.append((cur, t_ref + n_ops * op_time))
            return False, F_base, n_ops
    return False, cur, n_ops


def _attempt_symmetric(r_est, F_base, F_target, channel, get_fn, t_ref, op_time, T_mem):
    """One symmetric attempt (no per-op retry). Returns (success, F, n_ops)."""
    n_initial = 2 ** r_est
    pairs = [(get_fn(), t_ref) for _ in range(n_initial)]
    t = t_ref
    n_ops = 0

    for rnd in range(r_est):
        n_grp = len(pairs) // 2
        if n_grp == 0:
            break
        results = []
        t_end_rnd = t

        for k in range(n_grp):
            F1, _ = pairs[2 * k]
            F2, _ = pairs[2 * k + 1]
            n_ops += 1
            t_op = t + op_time
            ok, F_out = channel.attempt(F1, F2)
            if not ok:
                return False, F_base, n_ops
            results.append((F_out, t_op))
            t_end_rnd = max(t_end_rnd, t_op)

        pairs = [(_decay(f, t_end_rnd - td, T_mem), t_end_rnd)
                 for f, td in results]
        t = t_end_rnd
        best = max(f for f, _ in pairs)
        if best >= F_target:
            return True, best, n_ops

    best = max((f for f, _ in pairs), default=F_base)
    return best >= F_target, best, n_ops
