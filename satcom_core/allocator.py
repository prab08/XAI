"""
allocator.py

Dynamic satellite resource allocation across spot beams.

Implements four allocation strategies that mirror real SATCOM resource
managers (DVB-S2X / DRA-style bandwidth managers and beam-hopping
schedulers):

  1. Equal Split          - naive baseline, capacity split evenly
  2. Proportional Fair    - capacity split proportional to (predicted) demand
  3. Priority-Weighted    - demand share weighted by traffic-class priority
                             (Emergency > Maritime/Aero > Enterprise > Consumer)
  4. Optimized (LP)       - linear program that maximizes total *weighted*
                             served demand subject to a total capacity
                             constraint and a minimum guaranteed capacity
                             per beam (prevents starvation) -- this is the
                             closest analogue to a real AI/optimization-driven
                             dynamic resource allocator.

All strategies respect a per-beam `capacity_derate` (0-1] which models
scenario effects such as rain fade or interference reducing how much of
a beam's allocation is actually usable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .traffic_simulator import PRIORITY_WEIGHTS


def _min_guarantee(demand: dict, min_frac: float = 0.15) -> dict:
    return {b: d * min_frac for b, d in demand.items()}


def equal_split(demand: dict, capacity_total: float, derate: dict | None = None) -> dict:
    beams = list(demand.keys())
    derate = derate or {b: 1.0 for b in beams}
    share = capacity_total / len(beams)
    return {b: min(share * derate[b], demand[b]) if demand[b] > 0 else 0.0 for b in beams}


def proportional_fair(demand: dict, capacity_total: float, derate: dict | None = None) -> dict:
    beams = list(demand.keys())
    derate = derate or {b: 1.0 for b in beams}
    total_demand = sum(demand.values()) or 1.0
    alloc = {}
    for b in beams:
        raw_share = capacity_total * (demand[b] / total_demand)
        alloc[b] = min(raw_share, demand[b]) * derate[b]
    return alloc


def priority_weighted(
    demand: dict, capacity_total: float, priorities: dict, derate: dict | None = None
) -> dict:
    beams = list(demand.keys())
    derate = derate or {b: 1.0 for b in beams}
    weights = {b: PRIORITY_WEIGHTS.get(priorities.get(b, "Consumer Broadband"), 1.0) for b in beams}
    weighted_demand = {b: demand[b] * weights[b] for b in beams}
    total_weighted = sum(weighted_demand.values()) or 1.0
    alloc = {}
    for b in beams:
        raw_share = capacity_total * (weighted_demand[b] / total_weighted)
        alloc[b] = min(raw_share, demand[b]) * derate[b]
    return alloc


def optimized_lp(
    demand: dict,
    capacity_total: float,
    priorities: dict,
    derate: dict | None = None,
    min_guarantee_frac: float = 0.15,
) -> dict:
    """
    Linear program:
        maximize   sum_i  w_i * x_i                 (weighted served traffic)
        subject to sum_i  x_i          <= capacity_total
                   x_i <= demand_i * derate_i         (can't serve more than usable demand)
                   x_i >= min_guarantee_i             (no beam fully starved)

    Solved with scipy.optimize.linprog (HiGHS). This is the "AI/optimization
    driven" allocator -- in a real system this LP (or a richer MILP with
    beam-hopping time-slot constraints) would be re-solved every scheduling
    epoch using the AI-predicted demand as input.
    """
    beams = list(demand.keys())
    n = len(beams)
    derate = derate or {b: 1.0 for b in beams}
    weights = np.array(
        [PRIORITY_WEIGHTS.get(priorities.get(b, "Consumer Broadband"), 1.0) for b in beams]
    )
    usable_demand = np.array([demand[b] * derate[b] for b in beams])
    min_guarantee = usable_demand * min_guarantee_frac

    # linprog minimizes, so negate the objective to maximize weighted throughput
    c = -weights

    # sum(x) <= capacity_total
    A_ub = [np.ones(n)]
    b_ub = [capacity_total]

    bounds = [
        (float(min_guarantee[i]), float(max(usable_demand[i], min_guarantee[i])))
        for i in range(n)
    ]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if res.success:
        x = res.x
    else:
        # Infeasible (rare edge case, e.g. min guarantees exceed capacity) ->
        # fall back to proportional fair on the guarantees themselves
        total_guarantee = min_guarantee.sum() or 1.0
        x = min_guarantee * min(1.0, capacity_total / total_guarantee)

    return {beams[i]: float(x[i]) for i in range(n)}


def allocate(
    method: str,
    demand: dict,
    capacity_total: float,
    priorities: dict,
    derate: dict | None = None,
) -> dict:
    if method == "Equal Split":
        return equal_split(demand, capacity_total, derate)
    elif method == "Proportional Fair":
        return proportional_fair(demand, capacity_total, derate)
    elif method == "Priority-Weighted":
        return priority_weighted(demand, capacity_total, priorities, derate)
    elif method == "AI-Optimized (LP)":
        return optimized_lp(demand, capacity_total, priorities, derate)
    else:
        raise ValueError(f"Unknown allocation method: {method}")


# ---------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------

def jains_fairness_index(values: list[float]) -> float:
    arr = np.array(values, dtype=float)
    if arr.sum() == 0:
        return 1.0
    return float((arr.sum() ** 2) / (len(arr) * np.sum(arr ** 2)))


def utilization(allocation: dict, capacity_total: float) -> float:
    return float(sum(allocation.values()) / capacity_total) if capacity_total > 0 else 0.0


def unmet_demand(demand: dict, allocation: dict) -> dict:
    return {b: max(0.0, demand[b] - allocation.get(b, 0.0)) for b in demand}


def estimate_latency_ms(load_ratio: float, base_latency_ms: float = 550) -> float:
    """
    GEO-typical base propagation latency (~550ms round trip) plus queueing
    delay that grows sharply as beam load approaches saturation
    (simple M/M/1-like queueing approximation).
    """
    load_ratio = min(load_ratio, 0.985)
    queueing = 40 * (load_ratio / (1 - load_ratio + 1e-6))
    return base_latency_ms + queueing


def estimate_packet_loss_pct(load_ratio: float) -> float:
    """Packet loss ramps up nonlinearly once a beam is oversubscribed."""
    if load_ratio <= 1.0:
        return max(0.0, (load_ratio - 0.9) * 5) if load_ratio > 0.9 else 0.0
    return min(40.0, (load_ratio - 1.0) * 60 + 0.5)