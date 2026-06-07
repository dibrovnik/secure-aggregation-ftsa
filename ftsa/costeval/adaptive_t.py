"""
adaptive_t.py - Adaptive threshold selection for fault-tolerant secure aggregation.
"""
from math import ceil
from scipy.stats import binom
from typing import Dict, Any, Optional


def survival_probability(n: int, p: float, t: int) -> float:
    """
    Compute P(Binomial(n, 1-p) >= t), i.e., the probability that at least t
    out of n clients survive when each client drops with probability p.

    Parameters
    ----------
    n : int
        Total number of clients.
    p : float
        Per-client dropout probability.
    t : int
        Required minimum survivors (threshold).

    Returns
    -------
    float : probability in [0, 1]
    """
    # Number of survivors ~ Binom(n, 1-p)
    # P(survivors >= t) = 1 - P(survivors <= t-1) = binom.sf(t-1, n, 1-p)
    if p >= 1.0:
        return 0.0
    if t <= 0:
        return 1.0
    return float(binom.sf(t - 1, n, 1.0 - p))


def select_threshold(n: int, p: float, S_star: float, t_min: int,
                     cost_params: Optional[Dict[str, Any]],
                     m: int = 10000,
                     P_cpu: float = 15.0,
                     e_tx: float = 1e-7) -> int:
    """
    Select t* = argmin_t PredictedCost(n, m, p, t)
    subject to:
        P(Binom(n, 1-p) >= t) >= S_star   AND   t >= t_min

    Parameters
    ----------
    n : int
        Total number of clients.
    p : float
        Per-client dropout probability.
    S_star : float
        Required survival probability (e.g. 0.99).
    t_min : int
        Hard lower bound on threshold (privacy guarantee).
    cost_params : dict or None
        Fitted cost model parameters (from cost_model.fit).
        If None, uses simple heuristic: t* = t_min when feasible.
    m : int
        Input vector dimension.
    P_cpu : float
        CPU power in watts.
    e_tx : float
        Energy per byte in J/byte.

    Returns
    -------
    int : selected threshold t*
    """
    # Candidate range: [t_min, n]
    # Lower t -> more survivors likely needed, better survivability
    # Higher t -> stronger privacy, but higher cost
    # We want minimum cost subject to survival constraint
    # survival_probability is DECREASING in t, so we find the feasible range and pick min cost

    feasible = []
    for t in range(t_min, n + 1):
        surv_prob = survival_probability(n, p, t)
        if surv_prob >= S_star:
            feasible.append(t)

    if not feasible:
        # No t satisfies S_star; fall back to t_min
        return t_min

    best_t = None
    best_cost = float("inf")

    for t in feasible:
        if cost_params is not None:
            from ftsa.costeval.cost_model import predict
            pred = predict(cost_params, n, m, p, t, P_cpu=P_cpu, e_tx=e_tx)
            cost = pred["E_energy"]
        else:
            # Heuristic: prefer smaller t (less crypto work)
            cost = float(t)

        if cost < best_cost:
            best_cost = cost
            best_t = t

    return best_t


def compute_default_threshold(n: int, fraction: float = 2.0 / 3.0) -> int:
    """Compute the default 2/3 threshold."""
    return ceil(fraction * n)
