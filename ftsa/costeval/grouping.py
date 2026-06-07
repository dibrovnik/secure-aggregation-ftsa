"""
grouping.py - Grouped FTSA orchestration without modifying cryptographic code.

Splits n agents into groups of size g, runs standard FTSA aggregation inside
each group, then sums group results on the server side.
"""
import random
from math import ceil
from typing import List, Any, Optional, Dict


def partition(clients: List[Any], g: int, rng: random.Random) -> List[List[Any]]:
    """
    Partition clients into groups of size g (last group may be smaller).

    Parameters
    ----------
    clients : list
        List of client objects.
    g : int
        Target group size.
    rng : random.Random
        Seeded RNG for shuffling.

    Returns
    -------
    list of lists : client groups
    """
    shuffled = list(clients)
    rng.shuffle(shuffled)
    groups = []
    for i in range(0, len(shuffled), g):
        groups.append(shuffled[i:i + g])
    return groups


def select_group_size(n: int, m: int, p: float, t: int,
                      cost_params: Optional[Dict],
                      g_candidates: Optional[List[int]] = None,
                      P_cpu: float = 15.0,
                      e_tx: float = 1e-7) -> int:
    """
    Select g* = argmin_g PredictedTotalCost for grouped FTSA.

    The total cost scales as (n / g) * cost_per_group, where
    cost_per_group uses the fitted model with n=g.

    Parameters
    ----------
    n : int
        Total number of clients.
    m : int
        Input vector dimension.
    p : float
        Dropout probability.
    t : int
        Threshold per group (absolute, not fraction).
    cost_params : dict or None
        Fitted cost model parameters.
    g_candidates : list of int, optional
        Candidate group sizes. Defaults to [n//4, n//2, n] clipped to [2, n].
    P_cpu, e_tx : float
        Energy parameters.

    Returns
    -------
    int : selected group size g*
    """
    if g_candidates is None:
        g_candidates = sorted(set([
            max(2, n // 4),
            max(2, n // 2),
            n,
        ]))

    # Filter to valid group sizes
    g_candidates = [g for g in g_candidates if 2 <= g <= n]
    if not g_candidates:
        return n

    best_g = n
    best_cost = float("inf")

    for g in g_candidates:
        num_groups = ceil(n / g)
        t_g = min(t, g)  # threshold per group cannot exceed group size

        if cost_params is not None:
            from ftsa.costeval.cost_model import predict
            pred = predict(cost_params, g, m, p, t_g, P_cpu=P_cpu, e_tx=e_tx)
            total_cost = pred["E_energy"] * num_groups
        else:
            # Heuristic: cost ~ g^2 (quadratic in group size), so smaller is better
            total_cost = float(g ** 2 * num_groups)

        if total_cost < best_cost:
            best_cost = total_cost
            best_g = g

    return best_g


class GroupedFTSA:
    """
    Orchestrates grouped FTSA aggregation without touching crypto internals.

    Each group runs a full FTSA round independently. Group sums are then
    combined server-side by plain integer addition.

    Parameters
    ----------
    clients_dict : dict {uid: Client}
        Dictionary of FTSA clients.
    g : int
        Group size.
    run_group_fn : callable
        Function(group_clients_dict, threshold) -> (result_vector, metrics_list)
        Must return the plaintext aggregate for the group.
    threshold : int
        Secret-sharing threshold per group.
    rng : random.Random
        Seeded RNG.
    """

    def __init__(self, clients_dict: Dict[int, Any], g: int,
                 run_group_fn,
                 threshold: int,
                 rng: random.Random):
        self.clients_dict = clients_dict
        self.g = g
        self.run_group_fn = run_group_fn
        self.threshold = threshold
        self.rng = rng

    def run(self):
        """
        Run grouped aggregation.

        Returns
        -------
        aggregate : list
            Sum of all group aggregates (plaintext vector).
        group_results : list of vectors
            Individual group aggregate vectors.
        """
        client_list = list(self.clients_dict.items())  # [(uid, client), ...]
        groups = partition(client_list, self.g, self.rng)

        group_results = []
        for group in groups:
            group_dict = dict(group)
            # Re-index group clients starting from 1
            reindexed = {}
            uid_map = {}
            for new_idx, (orig_uid, client) in enumerate(group_dict.items(), start=1):
                uid_map[new_idx] = orig_uid
                reindexed[new_idx] = client

            t_g = min(self.threshold, len(reindexed))
            result = self.run_group_fn(reindexed, t_g)
            if result is not None:
                group_results.append(result)

        if not group_results:
            return None, []

        # Sum group results element-wise
        aggregate = list(group_results[0])
        for gr in group_results[1:]:
            for i in range(len(aggregate)):
                aggregate[i] += gr[i]

        return aggregate, group_results
