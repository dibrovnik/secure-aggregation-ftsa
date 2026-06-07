"""
unreliability.py - Dropout models for unreliable environments.
"""
import random
from typing import List, Tuple, Any


def apply_dropout(clients: List[Any], p: float, rng: random.Random) -> Tuple[List[Any], List[Any]]:
    """
    Apply Bernoulli dropout to a list of clients.

    Each client survives independently with probability (1 - p).

    Parameters
    ----------
    clients : list
        List of client objects (or identifiers).
    p : float
        Dropout probability in [0, 1).
    rng : random.Random
        Seeded random generator for reproducibility.

    Returns
    -------
    survivors : list
        Clients that survived.
    dropouts : list
        Clients that dropped out.
    """
    survivors = []
    dropouts = []
    for c in clients:
        if rng.random() >= p:
            survivors.append(c)
        else:
            dropouts.append(c)
    return survivors, dropouts


class DropoutModel:
    """
    Stateful dropout model with a fixed seed.

    Parameters
    ----------
    p : float
        Per-client dropout probability.
    seed : int
        Random seed for reproducibility (default: 12345).
    """

    def __init__(self, p: float, seed: int = 12345):
        self.p = p
        self.seed = seed
        self._rng = random.Random(seed)

    def reset(self):
        """Reset the internal RNG to the initial seed."""
        self._rng = random.Random(self.seed)

    def apply(self, clients: List[Any]) -> Tuple[List[Any], List[Any]]:
        """Apply dropout to clients, returning (survivors, dropouts)."""
        return apply_dropout(clients, self.p, self._rng)

    def expected_survivors(self, n: int) -> float:
        """Expected number of survivors for n clients."""
        return n * (1.0 - self.p)
