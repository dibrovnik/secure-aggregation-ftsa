"""
checks.py - Correctness and invariant verification for aggregation results.
"""
from typing import Optional


def check_correctness(recovered_sum, expected_sum, tolerance: float = 1e-6) -> bool:
    """
    Verify that recovered_sum matches expected_sum element-wise.

    Parameters
    ----------
    recovered_sum : list of int/float or int/float
        The result returned by the aggregation protocol.
    expected_sum : list of int/float or int/float
        The ground-truth sum.
    tolerance : float
        Absolute tolerance for floating-point comparisons (default 1e-6).
        For integer arithmetic, exact equality is checked.

    Returns
    -------
    bool : True if results match within tolerance.
    """
    if recovered_sum is None or expected_sum is None:
        return False

    if isinstance(recovered_sum, (int, float)) and isinstance(expected_sum, (int, float)):
        return abs(recovered_sum - expected_sum) <= tolerance

    if len(recovered_sum) != len(expected_sum):
        return False

    for a, b in zip(recovered_sum, expected_sum):
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                return False
        else:
            if abs(float(a) - float(b)) > tolerance:
                return False
    return True


def check_privacy_invariant(t: int, t_min: int) -> bool:
    """
    Verify that the chosen threshold meets the minimum privacy requirement.

    Parameters
    ----------
    t : int
        The threshold used in the protocol run.
    t_min : int
        The minimum acceptable threshold for privacy.

    Returns
    -------
    bool : True if t >= t_min.
    """
    return t >= t_min


def check_grouping_consistency(grouped_result, ungrouped_result,
                                tolerance: float = 1e-6) -> bool:
    """
    Verify that grouped aggregation produces the same result as ungrouped.

    Parameters
    ----------
    grouped_result : list
        Result from GroupedFTSA.run().
    ungrouped_result : list
        Result from standard FTSA.
    tolerance : float
        Tolerance for comparison.

    Returns
    -------
    bool : True if results match.
    """
    return check_correctness(grouped_result, ungrouped_result, tolerance)
