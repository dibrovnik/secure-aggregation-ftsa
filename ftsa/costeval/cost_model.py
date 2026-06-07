"""
cost_model.py - Analytical-empirical cost model for secure aggregation.

Model structure:
    C_comp(n, m, p, t) ≈ a0 + a1*n + a2*n^2 + a3*n*m + a4*(p*n)*t
    V_comm(n, m, p, t) ≈ b0 + b1*n + b2*n^2 + b3*n*m + b4*(p*n)*t
    E_energy = C_comp * P_cpu + V_comm * e_tx
"""
import json
import os
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


def _build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build the [1, n, n^2, n*m, (p*n)*t] feature matrix from a DataFrame."""
    n = df["n"].values.astype(float)
    m = df["m"].values.astype(float)
    p = df["p"].values.astype(float)
    t = df["t"].values.astype(float)
    X = np.column_stack([
        np.ones(len(n)),   # a0/b0
        n,                  # a1/b1
        n ** 2,             # a2/b2
        n * m,              # a3/b3
        (p * n) * t,        # a4/b4
    ])
    return X


def _feature_vector(n: float, m: float, p: float, t: float) -> np.ndarray:
    return np.array([1.0, n, n ** 2, n * m, (p * n) * t])


def fit(df_measured: pd.DataFrame) -> Dict[str, Any]:
    """
    Fit cost model parameters from measured data.

    Expects df_measured to contain columns: n, m, p, t, T (seconds), V_out (bytes).
    Aggregates per (n, m, p, t) by summing T and V_out across roles/phases first,
    then fits two sets of regression coefficients.

    Parameters
    ----------
    df_measured : pd.DataFrame
        Raw metrics data.

    Returns
    -------
    params : dict with keys 'a' (5 coefficients for T) and 'b' (5 coefficients for V)
    """
    # Aggregate total time and communication per run scenario
    agg = df_measured.groupby(["n", "m", "p", "t", "run_id"]).agg(
        T_total=("T", "sum"),
        V_total=("V_out", "sum"),
    ).reset_index()

    X = _build_feature_matrix(agg)
    y_T = agg["T_total"].values
    y_V = agg["V_total"].values

    # Least-squares fit
    a, _, _, _ = np.linalg.lstsq(X, y_T, rcond=None)
    b, _, _, _ = np.linalg.lstsq(X, y_V, rcond=None)

    return {"a": a.tolist(), "b": b.tolist()}


def predict(params: Dict[str, Any], n: float, m: float, p: float, t: float,
            g: Optional[float] = None,
            P_cpu: float = 15.0, e_tx: float = 1e-7) -> Dict[str, float]:
    """
    Predict cost components for given scenario parameters.

    Parameters
    ----------
    params : dict
        Fitted parameters from fit().
    n, m, p, t : float
        Scenario parameters.
    g : float, optional
        Group size (not used in linear model, reserved for extension).
    P_cpu : float
        CPU power in watts.
    e_tx : float
        Energy per transmitted byte in J/byte.

    Returns
    -------
    dict with keys: C_comp (s), V_comm (bytes), E_energy (J)
    """
    x = _feature_vector(float(n), float(m), float(p), float(t))
    a = np.array(params["a"])
    b = np.array(params["b"])

    C_comp = max(float(np.dot(a, x)), 0.0)
    V_comm = max(float(np.dot(b, x)), 0.0)
    E_energy = C_comp * P_cpu + V_comm * e_tx

    return {"C_comp": C_comp, "V_comm": V_comm, "E_energy": E_energy}


def evaluate(params: Dict[str, Any], df_test: pd.DataFrame,
             P_cpu: float = 15.0, e_tx: float = 1e-7) -> Dict[str, float]:
    """
    Evaluate model accuracy on test data using MAPE.

    Parameters
    ----------
    params : dict
    df_test : pd.DataFrame
    P_cpu, e_tx : float

    Returns
    -------
    dict with keys: mape_T, mape_V, mape_E
    """
    agg = df_test.groupby(["n", "m", "p", "t", "run_id"]).agg(
        T_total=("T", "sum"),
        V_total=("V_out", "sum"),
    ).reset_index()

    mape_T_list, mape_V_list, mape_E_list = [], [], []
    for _, row in agg.iterrows():
        pred = predict(params, row["n"], row["m"], row["p"], row["t"],
                       P_cpu=P_cpu, e_tx=e_tx)
        actual_T = row["T_total"]
        actual_V = row["V_total"]
        actual_E = actual_T * P_cpu + actual_V * e_tx

        if actual_T > 0:
            mape_T_list.append(abs(pred["C_comp"] - actual_T) / actual_T)
        if actual_V > 0:
            mape_V_list.append(abs(pred["V_comm"] - actual_V) / actual_V)
        if actual_E > 0:
            mape_E_list.append(abs(pred["E_energy"] - actual_E) / actual_E)

    return {
        "mape_T": float(np.mean(mape_T_list)) if mape_T_list else float("nan"),
        "mape_V": float(np.mean(mape_V_list)) if mape_V_list else float("nan"),
        "mape_E": float(np.mean(mape_E_list)) if mape_E_list else float("nan"),
    }


def save_params(params: Dict[str, Any], path: str = "cost_model_params.json"):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(params, f, indent=2)


def load_params(path: str = "cost_model_params.json") -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def save_mape(mape: Dict[str, float], path: str = "cost_model_mape.csv"):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    df = pd.DataFrame([mape])
    df.to_csv(path, index=False)
