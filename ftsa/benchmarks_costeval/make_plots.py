"""
make_plots.py - Generate 7 figures from experiment results.

Usage:
    python -m ftsa.benchmarks_costeval.make_plots \
        --results results/raw_metrics.csv \
        --output results/figures
"""
import argparse
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

warnings.filterwarnings("ignore")

# Black-and-white friendly style
STYLES = {
    "ftsa_fixed":    {"linestyle": "-",  "marker": "o", "color": "black"},
    "ftsa_adaptive": {"linestyle": "--", "marker": "s", "color": "dimgray"},
    "ftsa_grouped":  {"linestyle": ":",  "marker": "^", "color": "gray"},
    "secagg":        {"linestyle": "-.", "marker": "D", "color": "darkgray"},
}
DPI = 300


def save_fig(fig, output_dir: str, name: str):
    os.makedirs(output_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(output_dir, f"{name}.{ext}")
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.png / {name}.pdf")


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[~df["recovery_failed"].astype(bool)].copy()
    return df


def agg_run_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Sum metrics across phases for each run."""
    return df.groupby(["protocol", "n", "m", "p", "t", "run_id"]).agg(
        T_total=("T", "sum"),
        V_total=("V_out", "sum"),
        E_total=("E", "sum"),
        Mem_max=("Mem", "max"),
    ).reset_index()


# ------------------------------------------------------------------
# Figure 1: Total cost (E) vs dropout rate p
# ------------------------------------------------------------------
def fig1_cost_vs_p(df: pd.DataFrame, output_dir: str, m_val: int = 10000, n_val: int = 100):
    totals = agg_run_totals(df)
    sub = totals[(totals["m"] == m_val) & (totals["n"] == n_val)]
    if sub.empty:
        # Try any available n and m
        n_val = totals["n"].iloc[0] if not totals.empty else n_val
        m_val = totals["m"].iloc[0] if not totals.empty else m_val
        sub = totals[(totals["m"] == m_val) & (totals["n"] == n_val)]

    fig, ax = plt.subplots(figsize=(7, 4))
    protocols_to_show = ["secagg", "ftsa_adaptive", "ftsa_fixed"]
    for proto in protocols_to_show:
        pdata = sub[sub["protocol"] == proto]
        if pdata.empty:
            continue
        grouped = pdata.groupby("p")["E_total"].agg(["mean", "std"]).reset_index()
        style = STYLES.get(proto, {"linestyle": "-", "marker": "o", "color": "black"})
        ax.errorbar(grouped["p"], grouped["mean"],
                    yerr=grouped["std"].fillna(0),
                    label=proto, capsize=4,
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    color=style["color"])
    ax.set_xlabel("Dropout rate p")
    ax.set_ylabel("Total energy (J)")
    ax.set_title(f"Total cost vs dropout (n={n_val}, m={m_val})")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save_fig(fig, output_dir, "fig1_cost_vs_p")


# ------------------------------------------------------------------
# Figure 2: Aggregation time vs n
# ------------------------------------------------------------------
def fig2_time_vs_n(df: pd.DataFrame, output_dir: str, m_val: int = 10000, p_val: float = 0.1):
    totals = agg_run_totals(df)
    sub = totals[(totals["m"] == m_val) & (np.isclose(totals["p"], p_val, atol=0.01))]
    if sub.empty:
        sub = totals[(totals["m"] == m_val)]

    fig, ax = plt.subplots(figsize=(7, 4))
    protocols_to_show = ["ftsa_fixed", "ftsa_grouped"]
    for proto in protocols_to_show:
        pdata = sub[sub["protocol"] == proto]
        if pdata.empty:
            continue
        grouped = pdata.groupby("n")["T_total"].agg(["mean", "std"]).reset_index()
        style = STYLES.get(proto, {"linestyle": "-", "marker": "o", "color": "black"})
        ax.errorbar(grouped["n"], grouped["mean"],
                    yerr=grouped["std"].fillna(0),
                    label=proto, capsize=4,
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    color=style["color"])
    ax.set_xlabel("Number of clients n")
    ax.set_ylabel("Aggregation time (s)")
    ax.set_title(f"Aggregation time vs n (m={m_val}, p={p_val})")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save_fig(fig, output_dir, "fig2_time_vs_n")


# ------------------------------------------------------------------
# Figure 3: Communication volume vs n
# ------------------------------------------------------------------
def fig3_comm_vs_n(df: pd.DataFrame, output_dir: str, m_val: int = 10000, p_val: float = 0.1):
    totals = agg_run_totals(df)
    sub = totals[(totals["m"] == m_val) & (np.isclose(totals["p"], p_val, atol=0.01))]
    if sub.empty:
        sub = totals[(totals["m"] == m_val)]

    fig, ax = plt.subplots(figsize=(7, 4))
    all_protocols = ["ftsa_fixed", "ftsa_adaptive", "ftsa_grouped", "secagg"]
    for proto in all_protocols:
        pdata = sub[sub["protocol"] == proto]
        if pdata.empty:
            continue
        grouped = pdata.groupby("n")["V_total"].agg(["mean", "std"]).reset_index()
        style = STYLES.get(proto, {"linestyle": "-", "marker": "o", "color": "black"})
        ax.errorbar(grouped["n"], grouped["mean"] / 1e6,
                    yerr=grouped["std"].fillna(0) / 1e6,
                    label=proto, capsize=4,
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    color=style["color"])
    ax.set_xlabel("Number of clients n")
    ax.set_ylabel("Communication volume (MB)")
    ax.set_title(f"Communication volume vs n (m={m_val}, p={p_val})")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save_fig(fig, output_dir, "fig3_comm_vs_n")


# ------------------------------------------------------------------
# Figure 4: Model validation scatter
# ------------------------------------------------------------------
def fig4_model_validation(df: pd.DataFrame, output_dir: str,
                           params_path: str = "results/cost_model_params.json",
                           P_cpu: float = 15.0, e_tx: float = 1e-7):
    import json
    if not os.path.exists(params_path):
        print(f"fig4: params not found at {params_path}, skipping.")
        return

    with open(params_path) as f:
        params = json.load(f)

    totals = agg_run_totals(df)
    measured = []
    predicted = []
    for _, row in totals.iterrows():
        from ftsa.costeval.cost_model import predict
        pred = predict(params, row["n"], row["m"], row["p"], row["t"],
                       P_cpu=P_cpu, e_tx=e_tx)
        measured.append(row["E_total"])
        predicted.append(pred["E_energy"])

    measured = np.array(measured)
    predicted = np.array(predicted)

    # MAPE
    mask = measured > 0
    mape = float(np.mean(np.abs(predicted[mask] - measured[mask]) / measured[mask])) if mask.any() else float("nan")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(measured, predicted, alpha=0.5, color="gray", s=15)
    lims = [min(measured.min(), predicted.min()), max(measured.max(), predicted.max())]
    ax.plot(lims, lims, "k--", linewidth=1, label="y=x")
    ax.set_xlabel("Measured E (J)")
    ax.set_ylabel("Predicted E (J)")
    ax.set_title(f"Model validation — MAPE={mape:.1%}")
    ax.legend()
    ax.text(0.05, 0.9, f"MAPE = {mape:.1%}", transform=ax.transAxes)
    ax.grid(True, linestyle=":", alpha=0.5)
    save_fig(fig, output_dir, "fig4_model_validation")


# ------------------------------------------------------------------
# Figure 5: Energy per round vs p
# ------------------------------------------------------------------
def fig5_energy_vs_p(df: pd.DataFrame, output_dir: str, m_val: int = 10000, n_val: int = 100):
    totals = agg_run_totals(df)
    sub = totals[(totals["m"] == m_val) & (totals["n"] == n_val)]
    if sub.empty:
        n_val = totals["n"].mode()[0] if not totals.empty else n_val
        sub = totals[(totals["m"] == m_val) & (totals["n"] == n_val)]

    fig, ax = plt.subplots(figsize=(7, 4))
    protocols_to_show = ["secagg", "ftsa_adaptive"]
    for proto in protocols_to_show:
        pdata = sub[sub["protocol"] == proto]
        if pdata.empty:
            continue
        grouped = pdata.groupby("p")["E_total"].agg(["mean", "std"]).reset_index()
        style = STYLES.get(proto, {"linestyle": "-", "marker": "o", "color": "black"})
        ax.errorbar(grouped["p"], grouped["mean"],
                    yerr=grouped["std"].fillna(0),
                    label=proto, capsize=4,
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    color=style["color"])
    ax.set_xlabel("Dropout rate p")
    ax.set_ylabel("Energy per round (J)")
    ax.set_title(f"Energy vs dropout (n={n_val}, m={m_val})")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    save_fig(fig, output_dir, "fig5_energy_vs_p")


# ------------------------------------------------------------------
# Figure 6: Sensitivity heatmap (cost over t x p)
# ------------------------------------------------------------------
def fig6_sensitivity_heatmap(df: pd.DataFrame, output_dir: str,
                              params_path: str = "results/cost_model_params.json",
                              n_val: int = 100, m_val: int = 10000,
                              P_cpu: float = 15.0, e_tx: float = 1e-7):
    import json
    from math import ceil
    from ftsa.costeval.cost_model import predict

    # Build heatmap from empirical data if available; else use model
    p_vals = sorted(df["p"].unique())
    t_vals = sorted(df["t"].unique())

    if not p_vals or not t_vals:
        print("fig6: not enough data for heatmap.")
        return

    totals = agg_run_totals(df)
    sub = totals[(totals["n"] == n_val) & (totals["m"] == m_val)]
    if sub.empty:
        # Fallback: use model
        if not os.path.exists(params_path):
            print("fig6: no data and no params, skipping.")
            return
        with open(params_path) as f:
            params = json.load(f)
        p_range = np.linspace(0.0, 0.5, 6)
        t_range = np.arange(ceil(n_val / 4), n_val + 1, max(1, n_val // 8))
        grid = np.zeros((len(t_range), len(p_range)))
        for i, t in enumerate(t_range):
            for j, p in enumerate(p_range):
                pred = predict(params, n_val, m_val, p, t, P_cpu=P_cpu, e_tx=e_tx)
                grid[i, j] = pred["E_energy"]
        p_vals = p_range
        t_vals = t_range
    else:
        grid_dict = sub.groupby(["t", "p"])["E_total"].mean().to_dict()
        grid = np.zeros((len(t_vals), len(p_vals)))
        for i, t in enumerate(t_vals):
            for j, p in enumerate(p_vals):
                grid[i, j] = grid_dict.get((t, p), np.nan)

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(grid, aspect="auto", origin="lower",
                   extent=[min(p_vals), max(p_vals), min(t_vals), max(t_vals)],
                   cmap="gray_r")
    plt.colorbar(im, ax=ax, label="Energy (J)")
    ax.set_xlabel("Dropout rate p")
    ax.set_ylabel("Threshold t")
    ax.set_title(f"Cost sensitivity: t × p (n={n_val}, m={m_val})")
    save_fig(fig, output_dir, "fig6_sensitivity_heatmap")


# ------------------------------------------------------------------
# Figure 7: Recovery success rate vs t
# ------------------------------------------------------------------
def fig7_recovery_success(df: pd.DataFrame, output_dir: str, n_val: int = 100, p_val: float = 0.3):
    from scipy.stats import binom
    from ftsa.costeval.adaptive_t import survival_probability, select_threshold

    t_range = np.arange(1, n_val + 1)
    probs = [survival_probability(n_val, p_val, int(t)) * 100 for t in t_range]

    # t_star from adaptive selection
    t_star = select_threshold(n_val, p_val, S_star=0.99, t_min=max(1, n_val // 3),
                               cost_params=None, m=10000)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_range, probs, color="black", linewidth=1.5, label="P(survivors ≥ t) %")
    ax.axvline(t_star, color="gray", linestyle="--", linewidth=1.5,
               label=f"t* = {t_star}")
    ax.axhline(99, color="dimgray", linestyle=":", linewidth=1, label="S* = 99%")
    ax.set_xlabel("Threshold t")
    ax.set_ylabel("Recovery success rate (%)")
    ax.set_title(f"Recovery success vs t (n={n_val}, p={p_val})")
    ax.legend()
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle=":", alpha=0.5)
    save_fig(fig, output_dir, "fig7_recovery_success")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Generate FTSA cost evaluation figures")
    parser.add_argument("--results", default="results/raw_metrics.csv",
                        help="Path to raw metrics CSV")
    parser.add_argument("--output", default="results/figures",
                        help="Output directory for figures")
    parser.add_argument("--params", default="results/cost_model_params.json",
                        help="Path to cost model params JSON")
    parser.add_argument("--P-cpu", type=float, default=15.0)
    parser.add_argument("--e-tx", type=float, default=1e-7)
    args = parser.parse_args()

    if not os.path.exists(args.results):
        print(f"Results file not found: {args.results}")
        return

    df = load_data(args.results)
    if df.empty:
        print("No valid data rows found.")
        return

    print(f"Loaded {len(df)} rows from {args.results}")
    os.makedirs(args.output, exist_ok=True)

    # Pick representative n and m
    n_vals = sorted(df["n"].unique())
    m_vals = sorted(df["m"].unique())
    n_mid = n_vals[len(n_vals) // 2] if len(n_vals) > 1 else n_vals[0]
    m_small = m_vals[0]

    fig1_cost_vs_p(df, args.output, m_val=m_small, n_val=n_mid)
    fig2_time_vs_n(df, args.output, m_val=m_small, p_val=0.1)
    fig3_comm_vs_n(df, args.output, m_val=m_small, p_val=0.1)
    fig4_model_validation(df, args.output, params_path=args.params,
                          P_cpu=args.P_cpu, e_tx=args.e_tx)
    fig5_energy_vs_p(df, args.output, m_val=m_small, n_val=n_mid)
    fig6_sensitivity_heatmap(df, args.output, params_path=args.params,
                             n_val=n_mid, m_val=m_small,
                             P_cpu=args.P_cpu, e_tx=args.e_tx)

    p_vals = sorted(df["p"].unique())
    p_mid = p_vals[len(p_vals) // 2] if p_vals else 0.3
    fig7_recovery_success(df, args.output, n_val=n_mid, p_val=p_mid)

    print(f"\nAll figures saved to {args.output}/")


if __name__ == "__main__":
    main()
