# Secure and Fault-Tolerant Secure Aggregation


## Description of the project
FTSA is a protocol to securely aggregate (sum) vectors from multiple clients. The aggregation is performed at a server which we call the aggregator.
The protocol has two main interesting properties:

- **Privacy**: It preserves the privacy of the clients since it does not leak any information about the users' vectors except their sum.

- **Fault-Tolerance**: The aggregator can compute the aggregate of the clients' vectors even if some clients drop from the protocol at any point in time. 

A detailed description and evaluation of the protocol are submitted as a technical paper to ACSAC conference. The submitted manuscript can be found @ [docs/acsac-submission.pdf](docs/acsac-submission.pdf)


## What does this repository contain?
In this repository, you can find:

- The source code of our protocol (can be found @ [ftsa/protocols](ftsa/protocols)):
    - The building blocks used to construct the protocol
    - A prototype implementation of our protocol 
    - A prototype implementation of [SecAgg](https://dl.acm.org/doi/10.1145/3133956.3133982), the state-of-the-art for fault-tolerant secure aggregation protocols.

- Documentation of the source code with a detailed description of all the classes and methods. It can be found @ [docs/html](docs/html). 

- Six Jupyter notebooks that allow the user to test our protocol (and SecAgg protocol). 
They can be found @ [ftsa/jupyter_nb](ftsa/jupyter_nb). 

- Benchmarks of both our protocol and SecAgg with different parameters. Also, a visualization of the benchmark results. 
They can be found @ [ftsa/benchmarks](ftsa/benchmarks).

- **Cost evaluation extension** — analytical-empirical resource cost model, adaptive threshold selection, agent grouping, and a full experiment driver for the research paper:
  > *"A Method for Evaluating Resource Costs of Secure Multi-Agent Interaction in Unreliable Environments"*
  
  New code lives in [ftsa/costeval](ftsa/costeval) and [ftsa/benchmarks_costeval](ftsa/benchmarks_costeval). The original protocol implementation is unchanged.


## Setup of the project
The project requires Python >= 3.8 and a Jupyter notebook client.

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows

# Install dependencies
pip install numpy pandas scipy matplotlib psutil pyyaml notebook

# Build and install the package
python setup.py build
python setup.py install
```


## Running the notebooks
Please refer to [here](ftsa/jupyter_nbs)


## Running the original benchmarks
Please refer to [here](ftsa/benchmarks)


## Running cost evaluation experiments

### Quick smoke-test (small grid, ~minutes)

```bash
python -m ftsa.benchmarks_costeval.run_experiments --config configs/fast.yaml
```

Uses `n_list: [10, 20, 50]`, `m_list: [1000, 10000]`, `repeats: 3`.

### Full experiment run (paper results, ~hours)

```bash
python -m ftsa.benchmarks_costeval.run_experiments --config configs/main.yaml
```

Uses `n_list: [50, 100, 300, 600]`, `m_list: [10000, 100000]`, `repeats: 3`.

### Generate plots from existing results

```bash
python -m ftsa.benchmarks_costeval.make_plots --results results/
```

Figures are written to `results/figures/` as `.png` (300 dpi) and `.pdf`.


## Protocol modes

| Mode | Description |
|---|---|
| `ftsa_fixed` | Original FTSA with a fixed threshold `t` — baseline |
| `ftsa_adaptive` | FTSA with `t*` chosen by the cost model given target recovery probability `S* = 0.99` |
| `ftsa_grouped` | FTSA with optimal agent grouping `g*` chosen by the cost model |
| `secagg` | SecAgg (Bonawitz et al., CCS'17) — second baseline |


## Cost model

The model predicts computation time and communication volume as a function of `(n, m, p, t)`:

```
C_comp(n,m,p,t) ≈ a0 + a1·n + a2·n² + a3·n·m + a4·(p·n)·t
V_comm(n,m,p,t) ≈ b0 + b1·n + b2·n² + b3·n·m + b4·(p·n)·t
E_energy = C_comp · P_cpu + V_comm · e_tx
```

Coefficients are fitted via linear least squares on measured data. Model accuracy (MAPE per component) is saved to `results/cost_model_mape.csv`.


## Output artifacts

All outputs are written to `results/`:

```
results/
  raw_metrics.csv                       # all measurements: one row per phase/run
  summary_table.csv                     # mean ± std per (protocol, n, m, p)
  comparison_baseline_vs_proposed.csv   # main comparison table for the paper
  cost_model_params.json
  cost_model_mape.csv
  checks.csv
  figures/
    fig1_cost_vs_p.{png,pdf}
    fig2_time_vs_n.{png,pdf}
    fig3_comm_vs_n.{png,pdf}
    fig4_model_validation.{png,pdf}
    fig5_energy_vs_p.{png,pdf}
    fig6_sensitivity_heatmap.{png,pdf}
    fig7_recovery_success.{png,pdf}
  RESULTS.md
```
