# Reproduction Guide

## Prerequisites

- Python 3.9+
- git

## Step 1: Clone and enter the repository

```bash
cd "/Users/macbookair/Desktop/НИР/Метод оценки ресурсных издержек защищённого межагентного взаимодействия в ненадёжных средах/experiment"
git clone https://github.com/MohamadMansouri/fault-tolerant-secure-agg.git
cd fault-tolerant-secure-agg
```

## Step 2: Create and activate virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## Step 3: Install dependencies

```bash
pip install gmpy2 ecdsa pycryptodome numpy pandas matplotlib scipy psutil notebook pyyaml
```

## Step 4: Smoke test (verify protocols work)

```bash
python3 -c "
from math import ceil
from ftsa.protocols.buildingblocks.JoyeLibert import TJLS
from ftsa.protocols.ourftsa22.client import Client
from ftsa.protocols.ourftsa22.server import Server
from operator import add

n = 10; m = 100; keysize = 512; t = ceil(2*n/3)
publicparam, _, _ = TJLS(n, t).Setup(keysize)
Client.set_scenario(m, 16, keysize, t, n, publicparam)
Server.set_scenario(m, 16, keysize, t, n, publicparam)
clients = {i+1: Client(i+1) for i in range(n)}
server = Server()

allpks, allpkc = {}, {}
for i in range(n):
    u, pks, pkc = clients[i+1].setup_register()
    allpks[u] = pks; allpkc[u] = pkc
allpks, allpkc = server.setup_register(allpks, allpkc)

allekshares = {}
for i in range(n):
    u, eshares = clients[i+1].setup_keysetup(allpks, allpkc)
    allekshares[u] = eshares
allekshares = server.setup_keysetup(allekshares)
for i in range(n):
    clients[i+1].setup_keysetup2(allekshares[i+1])

allebshares, allY = {}, {}
for i in range(n):
    clients[i+1].new_fl_step()
    u, eshares, Y = clients[i+1].online_encrypt()
    allebshares[u] = eshares; allY[u] = Y
allebshares = server.online_encrypt(allebshares, allY)

allbshares, Yzeroshares = {}, {}
for i in range(n):
    u, bshares, Yzeroshare = clients[i+1].online_construct(allebshares[i+1])
    allbshares[u] = bshares; Yzeroshares[u] = Yzeroshare

sumX = server.online_construct(allbshares, Yzeroshares.values())
expected = clients[1].X
for i in range(1,n):
    expected = list(map(add, expected, clients[i+1].X))
print('FTSA smoke test PASSED:', sumX == expected)
"
```

Expected output: `FTSA smoke test PASSED: True`

## Step 5: Create output directories

```bash
mkdir -p results/figures
```

## Step 6a: Run fast experiments (n=[10,20,50], recommended for quick results, ~10-15 min)

```bash
python -m ftsa.benchmarks_costeval.run_experiments \
    --config configs/fast.yaml \
    --output results/raw_metrics.csv
```

## Step 6b: Run full experiments (n=[50,100,300,600], very slow, ~hours)

```bash
python -m ftsa.benchmarks_costeval.run_experiments \
    --config configs/main.yaml \
    --output results/raw_metrics.csv
```

Note: The full config uses keysize=512 bits (set TJL_KEYSIZE=2048 in run_experiments.py 
for production security, but runtime will be much longer).

## Step 7: Generate figures

```bash
python -m ftsa.benchmarks_costeval.make_plots \
    --results results/raw_metrics.csv \
    --output results/figures \
    --params results/cost_model_params.json
```

## Step 8: View results

```bash
cat results/RESULTS.md
cat results/cost_model_mape.csv
cat results/summary_table.csv
ls results/figures/
```

## File Structure

```
fault-tolerant-secure-agg/
├── configs/
│   ├── main.yaml          # Full experiment config
│   └── fast.yaml          # Reduced config for quick testing
├── ftsa/
│   ├── costeval/
│   │   ├── __init__.py
│   │   ├── metrics.py        # MetricRecorder, sizeof_msg
│   │   ├── unreliability.py  # DropoutModel
│   │   ├── cost_model.py     # Analytical-empirical cost model
│   │   ├── adaptive_t.py     # Adaptive threshold selection
│   │   ├── grouping.py       # GroupedFTSA orchestration
│   │   └── checks.py         # Correctness and invariant checks
│   ├── benchmarks_costeval/
│   │   ├── __init__.py
│   │   ├── run_experiments.py  # Main experiment driver
│   │   └── make_plots.py       # Figure generation
│   └── protocols/              # Existing crypto (do NOT modify)
│       ├── ourftsa22/
│       ├── ccsftsa17/
│       └── buildingblocks/
├── results/
│   ├── raw_metrics.csv
│   ├── summary_table.csv
│   ├── comparison_baseline_vs_proposed.csv
│   ├── cost_model_params.json
│   ├── cost_model_mape.csv
│   ├── RESULTS.md
│   └── figures/
│       ├── fig1_cost_vs_p.{png,pdf}
│       ├── fig2_time_vs_n.{png,pdf}
│       ├── fig3_comm_vs_n.{png,pdf}
│       ├── fig4_model_validation.{png,pdf}
│       ├── fig5_energy_vs_p.{png,pdf}
│       ├── fig6_sensitivity_heatmap.{png,pdf}
│       └── fig7_recovery_success.{png,pdf}
└── docs/
    └── REPRO.md
```

## Notes on Reproducibility

- All experiments use a fixed seed (`seed: 12345`) for reproducible dropout simulation.
- The TJL key setup involves randomness from `random.SystemRandom()` which cannot be 
  fully seeded; exact timing numbers will vary between runs, but statistical trends are stable.
- Results are written atomically as a single CSV after all runs complete.
- The fast config produces results representative of the full config trends but at smaller n.
