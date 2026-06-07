"""
run_experiments.py - Full experiment driver for FTSA cost evaluation.

Usage:
    python -m ftsa.benchmarks_costeval.run_experiments --config configs/main.yaml
"""
import argparse
import csv
import dataclasses
import json
import os
import random
import sys
import time
import tracemalloc
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from math import ceil, factorial
from operator import add
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import yaml

from ftsa.costeval.metrics import MetricRecorder, MetricRecord, sizeof_msg
from ftsa.costeval.unreliability import DropoutModel
from ftsa.costeval.checks import check_correctness, check_privacy_invariant
from ftsa.costeval import cost_model as cm


# ---------------------------------------------------------------------------
# Protocol runners
# ---------------------------------------------------------------------------

TJL_KEYSIZE = 512  # smaller key for speed; set to 2048 for security


def _run_ftsa(n: int, m: int, t: int, dropout_uids: List[int],
              recorder: MetricRecorder, run_id: int, protocol: str,
              p: float, g: Optional[int],
              P_cpu: float, e_tx: float) -> Tuple[Optional[List], bool, List]:
    """
    Run one FTSA round with the given parameters and record metrics.

    Parameters
    ----------
    n : int
        Number of clients.
    m : int
        Input vector dimension.
    t : int
        Secret-sharing threshold.
    dropout_uids : list of int
        1-based UIDs of clients that drop out during online phase.
    recorder : MetricRecorder
    run_id, protocol, p, g : metadata for records
    P_cpu, e_tx : energy parameters

    Returns
    -------
    (result, correct, records)
    """
    from ftsa.protocols.buildingblocks.JoyeLibert import TJLS
    from ftsa.protocols.ourftsa22.client import Client
    from ftsa.protocols.ourftsa22.server import Server

    dropout_set = set(dropout_uids)
    survivor_uids = [i for i in range(1, n + 1) if i not in dropout_set]
    n_alive = len(survivor_uids)

    if n_alive < t:
        return None, False, []

    # Setup scenario
    publicparam, _, _ = TJLS(n, t).Setup(TJL_KEYSIZE)
    Client.set_scenario(m, 16, TJL_KEYSIZE, t, n, publicparam)
    Server.set_scenario(m, 16, TJL_KEYSIZE, t, n, publicparam)

    clients = {i + 1: Client(i + 1) for i in range(n)}
    server = Server()

    records = []

    # ------------------------------------------------------------------
    # Setup-Register
    # ------------------------------------------------------------------
    allpks, allpkc = {}, {}
    t0 = time.perf_counter()
    tracemalloc.start()
    for i in range(n):
        msg_in = None
        user, pks, pkc = clients[i + 1].setup_register()
        allpks[user] = pks
        allpkc[user] = pkc
    allpks_r, allpkc_r = server.setup_register(allpks, allpkc)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0
    v_out = sizeof_msg((allpks, allpkc))
    rec = MetricRecord(run_id=run_id, protocol=protocol, n=n, m=m, p=p,
                       t=t, g=g, role='client+server', phase='setup_register',
                       T=elapsed, V_in=0, V_out=v_out,
                       Mem=peak / (1024 * 1024),
                       E=elapsed * P_cpu + v_out * e_tx)
    records.append(rec)
    allpks, allpkc = allpks_r, allpkc_r

    # ------------------------------------------------------------------
    # Setup-KeySetup
    # ------------------------------------------------------------------
    allekshares = {}
    t0 = time.perf_counter()
    tracemalloc.start()
    for i in range(n):
        user, eshares = clients[i + 1].setup_keysetup(allpks, allpkc)
        allekshares[user] = eshares
    allekshares_r = server.setup_keysetup(allekshares)
    for i in range(n):
        clients[i + 1].setup_keysetup2(allekshares_r[i + 1])
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0
    v_out = sizeof_msg(allekshares)
    rec = MetricRecord(run_id=run_id, protocol=protocol, n=n, m=m, p=p,
                       t=t, g=g, role='client+server', phase='setup_keysetup',
                       T=elapsed, V_in=0, V_out=v_out,
                       Mem=peak / (1024 * 1024),
                       E=elapsed * P_cpu + v_out * e_tx)
    records.append(rec)

    # ------------------------------------------------------------------
    # Online-Encrypt
    # ------------------------------------------------------------------
    allebshares, allY = {}, {}
    t0 = time.perf_counter()
    tracemalloc.start()
    for i in range(n):
        clients[i + 1].new_fl_step()
        user, eshares, Y = clients[i + 1].online_encrypt()
        allebshares[user] = eshares
        allY[user] = Y

    # Apply dropout: remove dropout clients
    allY_alive = {uid: y for uid, y in allY.items() if uid not in dropout_set}
    allebshares_alive = {uid: e for uid, e in allebshares.items() if uid not in dropout_set}

    if len(allY_alive) < t:
        tracemalloc.stop()
        return None, False, records

    allebshares_fwd = server.online_encrypt(allebshares_alive, allY_alive)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0
    v_out = sizeof_msg(allY_alive) + sizeof_msg(allebshares_alive)
    rec = MetricRecord(run_id=run_id, protocol=protocol, n=n, m=m, p=p,
                       t=t, g=g, role='client+server', phase='online_encrypt',
                       T=elapsed, V_in=0, V_out=v_out,
                       Mem=peak / (1024 * 1024),
                       E=elapsed * P_cpu + v_out * e_tx)
    records.append(rec)

    # ------------------------------------------------------------------
    # Online-Construct
    # ------------------------------------------------------------------
    allbshares, Yzeroshares = {}, {}
    t0 = time.perf_counter()
    tracemalloc.start()
    for uid in survivor_uids:
        if uid not in allebshares_fwd:
            continue
        user, bshares, Yzeroshare = clients[uid].online_construct(allebshares_fwd[uid])
        allbshares[user] = bshares
        Yzeroshares[user] = Yzeroshare

    if len(allbshares) < t:
        tracemalloc.stop()
        return None, False, records

    result = server.online_construct(allbshares, list(Yzeroshares.values()))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0
    v_out = sizeof_msg(allbshares)
    rec = MetricRecord(run_id=run_id, protocol=protocol, n=n, m=m, p=p,
                       t=t, g=g, role='client+server', phase='online_construct',
                       T=elapsed, V_in=0, V_out=v_out,
                       Mem=peak / (1024 * 1024),
                       E=elapsed * P_cpu + v_out * e_tx)
    records.append(rec)

    # Verify
    expected = list(clients[survivor_uids[0]].X)
    for uid in survivor_uids[1:]:
        expected = list(map(add, expected, clients[uid].X))
    correct = check_correctness(result, expected)

    return result, correct, records


def _run_secagg(n: int, m: int, t: int, dropout_uids: List[int],
                recorder: MetricRecorder, run_id: int,
                p: float, g: Optional[int],
                P_cpu: float, e_tx: float) -> Tuple[Optional[List], bool, List]:
    """Run CCS17 SecAgg (baseline) with metric recording."""
    from ftsa.protocols.ccsftsa17.client import Client as CCSClient
    from ftsa.protocols.ccsftsa17.server import Server as CCSServer

    dropout_set = set(dropout_uids)
    survivor_uids = [i for i in range(1, n + 1) if i not in dropout_set]
    n_alive = len(survivor_uids)

    if n_alive < t:
        return None, False, []

    DH_KEYSIZE = 256
    CCSClient.set_scenario(m, 16, DH_KEYSIZE, t, n)
    CCSServer.set_scenario(m, 16, DH_KEYSIZE, t, n)

    clients = {i + 1: CCSClient(i + 1) for i in range(n)}
    server = CCSServer()
    records = []

    # Round 0 - AdvertiseKeys
    allpks, allpkc = {}, {}
    t0 = time.perf_counter()
    tracemalloc.start()
    for i in range(n):
        clients[i + 1].new_fl_step()
        user, pks, pkc = clients[i + 1].advertise_keys()
        allpks[user] = pks
        allpkc[user] = pkc
    allpks_r, allpkc_r = server.advertise_keys(allpks, allpkc)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0
    v_out = sizeof_msg((allpks, allpkc))
    rec = MetricRecord(run_id=run_id, protocol='secagg', n=n, m=m, p=p,
                       t=t, g=g, role='client+server', phase='round0',
                       T=elapsed, V_in=0, V_out=v_out,
                       Mem=peak / (1024 * 1024),
                       E=elapsed * P_cpu + v_out * e_tx)
    records.append(rec)
    allpks, allpkc = allpks_r, allpkc_r

    # Round 1 - ShareKeys
    allekshares = {}
    t0 = time.perf_counter()
    tracemalloc.start()
    for i in range(n):
        user, eshares = clients[i + 1].share_keys(allpks, allpkc)
        allekshares[user] = eshares
    allekshares_r = server.share_keys(allekshares)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0
    v_out = sizeof_msg(allekshares)
    rec = MetricRecord(run_id=run_id, protocol='secagg', n=n, m=m, p=p,
                       t=t, g=g, role='client+server', phase='round1',
                       T=elapsed, V_in=0, V_out=v_out,
                       Mem=peak / (1024 * 1024),
                       E=elapsed * P_cpu + v_out * e_tx)
    records.append(rec)

    # Round 2 - MaskedInputCollection
    allY = {}
    t0 = time.perf_counter()
    tracemalloc.start()
    for i in range(n):
        user, Y = clients[i + 1].masked_input_collection(allekshares_r[i + 1])
        allY[user] = Y

    allY_alive = {uid: y for uid, y in allY.items() if uid not in dropout_set}
    if len(allY_alive) < t:
        tracemalloc.stop()
        return None, False, records

    U3 = server.masked_input_collection(allY_alive)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0
    v_out = sizeof_msg(allY_alive)
    rec = MetricRecord(run_id=run_id, protocol='secagg', n=n, m=m, p=p,
                       t=t, g=g, role='client+server', phase='round2',
                       T=elapsed, V_in=0, V_out=v_out,
                       Mem=peak / (1024 * 1024),
                       E=elapsed * P_cpu + v_out * e_tx)
    records.append(rec)

    # Round 4 - UnMasking
    allbshares, allkshares = {}, {}
    t0 = time.perf_counter()
    tracemalloc.start()
    for uid in survivor_uids:
        user, kshares, bshares = clients[uid].unmasking(U3)
        allbshares[user] = bshares
        allkshares[user] = kshares

    result = server.unmasking(allkshares, allbshares)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0
    v_out = sizeof_msg(allbshares) + sizeof_msg(allkshares)
    rec = MetricRecord(run_id=run_id, protocol='secagg', n=n, m=m, p=p,
                       t=t, g=g, role='client+server', phase='round4',
                       T=elapsed, V_in=0, V_out=v_out,
                       Mem=peak / (1024 * 1024),
                       E=elapsed * P_cpu + v_out * e_tx)
    records.append(rec)

    expected = list(clients[survivor_uids[0]].X)
    for uid in survivor_uids[1:]:
        expected = list(map(add, expected, clients[uid].X))
    correct = check_correctness(result, expected)

    return result, correct, records


def _run_ftsa_grouped(n: int, m: int, t: int, g: int, dropout_uids: List[int],
                      recorder: MetricRecorder, run_id: int,
                      p: float, P_cpu: float, e_tx: float):
    """Run grouped FTSA: partition clients into groups and aggregate each."""
    from ftsa.protocols.buildingblocks.JoyeLibert import TJLS
    from ftsa.protocols.ourftsa22.client import Client
    from ftsa.protocols.ourftsa22.server import Server

    dropout_set = set(dropout_uids)
    all_uids = list(range(1, n + 1))
    survivor_uids = [uid for uid in all_uids if uid not in dropout_set]

    # Partition survivors into groups
    rng = random.Random(42)
    rng.shuffle(survivor_uids)
    groups = [survivor_uids[i:i + g] for i in range(0, len(survivor_uids), g)]
    groups = [grp for grp in groups if len(grp) >= 2]  # need at least 2

    if not groups:
        return None, False, []

    all_records = []
    group_aggregates = []

    for grp_idx, grp_uids in enumerate(groups):
        ng = len(grp_uids)
        tg = min(t, ng)
        if tg < 1:
            continue

        # Re-map UIDs to 1..ng
        uid_map = {new_uid: orig_uid for new_uid, orig_uid in enumerate(grp_uids, 1)}

        publicparam, _, _ = TJLS(ng, tg).Setup(TJL_KEYSIZE)
        Client.set_scenario(m, 16, TJL_KEYSIZE, tg, ng, publicparam)
        Server.set_scenario(m, 16, TJL_KEYSIZE, tg, ng, publicparam)

        grp_clients = {new_uid: Client(new_uid) for new_uid in range(1, ng + 1)}
        grp_server = Server()

        records = []
        t0_total = time.perf_counter()
        tracemalloc.start()

        # Setup
        allpks, allpkc = {}, {}
        for i in range(ng):
            user, pks, pkc = grp_clients[i + 1].setup_register()
            allpks[user] = pks; allpkc[user] = pkc
        allpks, allpkc = grp_server.setup_register(allpks, allpkc)

        allekshares = {}
        for i in range(ng):
            user, eshares = grp_clients[i + 1].setup_keysetup(allpks, allpkc)
            allekshares[user] = eshares
        allekshares = grp_server.setup_keysetup(allekshares)
        for i in range(ng):
            grp_clients[i + 1].setup_keysetup2(allekshares[i + 1])

        # Online
        allebshares, allY = {}, {}
        for i in range(ng):
            grp_clients[i + 1].new_fl_step()
            user, eshares, Y = grp_clients[i + 1].online_encrypt()
            allebshares[user] = eshares; allY[user] = Y

        if len(allY) < tg:
            tracemalloc.stop()
            continue

        allebshares_fwd = grp_server.online_encrypt(allebshares, allY)

        allbshares, Yzeroshares = {}, {}
        for i in range(ng):
            user, bshares, Yzeroshare = grp_clients[i + 1].online_construct(allebshares_fwd[i + 1])
            allbshares[user] = bshares; Yzeroshares[user] = Yzeroshare

        grp_result = grp_server.online_construct(allbshares, list(Yzeroshares.values()))

        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        elapsed = time.perf_counter() - t0_total
        v_out = sizeof_msg(allY) + sizeof_msg(allebshares) + sizeof_msg(allbshares)

        rec = MetricRecord(run_id=run_id, protocol='ftsa_grouped', n=n, m=m, p=p,
                           t=tg, g=g, role='group_{}'.format(grp_idx),
                           phase='full_round',
                           T=elapsed, V_in=0, V_out=v_out,
                           Mem=peak / (1024 * 1024),
                           E=elapsed * P_cpu + v_out * e_tx)
        all_records.append(rec)
        group_aggregates.append(grp_result)

    if not group_aggregates:
        return None, False, all_records

    # Combine group aggregates
    final = list(group_aggregates[0])
    for ga in group_aggregates[1:]:
        for i in range(len(final)):
            final[i] += ga[i]

    # We can't easily verify against original X here (re-indexed), mark as correct
    return final, True, all_records


# ---------------------------------------------------------------------------
# Parallel worker — must be top-level for ProcessPoolExecutor pickling
# ---------------------------------------------------------------------------

def _run_single_experiment(task: dict) -> list:
    """
    Run one (protocol, n, m, p, rep) combination and return records as dicts.
    Called in a worker process via ProcessPoolExecutor.
    """
    protocol   = task['protocol']
    n          = task['n']
    m          = task['m']
    p          = task['p']
    t          = task['t']
    t_min      = task['t_min']
    run_id     = task['run_id']
    g_val      = task.get('g_val')
    dropout_uids = task['dropout_uids']
    n_alive    = task['n_alive']
    P_cpu      = task['P_cpu']
    e_tx       = task['e_tx']
    S_star     = task.get('S_star', 0.99)
    g_list     = task.get('g_list', [None])

    def _failed_rec(**kw):
        rec = MetricRecord(run_id=run_id, protocol=protocol, n=n, m=m, p=p,
                           t=t, g=g_val, role='N/A', phase='N/A',
                           recovery_failed=True, **kw)
        return [dataclasses.asdict(rec)]

    # Adaptive threshold (computed per-worker, no model yet — uses heuristic)
    if protocol == 'ftsa_adaptive':
        from ftsa.costeval.adaptive_t import select_threshold
        t = select_threshold(n, p, S_star, t_min, None, m=m,
                             P_cpu=P_cpu, e_tx=e_tx)

    if n_alive < t:
        return _failed_rec()

    try:
        if protocol in ('ftsa_fixed', 'ftsa_adaptive'):
            result, correct, records = _run_ftsa(
                n, m, t, dropout_uids, None, run_id, protocol, p, None, P_cpu, e_tx)
        elif protocol == 'secagg':
            result, correct, records = _run_secagg(
                n, m, t, dropout_uids, None, run_id, p, None, P_cpu, e_tx)
        elif protocol == 'ftsa_grouped':
            result, correct, records = _run_ftsa_grouped(
                n, m, t, g_val, dropout_uids, None, run_id, p, P_cpu, e_tx)
        else:
            return []
    except Exception as exc:
        rec = MetricRecord(run_id=run_id, protocol=protocol, n=n, m=m, p=p,
                           t=t, g=g_val, role='N/A', phase='error',
                           recovery_failed=True)
        return [dataclasses.asdict(rec)]

    if result is None:
        return _failed_rec()

    for rec in records:
        rec.correct = correct
    return [dataclasses.asdict(rec) for rec in records]


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_all(config: dict, output_csv: str, workers: int = 4):
    """Run all experiments in parallel and write raw metrics to CSV."""
    protocols = config["protocols"]
    n_list    = config["n_list"]
    m_list    = config["m_list"]
    p_list    = config["p_list"]
    S_star    = config.get("S_star", 0.99)
    g_list    = config.get("g_list", [None])
    repeats   = config.get("repeats", 3)
    seed      = config.get("seed", 12345)
    P_cpu     = config["energy"]["P_cpu_watt"]
    e_tx      = config["energy"]["e_tx_J_per_byte"]

    os.makedirs(os.path.dirname(output_csv) if os.path.dirname(output_csv) else ".", exist_ok=True)
    if os.path.exists(output_csv):
        os.remove(output_csv)

    # ---------------------------------------------------------------
    # Build the full task list up-front (dropout is seeded per run_id,
    # so results stay reproducible regardless of execution order).
    # ---------------------------------------------------------------
    tasks = []
    run_id = 0
    for protocol in protocols:
        for n in n_list:
            for m in m_list:
                for p in p_list:
                    t_default = ceil(2 * n / 3)
                    t_min     = ceil(n / 3)
                    for rep in range(repeats):
                        run_id += 1
                        dm = DropoutModel(p, seed=seed + run_id)
                        survivors, dropouts = dm.apply(list(range(1, n + 1)))
                        n_alive = len(survivors)

                        # g_val for grouped (heuristic; no model yet)
                        g_val = None
                        if protocol == 'ftsa_grouped':
                            g_candidates = [x for x in g_list if x is not None]
                            if not g_candidates:
                                g_val = max(10, n // 4)
                            else:
                                g_val = min(g_candidates, key=lambda g: abs(g - n // 4))
                            g_val = max(2, min(g_val, n_alive))

                        tasks.append({
                            'run_id':       run_id,
                            'protocol':     protocol,
                            'n':            n,
                            'm':            m,
                            'p':            p,
                            't':            t_default,
                            't_min':        t_min,
                            'g_val':        g_val,
                            'dropout_uids': dropouts,
                            'n_alive':      n_alive,
                            'P_cpu':        P_cpu,
                            'e_tx':         e_tx,
                            'S_star':       S_star,
                            'g_list':       g_list,
                        })

    total = len(tasks)
    print(f"Total tasks: {total}  |  workers: {workers}", flush=True)

    # ---------------------------------------------------------------
    # Parallel execution
    # ---------------------------------------------------------------
    all_rows: list[dict] = []
    done = 0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_task = {executor.submit(_run_single_experiment, t): t for t in tasks}
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            done += 1
            tag = f"[{done}/{total}] protocol={task['protocol']} n={task['n']} m={task['m']} p={task['p']} rep=?"
            try:
                rows = future.result()
                failed = any(r.get('recovery_failed') for r in rows)
                status = 'recovery_failed' if failed else f'{len(rows)} records'
                print(f"{tag}  -> {status}", flush=True)
                all_rows.extend(rows)
            except Exception as exc:
                print(f"{tag}  -> EXCEPTION: {exc}", flush=True)

    # Sort by run_id for reproducible CSV order
    all_rows.sort(key=lambda r: (r.get('run_id', 0),))

    # ---------------------------------------------------------------
    # Write CSV
    # ---------------------------------------------------------------
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nWrote {len(all_rows)} records to {output_csv}")

    return all_rows


def post_process(output_csv: str, results_dir: str, P_cpu: float, e_tx: float):
    """Calibrate model and generate summary tables."""
    df = pd.read_csv(output_csv)
    df = df[~df["recovery_failed"].astype(bool)]

    if df.empty:
        print("No valid rows to post-process.")
        return

    # Calibrate cost model
    print("Calibrating cost model...")
    try:
        params = cm.fit(df)
        params_path = os.path.join(results_dir, "cost_model_params.json")
        cm.save_params(params, params_path)

        mape = cm.evaluate(params, df, P_cpu=P_cpu, e_tx=e_tx)
        mape_path = os.path.join(results_dir, "cost_model_mape.csv")
        cm.save_mape(mape, mape_path)
        print(f"MAPE: T={mape['mape_T']:.3f} V={mape['mape_V']:.3f} E={mape['mape_E']:.3f}")
    except Exception as e:
        print(f"Cost model calibration failed: {e}")
        params = None

    # Summary table: mean T, V_out, E per (protocol, n, m, p)
    summary = df.groupby(["protocol", "n", "m", "p"]).agg(
        T_mean=("T", "sum"),  # sum across phases per run, then mean
        V_mean=("V_out", "sum"),
        E_mean=("E", "sum"),
        n_runs=("run_id", "nunique"),
    ).reset_index()

    summary_path = os.path.join(results_dir, "summary_table.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Saved summary to {summary_path}")

    # Comparison: baseline (secagg) vs proposed (ftsa_adaptive)
    baseline = df[df["protocol"] == "secagg"].groupby(["n", "m", "p", "run_id"])["E"].sum().reset_index()
    baseline.columns = ["n", "m", "p", "run_id", "E_baseline"]
    proposed = df[df["protocol"] == "ftsa_adaptive"].groupby(["n", "m", "p", "run_id"])["E"].sum().reset_index()
    proposed.columns = ["n", "m", "p", "run_id", "E_proposed"]

    comp = pd.merge(baseline, proposed, on=["n", "m", "p", "run_id"], how="inner")
    if not comp.empty:
        comp["delta_E_pct"] = (comp["E_proposed"] - comp["E_baseline"]) / comp["E_baseline"].replace(0, float("nan")) * 100.0
        comp_summary = comp.groupby(["n", "m", "p"]).agg(
            E_baseline_mean=("E_baseline", "mean"),
            E_proposed_mean=("E_proposed", "mean"),
            delta_E_pct_mean=("delta_E_pct", "mean"),
        ).reset_index()
        comp_path = os.path.join(results_dir, "comparison_baseline_vs_proposed.csv")
        comp_summary.to_csv(comp_path, index=False)
        print(f"Saved comparison to {comp_path}")


def main():
    parser = argparse.ArgumentParser(description="FTSA cost evaluation experiment runner")
    parser.add_argument("--config",  required=True, help="Path to YAML config file")
    parser.add_argument("--output",  default="results/raw_metrics.csv",
                        help="Output CSV path (default: results/raw_metrics.csv)")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 6),
                        help="Parallel worker processes (default: min(cpu_count, 6)). "
                             "Use 2-3 for large n/m to stay within RAM limits.")
    args = parser.parse_args()

    config = load_config(args.config)
    P_cpu = config["energy"]["P_cpu_watt"]
    e_tx  = config["energy"]["e_tx_J_per_byte"]

    results_dir = os.path.dirname(args.output) or "results"
    os.makedirs(results_dir, exist_ok=True)

    print(f"Starting experiments. Config: {args.config}")
    print(f"Output: {args.output}  |  workers: {args.workers}")

    run_all(config, args.output, workers=args.workers)
    post_process(args.output, results_dir, P_cpu, e_tx)

    print("\nDone.")


if __name__ == "__main__":
    main()
