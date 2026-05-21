#!/usr/bin/env python3
# coding: utf-8
"""
sweep_runner.py

Simple sequential sweep runner for run_diskg_disentangle.py.
Saves per-run results summary to sweep_summary.csv in the output directory.

Usage: python sweep_runner.py
"""

import subprocess
import os
import csv
import itertools
import time
import argparse
import pandas as pd

# ---------------------------
# Config: edit this grid
# ---------------------------
# Parameter grid to sweep
param_grid = {
    "cl_coef": [0.1, 0.01],
    "inv_lambda": [0.001, 0.002, 0.005],
    "disen_lambda_ind": [0.001, 0.002, 0.005],
}


# base command and fixed args - change dataset / epoch / batch_size / gpu etc here
base_cmd = [
    "python", "run_diskg_disentangle.py",
    "--dataset", "mldata",
    "--use_disentanglement", "True",
    "--epoch", "20",
    "--batch_size", "1024",
    "--save", "True",
    # add other static args if needed, e.g. "--gpu_id", "0"
]

# path to outputs directory (must match run script's default or set via --out_dir)
out_dir = "./outputs"
os.makedirs(out_dir, exist_ok=True)

# path to python executable (optional)
python_exe = "python"

# timeout per run (in seconds) - optional, set None to wait indefinitely
timeout_per_run = None

# ---------------------------
# End config
# ---------------------------

def build_run_id(params):
    parts = []
    for k, v in sorted(params.items()):
        parts.append(f"{k[:4]}{str(v).replace('.','p')}")
    return "_".join(parts)

def read_log_and_get_best(csv_path):
    # return dict with best recall, ndcg, precision, epoch
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path)
    if 'recall@20' in df.columns:
        recall_col = 'recall@20'
    else:
        # fallback to 3rd column name heuristics
        if 'recall@20' not in df.columns and 'recall' in df.columns:
            recall_col = 'recall'
        else:
            recall_col = df.columns[3] if len(df.columns) > 3 else df.columns[-5]
    # try find the column that matches 'recall' ignoring case
    recall_candidates = [c for c in df.columns if 'recall' in c.lower()]
    if recall_candidates:
        recall_col = recall_candidates[0]
    # get best row
    best_idx = df[recall_col].idxmax()
    best_row = df.loc[best_idx].to_dict()
    return {
        'best_epoch': int(best_row.get('epoch', best_idx)),
        'best_recall': float(best_row.get(recall_col, best_row.get(list(best_row.keys())[3], 0.0))),
        'best_ndcg': float(best_row.get('ndcg', best_row.get('ndcg', 0.0))) if 'ndcg' in best_row else 0.0,
        'best_precision': float(best_row.get('precision', 0.0)) if 'precision' in best_row else 0.0,
        'log_path': csv_path
    }

def main():
    # build list of combos
    keys = sorted(param_grid.keys())
    combos = list(itertools.product(*(param_grid[k] for k in keys)))
    print(f"Found {len(combos)} combinations to run.")

    summary_rows = []
    for combo in combos:
        params = {k: v for k, v in zip(keys, combo)}
        run_id = build_run_id(params)
        # create command
        cmd = list(base_cmd)  # copy
        # add parameters from grid
        for k, v in params.items():
            cmd += [f"--{k}", str(v)]
        # add run_id and out_dir
        cmd += ["--run_id", run_id, "--out_dir", out_dir]
        print("Running:", " ".join(cmd))
        start_t = time.time()
        try:
            proc = subprocess.run(cmd, check=True, timeout=timeout_per_run)
        except subprocess.CalledProcessError as e:
            print("Run failed:", e)
            summary_rows.append({**params, 'status': 'failed', 'best_recall': None, 'best_ndcg': None, 'best_epoch': None, 'log_path': None})
            continue
        except subprocess.TimeoutExpired as e:
            print("Run timeout:", e)
            summary_rows.append({**params, 'status': 'timeout', 'best_recall': None, 'best_ndcg': None, 'best_epoch': None, 'log_path': None})
            continue

        elapsed = time.time() - start_t
        # read run csv
        csv_path = os.path.join(out_dir, f"{args.dataset}_{run_id}_log.csv")
        if not os.path.exists(csv_path):
            # try alternative filename
            csv_path = os.path.join(out_dir, f"{args.dataset}_{run_id}_log.csv")
        best = read_log_and_get_best(csv_path)
        if best is None:
            summary_rows.append({**params, 'status': 'nok_log', 'best_recall': None, 'best_ndcg': None, 'best_epoch': None, 'log_path': csv_path})
        else:
            summary_rows.append({**params, 'status': 'ok', 'best_recall': best['best_recall'], 'best_ndcg': best['best_ndcg'], 'best_precision': best['best_precision'], 'best_epoch': best['best_epoch'], 'log_path': best['log_path'], 'elapsed_s': elapsed})

    # write summary CSV
    summary_path = os.path.join(out_dir, "sweep_summary.csv")
    import pandas as pd
    df = pd.DataFrame(summary_rows)
    df.to_csv(summary_path, index=False)
    print("Sweep finished. Summary saved to:", summary_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="mldata")
    args, _ = parser.parse_known_args()
    main()
