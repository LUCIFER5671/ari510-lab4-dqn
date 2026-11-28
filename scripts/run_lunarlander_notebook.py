"""Part 2 (Lunar Lander): write train_lunarlander + the run cell into notebooks/lab4.ipynb, execute them
(plus the Part 1 definition cells they need, but none of the Part 1 training cells), and save the outputs.
Also logs the run as a tuning attempt in results/lunarlander_runs.csv and saves its curve.

Usage (repo root):
  .venv/Scripts/python scripts/run_lunarlander_notebook.py --attempt 1
  .venv/Scripts/python scripts/run_lunarlander_notebook.py --attempt 2 --config '{"lr": 1e-3}'
"""
import argparse
import json
import os
import shutil
import sys
import time

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lunarlander_src import BASE_CONFIG, RUN_CELL, make_source  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(REPO_ROOT, "notebooks", "lab4.ipynb")
FUNC_ID, RUN_ID = "240fa312", "78c8b316"
DEF_IDS = ["02d258bc", "30909574", "1255a0e7"]   # imports + DQN, train_cartpole def, plot_runs (no training)


def log_attempt(attempt, config, rewards, runtime_min, notes):
    path = os.path.join(REPO_ROOT, "results", "lunarlander_runs.csv")
    r = np.asarray(rewards, dtype=float)
    m50 = pd.Series(r).rolling(50).mean()
    row = {"attempt": attempt, "where": "notebook", **dict(BASE_CONFIG, **config),
           "episodes_run": len(r), "start_avg50": round(r[:50].mean(), 1), "final_avg50": round(r[-50:].mean(), 1),
           "best_avg50": round(m50.max(), 1), "best_avg50_episode": int(m50.idxmax()),
           "runtime_min": round(runtime_min, 1), "notes": notes}
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    print("logged:", row)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attempt", type=int, required=True)
    p.add_argument("--config", default="{}", help="JSON overrides of BASE_CONFIG")
    p.add_argument("--notes", default="")
    args = p.parse_args()
    config = json.loads(args.config)

    nb = nbformat.read(NB_PATH, as_version=4)
    ids = [c.get("id") for c in nb.cells]
    assert all(i in ids for i in DEF_IDS + [FUNC_ID, RUN_ID]), "unexpected notebook layout"
    cells = {c.get("id"): c for c in nb.cells}
    cells[FUNC_ID].source = make_source(config)
    cells[RUN_ID].source = RUN_CELL
    expected = [(c.get("id"), c.source) for c in nb.cells]

    client = NotebookClient(nb, kernel_name="ari510-lab4", timeout=4 * 3600,
                            resources={"metadata": {"path": os.path.dirname(NB_PATH)}})
    t0 = time.time()
    with client.setup_kernel():
        for idx, cell in enumerate(list(nb.cells)):
            if cell.get("id") in DEF_IDS + [FUNC_ID, RUN_ID]:
                print(f"running cell {idx} ({cell.id}): {cell.source.splitlines()[0][:70]}", flush=True)
                client.execute_cell(cell, idx)
                text = "".join(o.get("text", "") for o in cell.outputs if o.get("output_type") == "stream")
                if text.strip():
                    print("   " + text.strip().replace("\n", "\n   "), flush=True)
                errors = [o for o in cell.outputs if o.get("output_type") == "error"]
                if errors:
                    raise SystemExit(f"cell {cell.id} raised {errors[0].get('ename')}: {errors[0].get('evalue')}")
    runtime_min = (time.time() - t0) / 60

    after = [(c.get("id"), c.source) for c in nb.cells]
    assert after == expected, "a cell's code changed during execution; not saving"
    nbformat.write(nb, NB_PATH)
    print("saved", NB_PATH, "| all", len(after), "cells' code verified unchanged")

    rewards = pd.read_csv(os.path.join(REPO_ROOT, "results", "lunarlander_seed0.csv")).reward.tolist()
    shutil.copy(os.path.join(REPO_ROOT, "plots", "lunarlander.png"),
                os.path.join(REPO_ROOT, "plots", f"lunarlander_attempt{args.attempt}.png"))
    log_attempt(args.attempt, config, rewards, runtime_min, args.notes)


if __name__ == "__main__":
    main()
