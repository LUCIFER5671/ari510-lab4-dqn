"""Part 1 (CartPole): fill in and execute the Part 1 cells of notebooks/lab4.ipynb, saving outputs.

Cell changes (train_cartpole itself is untouched):
  * seed-0 cell: videos go to ../videos/cartpole_* (the kernel runs in notebooks/)
  * "Your second run here" cell: seed 1, then both seeds plotted together with plot_runs, saved to plots/
  * a new cell right after it: per-episode rewards saved to results/cartpole_seed{0,1}.csv
Only Part 1 cells are executed (not the pip cell, Part 2 or Part 3). Before saving, every cell's
source is checked against what it should be, so no cell's code can be silently overwritten.

Usage (repo root):  .venv/Scripts/python scripts/run_cartpole_notebook.py
"""
import os

import nbformat
from nbclient import NotebookClient

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(REPO_ROOT, "notebooks", "lab4.ipynb")

SEED0_ID, SECOND_ID, SAVE_ID = "b4457cff", "ce52883c", "cp-save-results"
SEED0_SRC = '''results = {}
results["seed 0"] = [train_cartpole(seed=0, video_prefix="../videos/cartpole")]   # videos saved in the repo's videos/ folder
plot_runs(results)'''
SECOND_SRC = '''# Second run: same settings, different seed (no videos)
results["seed 1"] = [train_cartpole(seed=1)]

# Both seeds together (plot_runs draws on the current figure, so keep a handle to save it)
fig = plt.figure(figsize=(9, 5))
plot_runs(results, title="CartPole DQN: seed 0 vs seed 1")
fig.savefig("../plots/cartpole_seeds.png", dpi=150, bbox_inches="tight")'''
SAVE_SRC = '''# Save each seed's per-episode rewards for the report
import pandas as pd
for label, runs in results.items():
    path = f"../results/cartpole_{label.replace(' ', '')}.csv"   # cartpole_seed0.csv, cartpole_seed1.csv
    pd.DataFrame({"episode": range(len(runs[0])), "reward": runs[0]}).to_csv(path, index=False)
    r = runs[0]
    print(f"{label}: saved {path} ({len(r)} episodes, last-50 average {sum(r[-50:]) / 50:.1f})")'''

RUN = ["02d258bc", "30909574", "1255a0e7", SEED0_ID, SECOND_ID, SAVE_ID]

nb = nbformat.read(NB_PATH, as_version=4)
ids = [c.get("id") for c in nb.cells]
assert SEED0_ID in ids and SECOND_ID in ids, "unexpected notebook layout"

# Apply the cell changes (idempotent)
cells = {c.get("id"): c for c in nb.cells}
cells[SEED0_ID].source = SEED0_SRC
cells[SECOND_ID].source = SECOND_SRC
if SAVE_ID not in cells:
    save = nbformat.v4.new_code_cell(SAVE_SRC)
    save.id = SAVE_ID
    nb.cells.insert(ids.index(SECOND_ID) + 1, save)
else:
    cells[SAVE_ID].source = SAVE_SRC

expected = [(c.get("id"), c.source) for c in nb.cells]   # what every cell must still say after running
os.makedirs(os.path.join(REPO_ROOT, "videos"), exist_ok=True)
os.makedirs(os.path.join(REPO_ROOT, "plots"), exist_ok=True)

client = NotebookClient(nb, kernel_name="ari510-lab4", timeout=3600,
                        resources={"metadata": {"path": os.path.dirname(NB_PATH)}})
with client.setup_kernel():
    for idx, cell in enumerate(list(nb.cells)):
        if cell.get("id") in RUN:
            print(f"running cell {idx} ({cell.id}): {cell.source.splitlines()[0][:60]}", flush=True)
            client.execute_cell(cell, idx)
            text = "".join(o.get("text", "") for o in cell.outputs if o.get("output_type") == "stream")
            errors = [o for o in cell.outputs if o.get("output_type") == "error"]
            if text.strip():
                print("   " + text.strip().replace("\n", "\n   "), flush=True)
            if errors:
                raise SystemExit(f"cell {cell.id} raised {errors[0].get('ename')}: {errors[0].get('evalue')}")

after = [(c.get("id"), c.source) for c in nb.cells]
assert after == expected, "a cell's code changed during execution; not saving"
nbformat.write(nb, NB_PATH)
print("saved", NB_PATH, "| all", len(after), "cells' code verified unchanged")
