"""Execute the curve and video cells of notebooks/pong_local.ipynb (plus the setup cells they need)
and save their outputs into the notebook. The pip cell and the training cell are NOT run.

The training cell normally defines n_actions and scores_file; those are set by an unsaved helper cell instead.
Usage (repo root):  .venv/Scripts/python scripts/run_pong_notebook_outputs.py
"""
import os

import nbformat
from nbclient import NotebookClient

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(REPO_ROOT, "notebooks", "pong_local.ipynb")

RUN = {"1a25e26a": "3.1 setup", "c0493242": "3.2 network + buffer", "b50c86ae": "3.3 settings",
       "e6bf7f3b": "3.4 random agent", "b51a0566": "3.6 learning curve", "7ad5e8f7": "3.7 videos"}
SKIPPED_TRAIN_CELL = "4d00f641"
HELPER = ('n_actions = atari_env.action_space.n   # normally defined by the training cell, which is not re-run\n'
          'scores_file = os.path.join(RUN_DIR, "scores.csv")')

nb = nbformat.read(NB_PATH, as_version=4)
ids = [c.get("id") for c in nb.cells]
assert all(i in ids for i in RUN) and SKIPPED_TRAIN_CELL in ids, "unexpected notebook layout"

client = NotebookClient(nb, kernel_name="ari510-lab4", timeout=1800,
                        resources={"metadata": {"path": os.path.dirname(NB_PATH)}})
with client.setup_kernel():
    for idx, cell in enumerate(list(nb.cells)):
        if cell.get("id") == SKIPPED_TRAIN_CELL:
            # nbclient writes an executed cell back into nb.cells[index], so run the helper as a temporary
            # extra cell at the end (not in place of the training cell) and remove it afterwards.
            helper = nbformat.v4.new_code_cell(HELPER)
            nb.cells.append(helper)
            client.execute_cell(helper, len(nb.cells) - 1)
            nb.cells.pop()
            print("skipped training cell; ran helper")
        elif cell.get("id") in RUN:
            client.execute_cell(cell, idx)
            text = "".join(o.get("text", "") for o in cell.outputs if o.get("output_type") == "stream")
            print(f"ran {RUN[cell.id]}: {text.strip()[-300:]}")
        elif cell.cell_type == "code":
            print("not run:", cell.source.splitlines()[0][:60])

assert [c.get("id") for c in nb.cells] == ids, "cell list changed during execution"
assert "for step in range(start_step, TOTAL_STEPS)" in next(c for c in nb.cells if c.get("id") == SKIPPED_TRAIN_CELL).source
nbformat.write(nb, NB_PATH)
print("saved", NB_PATH)
