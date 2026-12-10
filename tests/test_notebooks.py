"""The tutorial and demo notebooks run from top to bottom without errors (slow: a few minutes)."""
import pathlib

import pytest

nbformat = pytest.importorskip("nbformat", reason="install requirements.txt to run the notebooks")
nbclient = pytest.importorskip("nbclient", reason="install requirements.txt to run the notebooks")

ROOT = pathlib.Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(ROOT.glob("tutorial/*.ipynb")) + sorted(ROOT.glob("examples/*.ipynb"))


def test_notebooks_are_found():
    assert len(NOTEBOOKS) >= 5


@pytest.mark.slow
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_runs(path):
    notebook = nbformat.read(path, as_version=4)
    client = nbclient.NotebookClient(notebook, timeout=600, kernel_name="python3",
                                     resources={"metadata": {"path": str(path.parent)}})
    client.execute()  # raises CellExecutionError, with the failing cell, on any error
