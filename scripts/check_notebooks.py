"""Run every archived notebook in a separate IPython process, without saving output."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
TUTORIALS = (
    EXAMPLES / "predictors" / "predicting_a_sequence.ipynb",
    EXAMPLES / "tutorials" / "online-control.ipynb",
    EXAMPLES / "tutorials" / "controller-verification.ipynb",
    EXAMPLES / "agents" / "spectral_filtering.ipynb",
    EXAMPLES / "agents" / "online_spectral_control.ipynb",
    EXAMPLES / "agents" / "double_spectral_control.ipynb",
)


def execute(path):
    if path.resolve() in TUTORIALS:
        # Guard against hidden dependencies in the standalone tutorials.
        for name in ("deluca", "gym", "gymnasium", "jax", "jaxlib"):
            sys.modules[name] = None

    import nbformat
    from IPython.core.interactiveshell import InteractiveShell

    shell = InteractiveShell.instance()
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            print(f"{path.name} cell {index}", flush=True)
            shell.run_cell(cell.source, store_history=True).raise_error()


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] != "--tutorials":
        execute(Path(sys.argv[1]))
    else:
        paths = TUTORIALS if "--tutorials" in sys.argv else sorted(
            p for p in EXAMPLES.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts
        )
        if not paths:
            raise SystemExit("No notebooks found")
        for path in paths:
            with TemporaryDirectory() as empty:
                cwd = empty if path in TUTORIALS else path.parent
                subprocess.run([sys.executable, __file__, str(path)], cwd=cwd, timeout=600,
                               env={**os.environ, "MPLBACKEND": "Agg"}, check=True)
        print(f"Passed {len(paths)} notebooks")
