"""Run the same definitions readers see in the standalone notebooks."""
import json
from pathlib import Path


def definitions(relative_path):
    path = Path(__file__).resolve().parents[2] / "examples" / relative_path
    namespace = {}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code" and "definitions" in cell["metadata"].get("tags", []):
            source = "".join(cell["source"])
            exec(compile(source, str(path), "exec"), namespace)
    return namespace
