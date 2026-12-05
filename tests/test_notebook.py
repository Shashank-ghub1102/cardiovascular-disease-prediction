import json
from pathlib import Path


def test_notebook_is_valid_json_and_code_cells_compile():
    notebook_path = Path(__file__).resolve().parents[1] / "cardiovascular_disease_prediction.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook.get("nbformat", 0) >= 4
    code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    assert code_cells
    for index, cell in enumerate(code_cells):
        source = cell.get("source", "")
        code = "".join(source) if isinstance(source, list) else source
        compile(code, f"notebook-cell-{index}", "exec")
