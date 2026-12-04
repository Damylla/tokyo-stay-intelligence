import ast
from pathlib import Path

import nbformat
import pytest


@pytest.mark.parametrize("path", sorted(Path(__file__).resolve().parents[1].glob("*.ipynb")), ids=lambda path: path.stem)
def test_notebook_structure_and_syntax(path):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    assert notebook.cells
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"{path.name}:cell {index + 1}")
            assert not cell.outputs
