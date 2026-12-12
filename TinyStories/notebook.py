"""Regenerate the classroom notebook from the # %% cells and execute it."""
from pathlib import Path
import re

import nbformat as nb
from nbclient import NotebookClient

doc = nb.v4.new_notebook()
doc.metadata.kernelspec = dict(name="python3", language="python", display_name="Python 3")
text = Path("tensor_lab.py").read_text()
for block in re.split(r"^# %%", text, flags=re.M)[1:]:
    if block.startswith(" [markdown]"):
        lines = block.splitlines()[1:]
        doc.cells.append(nb.v4.new_markdown_cell("\n".join(s.removeprefix("# ") for s in lines).strip()))
    else:
        doc.cells.append(nb.v4.new_code_cell(block.strip()))
NotebookClient(doc, timeout=180, kernel_name="python3").execute()
nb.validate(doc)
nb.write(doc,"Tensor lab.ipynb")
