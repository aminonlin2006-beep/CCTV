"""Builds cctv_face_kaggle.ipynb from run.py (cells are split at lines starting with '# %%')."""
import json, re
from pathlib import Path
here = Path(__file__).parent
cells = []
for part in re.split(r"(?m)^# %%", (here / "run.py").read_text("utf-8"))[1:]:
    head, _, body = part.partition("\n")
    md = head.strip().startswith("[markdown]")
    src = body.strip()
    if md:
        src = re.sub(r"(?m)^# ?", "", src)
    c = {"cell_type": "markdown" if md else "code", "metadata": {}, "source": src.splitlines(True), "id": f"c{len(cells)}"}
    if not md:
        c |= {"execution_count": None, "outputs": []}
    cells.append(c)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(here / "cctv_face_kaggle.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), "utf-8")
