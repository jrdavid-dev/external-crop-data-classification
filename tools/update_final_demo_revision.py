"""Add the sealed revision results to notebooks/SakAI_final_demo.ipynb.

The demo stays a markdown-only, offline presentation: this tool rebuilds its
"Revision analyses" cells and the primary interval table from sealed receipts and
records every number that differs from the previous notebook text. Rerunning it
replaces the cells it added before.
"""

import json
from pathlib import Path
import re

from crop_pipeline.revision import inputs, report

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/SakAI_final_demo.ipynb"
TABLE = re.compile(r"\| Parcel-level metric \|.*?\n(?=\n)", re.S)
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?")


def text(cell):
    return "".join(cell["source"])


def source(value):
    lines = value.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def numbers(cells):
    found = []
    for index, cell in enumerate(cells):
        body = re.sub(r"\(attachment:[^)]*\)|\]\([^)]*\)", "]", text(cell))
        found += [(index, value) for value in NUMBER.findall(body)]
    return found


def main():
    notebook = json.loads(NOTEBOOK.read_text())
    original = [cell for cell in notebook["cells"] if not text(cell).startswith(report.ANCHOR)]
    before = numbers(original)
    cells = [dict(cell) for cell in original]
    primary = next(i for i, cell in enumerate(cells) if "| Parcel-level metric |" in text(cell))
    updated, count = TABLE.subn(report.primary_interval_table(ROOT) + "\n", text(cells[primary]), count=1)
    if count != 1:
        raise ValueError("Primary parcel-level table not found")
    cells[primary] = {**cells[primary], "source": source(updated)}
    appendix = next(i for i, cell in enumerate(cells) if text(cell).startswith("## Technical appendix"))
    added = []
    for number, entry in enumerate(report.sections(ROOT), start=1):
        kind, body, *attachments = entry
        cell = {"cell_type": kind, "id": f"revision-analyses-{number}", "metadata": {}, "source": source(body)}
        if attachments:
            cell["attachments"] = attachments[0]
        added.append(cell)
    notebook["cells"] = cells[:appendix] + added + cells[appendix:]
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    after = numbers(cells)
    removed = [n for n in before if n not in after]
    changes = {
        "notebook": str(NOTEBOOK.relative_to(ROOT)),
        "existing_cells_changed": [i for i, (a, b) in enumerate(zip(original, cells)) if text(a) != text(b)],
        "numbers_removed_from_existing_cells": removed,
        "numbers_added_to_existing_cells": [n for n in after if n not in before],
        "revision_cells_added": len(added),
    }
    inputs.save(ROOT / inputs.REVISION / "final_demo_changes.json", changes)
    print(json.dumps(changes, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
