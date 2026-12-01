#!/usr/bin/env python3
"""Generate the public examples' notebooks from their scripts and execute them.

The notebooks are committed with their outputs, so readers see the figures and
printed results on GitHub and in Colab before running anything. Run this tool
after changing an example: it rebuilds each notebook from its script and
executes those whose code changed or that have no outputs yet. Pass
``--execute-all`` to rerun every notebook, for example after a library change.

``--check`` compares only the code and text cells, so it needs no execution. It
also fails if a notebook was saved without its outputs.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from textwrap import dedent
from typing import Any

from example_metadata import (
    EXAMPLE_REVISION,
    GITHUB_REPO,
    colab_url,
    example_info_from_text,
)

PUBLIC_EXAMPLES_ROOT = Path("examples")
INSTALL_MARKER = "Install beamax for Google Colab"


def banner_md(
    rel_nb: str,
    title: str,
    description: str,
) -> list[str]:
    return [
        f"# {title}\n",
        "\n",
        description + "\n",
        "\n",
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url(rel_nb)})\n",
    ]


def install_cell_source(extras: list[str]) -> list[str]:
    extras_spec = f"[{','.join(extras)}]" if extras else ""
    return [
        f"# {INSTALL_MARKER}. Safe to skip when running locally.\n",
        f'%pip install --quiet "beamax{extras_spec} @ git+https://github.com/{GITHUB_REPO}.git@{EXAMPLE_REVISION}"',
    ]


def cell_id(path: Path, index: int) -> str:
    """Deterministic notebook cell id stable across regeneration."""
    digest = hashlib.sha1(f"{path}:{index}".encode()).hexdigest()
    return digest[:24]


def notebook_code_source(text: str) -> list[str]:
    """Return source lines in the same style Ruff uses for notebook cells."""
    lines = text.splitlines(keepends=True)
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1][:-1]
    return lines


def format_code(text: str) -> str:
    """Format a code cell with Ruff, as `ruff format` treats notebook cells.

    Dedenting the body of main() changes line widths and turns nested
    functions into top-level ones, so the script's formatting does not carry
    over to the notebook.
    """
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--stdin-filename", "cell.py", "-"],
        input=text,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def title_from_path(path: Path) -> str:
    title = path.stem.replace("_", " ").replace("-", " ").strip()
    title = re.sub(r"\b(\d+)d\b", lambda match: f"{match.group(1)}D", title)
    return title


def example_cells(src: str) -> list[tuple[str, list[str]]]:
    """Split the marked setup and main() body into sequential Colab cells."""
    if not re.search(r"^# %% ", src, re.MULTILINE):
        return [("code", notebook_code_source(src))]

    module = ast.parse(src)
    main = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    lines = src.splitlines(keepends=True)
    start = module.body[0].end_lineno if ast.get_docstring(module) else 0
    setup = "".join(lines[start : main.lineno - 1])
    body = dedent("".join(lines[main.lineno : main.end_lineno]))
    sections = re.split(r"^# %% (.+)\n", setup + body, flags=re.MULTILINE)
    cells = []
    if preamble := sections[0].strip():
        cells.append(("code", notebook_code_source(format_code(preamble))))
    for title, code in zip(sections[1::2], sections[2::2]):
        # Leading prose belongs with the heading in Colab. Keep comments
        # attached to individual statements inside the executable cell.
        lines = code.strip().splitlines()
        notes = []
        while lines and lines[0].startswith("# "):
            notes.append(lines.pop(0)[2:])
        heading = f"## {title}"
        if notes:
            heading += "\n\n" + " ".join(notes)
        cells.append(("markdown", notebook_code_source(heading)))
        cells.append(
            ("code", notebook_code_source(format_code("\n".join(lines).strip())))
        )
    return cells


def build_notebook(py_path: Path) -> dict | None:
    """Return the unexecuted notebook for a script, or None if it is unmanaged."""
    nb_path = py_path.with_suffix(".ipynb")
    src = py_path.read_text()
    info = example_info_from_text(src)
    if not info.notebook:
        return None
    if nb_path.exists():
        old = json.loads(nb_path.read_text())
        if not (
            old["metadata"].get("beamax_generated") or is_thin_generated_notebook(old)
        ):
            return None

    content = [
        (
            "markdown",
            banner_md(str(nb_path), title_from_path(py_path), info.description),
        ),
        ("code", install_cell_source(list(info.extras))),
        *example_cells(src),
    ]
    cells = []
    for index, (kind, source) in enumerate(content):
        cell = {
            "cell_type": kind,
            "id": cell_id(nb_path, index),
            "metadata": {},
            "source": source,
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    metadata: dict[str, Any] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
    if len(cells) > 3:
        metadata["beamax_generated"] = True
    nb = {
        "cells": cells,
        "metadata": metadata,
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return nb


def serialize(nb: dict) -> str:
    return json.dumps(nb, indent=1, ensure_ascii=False, sort_keys=True) + "\n"


def is_install_cell(cell: dict) -> bool:
    return cell["cell_type"] == "code" and INSTALL_MARKER in "".join(cell["source"])


def without_outputs(nb: dict) -> dict:
    """Return a copy with every code cell's outputs and execution count cleared."""
    nb = copy.deepcopy(nb)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell.update(execution_count=None, outputs=[])
    return nb


def is_executed(nb: dict) -> bool:
    """Return whether every code cell except the Colab install cell has run."""
    return all(
        cell.get("execution_count") is not None
        for cell in nb["cells"]
        if cell["cell_type"] == "code" and not is_install_cell(cell)
    )


def execute(nb: dict, workdir: Path) -> dict:
    """Run the notebook in ``workdir`` and return it with its outputs.

    The Colab install cell is left unexecuted. Warnings written to stderr are
    dropped because they contain local file paths.
    """
    import nbformat
    from nbclient import NotebookClient

    install = [i for i, cell in enumerate(nb["cells"]) if is_install_cell(cell)]
    runnable = copy.deepcopy(nb)
    runnable["cells"] = [cell for i, cell in enumerate(nb["cells"]) if i not in install]
    node = nbformat.reads(serialize(runnable), as_version=4)
    NotebookClient(
        node,
        timeout=1800,
        kernel_name="python3",
        record_timing=False,
        resources={"metadata": {"path": str(workdir)}},
    ).execute()

    # Copy only the results back, so sources and metadata stay as generated.
    executed = iter(json.loads(json.dumps(node))["cells"])
    result = copy.deepcopy(nb)
    for i, cell in enumerate(result["cells"]):
        if i in install:
            continue
        run = next(executed)
        if cell["cell_type"] == "code":
            cell["execution_count"] = run["execution_count"]
            cell["outputs"] = [
                output
                for output in run["outputs"]
                if not (
                    output["output_type"] == "stream" and output["name"] == "stderr"
                )
            ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--check",
        action="store_true",
        help="fail if a notebook is stale or has no outputs, without changing files",
    )
    group.add_argument(
        "--execute-all",
        action="store_true",
        help="execute every notebook, even if its code is unchanged",
    )
    args = parser.parse_args()

    scripts = [
        path
        for path in sorted(PUBLIC_EXAMPLES_ROOT.rglob("*.py"))
        if "__pycache__" not in path.parts
    ]

    stale, updated = [], 0
    # A notebook kernel picks matplotlib's inline backend unless this forces another.
    os.environ.pop("MPLBACKEND", None)
    with tempfile.TemporaryDirectory(prefix="beamax-notebooks-") as tmp:
        workdir = Path(tmp)
        for script in scripts:
            nb = build_notebook(script)
            if nb is None:
                continue
            path = script.with_suffix(".ipynb")
            old = json.loads(path.read_text()) if path.exists() else None
            current = old is not None and serialize(without_outputs(old)) == serialize(
                nb
            )
            if args.check:
                if not current:
                    stale.append(f"{path} does not match its script")
                elif not is_executed(old):
                    stale.append(f"{path} has no outputs")
                continue
            if current and is_executed(old) and not args.execute_all:
                continue
            print(f"Executing {path}", flush=True)
            text = serialize(execute(nb, workdir))
            for local in {str(Path.home()), str(workdir), str(workdir.resolve())}:
                if local in text:
                    raise SystemExit(
                        f"{path}: an output contains the local path {local}"
                    )
            path.write_text(text)
            updated += 1

    if args.check:
        if stale:
            raise SystemExit(
                "Run tools/finalize_examples.py to regenerate and execute:\n  "
                + "\n  ".join(stale)
            )
        print("example notebooks are up to date and executed")
    else:
        print(f"notebooks executed: {updated}")


def is_thin_generated_notebook(nb: dict) -> bool:
    """Return whether ``nb`` follows the generated 3-cell example pattern."""
    cells = nb.get("cells", [])
    if len(cells) != 3:
        return False
    if [c.get("cell_type") for c in cells] != ["markdown", "code", "code"]:
        return False
    install_source = "".join(cells[1].get("source", []))
    return INSTALL_MARKER in install_source


if __name__ == "__main__":
    main()
