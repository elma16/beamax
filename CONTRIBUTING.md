# Contributing

## Setup

Development uses [uv](https://docs.astral.sh/uv/). Install it, then:

```bash
git clone https://github.com/elma16/beamax.git
cd beamax
uv sync --extra dev --extra kwave --extra viz-mpl --extra autodiff
uv run pre-commit install --hook-type pre-commit --hook-type pre-push
```

`uv sync` creates `.venv` with the locked dependencies from `uv.lock` and
installs beamax in editable mode. Keep the environment at `.venv`; the
pre-commit hooks run `.venv/bin/python`. Run tools with `uv run <cmd>` or
activate the environment with `source .venv/bin/activate`. Add or change
dependencies with `uv add` so `uv.lock` stays in sync (CI runs
`uv lock --check`).

## Checks

```bash
uv run pytest -n auto          # full suite on every CPU core
uv run pytest tests/test_gb.py # single file
uv run pytest -k "test_name"   # single test by name
uv run ty check                # type-check beamax, tests, tools, examples
```

Most of the test time is spent compiling small XLA programs. `tests/conftest.py`
stores them in `.jax_cache/`, so later runs reuse them. Set
`JAX_COMPILATION_CACHE_DIR` to move the cache, or
`BEAMAX_TEST_COMPILATION_CACHE=0` to compile everything afresh.

Missing optional dependencies skip their tests. Validated runners can enable
the otherwise-disabled k-Wave C++ tests with
`BEAMAX_RUN_KWAVE_CPP_TESTS=1`.

On macOS, the k-Wave C++ binary bundled with `k-wave-python` links against
Homebrew libraries. Install them before running the tests (the pre-commit fast
subset includes k-Wave tests):

```bash
brew install fftw hdf5 zlib
```

Use [Ruff](https://docs.astral.sh/ruff/) for linting and formatting. Pre-commit
runs Ruff, strips notebooks outside `examples/`, and runs fast tests; pre-push
runs the full suite.
`E501` is disabled, but keep lines readable.

## Documentation

API pages are generated from docstrings with MkDocs:

```bash
uv run mkdocs serve
```

## Examples

- Put self-contained public examples under `examples/`; keep research,
  profiling, and data-dependent scripts outside the gallery.
- Give public scripts a module docstring, a `main()` guard, and small defaults.
- Run `uv run python tools/finalize_examples.py` after changing an example. It
  rebuilds the notebook from the script and executes it, so the committed
  notebook shows its figures and printed results. Running every notebook takes
  about two minutes and needs the `kwave`, `viz-mpl` and `autodiff` extras.
  Add `--execute-all` to rerun notebooks whose code is unchanged, for example
  after a library change. Mark notebook-free scripts with
  `Example notebook: false`.
- Run `uv run python tools/gen_examples_readme.py` after public example changes.

## Pull requests

Branch from `main`, add relevant tests, run
`uv run ruff check beamax tests tools examples` and `uv run pytest`, then open a PR against
`main`.

## Reporting issues

Open a GitHub issue with a minimal reproducer.
