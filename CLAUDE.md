# CLAUDE.md — Project conventions for bayes-experiment

## Project overview

Bayesian sliding-window slide detection for ProPresenter presentations.
Input: a ProPresenter JSON file (from `../propresenter-train/output/`).
Output: a CSV of per-window slide probabilities, visualized in a Jupyter notebook.

---

## Git workflow

- **Default branch**: `main` — no direct commits here.
- **All feature work** must happen on a dedicated feature branch:
  ```bash
  git checkout -b feature/<short-description>
  ```
- After a feature is ready, merge into `main` via a PR or local merge.

---

## Python environment

Managed with **Poetry** + a **`venv/` directory** in the project root (not hidden).

### Creating the environment from scratch

```bash
# Use the Homebrew Python 3.12 explicitly (Python 3.15 alpha is on PATH but
# is too new for some packages like rpds-py / pandas)
/opt/homebrew/bin/python3.12 -m venv venv

# If Python version mismatch causes issues, unset VIRTUALENV first:
unset VIRTUALENV && /opt/homebrew/bin/python3.12 -m venv venv

# Activate
source venv/bin/activate

# Install dependencies via Poetry (uses venv)
poetry install
```

### Python version

Pinned to **Python 3.12** in `pyproject.toml`.  Use `/opt/homebrew/bin/python3.12`
explicitly when creating the venv — the system `python3` resolves to 3.15 alpha which
is incompatible with several binary packages (rpds-py, pandas).

> **VSCode note**: After creating `venv/`, open the Command Palette → *Python: Select Interpreter*
> and choose `./venv/bin/python`.  This must be done manually per-workspace.

---

## Running tests

Always run pytest after any code change:

```bash
poetry run pytest
# or, with venv active:
pytest
```

Tests live in `tests/` and mirror the `src/bayes_detector/` structure.

---

## Adding dependencies

```bash
poetry add <package>          # runtime
poetry add --group dev <pkg>  # dev / test only
```

Then commit the updated `pyproject.toml` (not `poetry.lock` — it is git-ignored).

---

## Output files

Generated CSVs land in `output/` which is git-ignored.  Keep presentation JSONs
in `../propresenter-train/output/` — do not copy them into this repo.
