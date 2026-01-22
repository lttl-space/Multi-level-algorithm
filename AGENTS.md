# Repository Guidelines

## Project Structure & Module Organization

- Workable project root: `车速引导 - 副本/` (Python + SUMO scenarios).
- Core algorithm package: `车速引导 - 副本/hierarchical_controller/` (controller + L1/L2/L0 logic, data models).
- Scenario assets: `车速引导 - 副本/taiheqiao/` (default `guoqi.*` SUMO config/net/route/add files) and `车速引导 - 副本/3x1grid/` (alternate scenario + performance scripts/docs).
- Entry scripts: `车速引导 - 副本/run_algorithm_test.py` (main simulation runner), `车速引导 - 副本/metrics_collector.py` (metrics/report), `车速引导 - 副本/visualization.py` (plots).
- Generated artifacts: `车速引导 - 副本/results/` and any `__pycache__/` directories (avoid committing).

## Build, Test, and Development Commands

Prereqs: Python 3.9+ and SUMO installed. `run_algorithm_test.py` requires `SUMO_HOME`:

```bash
export SUMO_HOME=/path/to/sumo
```

Common runs (from inside `车速引导 - 副本/`):

```bash
cd "车速引导 - 副本"
python run_algorithm_test.py --nogui --target-loops 1     # quick smoke run
python run_algorithm_test.py --target-loops 3             # GUI run
python run_algorithm_test.py --libsumo --nogui --target-loops 3  # faster, no GUI
```

Outputs are written under `车速引导 - 副本/results/<timestamp>/` (JSON reports + PNG plots).

## Coding Style & Naming Conventions

- Python style: 4-space indentation, keep diffs small, and follow existing patterns (dataclasses + type hints are used).
- Naming: files/modules `snake_case.py`, classes `CapWords`, constants `UPPER_SNAKE_CASE`.
- No formatter/linter config is committed; if you apply tools like Black/Ruff, do it in a dedicated, reviewable change.

## Testing Guidelines

- There is no unit test suite; validation is scenario-based.
- After changes, run `run_algorithm_test.py` and sanity-check `metrics_report.json` and key plots (e.g., `algoio_speed_guidance.png`).

## Commit & Pull Request Guidelines

- This directory is not currently a Git repository, so there is no established commit history/convention to follow.
- If you add Git/PRs: use short, imperative commit subjects (e.g., `Improve headway balancing cost`), describe the scenario/parameters used, and attach relevant plots or a `metrics_report.json` excerpt.
