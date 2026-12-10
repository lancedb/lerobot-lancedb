# Contributing

Issues and PRs welcome. The package is small and focused — feel free to
file a quick issue describing what you want before sending a large patch.

## Dev setup

```bash
git clone https://github.com/lancedb/lerobot-lancedb.git
cd lerobot-lancedb
python -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://pypi.fury.io/lancedb/ -e '.[dev]'
```

The extra index is where lancedb publishes beta wheels (the pinned
`lancedb>=0.37.1b0` is a beta at the time of writing).

## Lint

```bash
ruff check src/
```

## Repo layout

```
src/lerobot_lancedb/
  convert.py           # lerobot-lance-convert: LeRobot v3.0 -> three-table Lance layout
  doctor.py            # lerobot-lance-doctor: dataset defect auditor (5 read-only checks)
  append.py            # lerobot-lance-append: add episodes to a converted dataset in place
  vendored_schema.py   # TEMPORARY vendored schema contract (see module docstring)
```

`vendored_schema.py` is a verbatim copy of the schema contract from
lerobot's `lerobot.datasets.lancedb_dataset` (pending upstream PR). Do not
change it independently — when the upstream PR merges, the whole module gets
deleted and the converter imports the contract from lerobot directly.

## Testing changes

`python -m pytest tests` covers the converter internals; the acceptance gate is the smoke flow
from the README quickstart: convert `lerobot/pusht`, open it with lerobot's
`LanceDBDataset`, and compare items bit-exact against upstream
`LeRobotDataset`. Run `lerobot-lance-doctor` on the source first — a defect
the doctor flags is a source problem, not a converter bug.

## Publishing to PyPI

Update `project.version` in `pyproject.toml` and merge the version change. Push a
`v<version>` tag on the release commit to trigger `.github/workflows/publish.yml`.
The workflow checks the tag, builds the wheel and source distribution, and
publishes them using the `pypi` GitHub environment and PyPI Trusted Publishing.
To check the distributions locally, run `scripts/release.sh --build-only`.

## Code style

- Type hints where useful, not religiously.
- Docstrings on the public API; one-line summary + an explanation of why-not-just-what.
