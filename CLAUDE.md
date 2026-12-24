# Football Analyzer

Read `docs/plan.md` for the goal and milestones, and `docs/decisions.md` for past choices. Add an entry to `docs/decisions.md` when you make a choice someone would later ask "why?" about, and update the milestone status in `docs/plan.md`.

The owner is new to machine learning and must be able to explain every part of this code. Prefer the simple version, and explain ML terms when they first come up.

## Commands

- Install: `uv sync`
- Tests: `uv run pytest`
- Lint, format, types: `uv run ruff check .`, `uv run ruff format .`, `uv run mypy`

Tests must not download anything or need a GPU. Never commit videos or model weights.
