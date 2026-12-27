# Football Analyzer

[![CI](https://github.com/EyalHefer/Football-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/EyalHefer/Football-analyzer/actions/workflows/ci.yml)

Turns broadcast football footage into a tactical map, showing covered and open space, and which passing lanes are open or blocked.

**Status:** early development. Today it finds the players, goalkeepers, referees and ball in a clip, and follows each person with a stable id. The [plan](docs/plan.md) lists what comes next.

## Run it in Colab

The easiest way, with a free GPU and nothing to install:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EyalHefer/Football-analyzer/blob/main/notebooks/first_run.ipynb)

## Run it on your computer

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv sync
uv run football-analyzer download
uv run football-analyzer track data/2e57b9_0.mp4 outputs/tracked.mp4 --max-frames 50
```

It works without a GPU, but slowly. Remove `--max-frames` to process the whole clip.

## How it works

| File | Job |
| --- | --- |
| `tracking.py` | Finds people and the ball (YOLO) and links them between frames (ByteTrack) |
| `rendering.py` | Draws the boxes and ids on a frame |
| `pipeline.py` | Reads the video, runs the two steps above on each frame, writes the result |
| `assets.py` | Downloads the sample clip and the model |
| `cli.py` | The `football-analyzer` command |

The reasons behind the main choices are in [docs/decisions.md](docs/decisions.md).

## Development

```bash
uv run pytest
uv run ruff check .
uv run mypy
```

## Credits

The model and sample clip come from [roboflow/sports](https://github.com/roboflow/sports). The clip is originally from the [DFL Bundesliga Data Shootout](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout). Detection uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
