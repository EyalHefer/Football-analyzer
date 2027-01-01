# Football Analyzer

[![CI](https://github.com/EyalHefer/Football-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/EyalHefer/Football-analyzer/actions/workflows/ci.yml)

Turns broadcast football footage into a tactical map, showing covered and open space, and which passing lanes are open or blocked.

**Status:** early development. Today it follows every person in a clip with a stable id, splits the players into teams, finds the ball, shows on a top-down map where everyone is, where they are running, who marks whom and which space each team controls, and saves it all as JSON. The [plan](docs/plan.md) lists what comes next.

## Run it in Colab

The easiest way, with a free GPU and nothing to install:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EyalHefer/Football-analyzer/blob/main/notebooks/first_run.ipynb)

## Run it on your computer

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Git](https://git-scm.com/downloads), then:

```bash
git clone https://github.com/EyalHefer/Football-analyzer.git
cd Football-analyzer
uv sync
uv run football-analyzer download
uv run football-analyzer analyze data/2e57b9_0.mp4 outputs/sample --max-frames 50
```

This writes two files to `outputs/sample/`: `annotated.mp4`, the video with everything drawn on it, and `analysis.json`, the same information as data.

It works without a GPU, but slowly: expect 5 to 10 seconds per frame. Remove `--max-frames` to process the whole clip.

On Windows, `uv sync` also installs GPU support for NVIDIA cards, which makes the download a few GB. To check that the card is found:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

If this prints `False`, update the NVIDIA driver. If the run stops with `CUDA out of memory`, add `--device cpu`.

## Output format

One entry per frame in `analysis.json`. `position` is in meters on the pitch, and everything else is in pixels.

```json
{
  "video": {"name": "2e57b9_0.mp4", "width": 1920, "height": 1080, "fps": 25.0},
  "teams": {"A": {"shirt_color": "#f9f9f2"}, "B": {"shirt_color": "#677176"}},
  "frames": [
    {
      "frame": 50,
      "time": 2.0,
      "ball": {"x": 371.9, "y": 446.4, "confidence": 0.857, "position": [14.32, 32.99]},
      "team_with_ball": "B",
      "opened_spaces": [],
      "people": [
        {"id": 1, "role": "player", "team": "A", "box": [1469.5, 436.8, 1492.3, 488.3], "confidence": 0.912, "position": [58.11, 32.71], "velocity": [0.88, 3.19], "marking": 15, "space": 188, "speed": 3.31}
      ]
    }
  ]
}
```

- `ball` is `null` when the ball wasn't found. Its `confidence` is `null` when the position was filled in between two detections.
- `position` is `[x, y]`: `x` runs along the pitch from the left goal line (0 to 105), and `y` runs across it from the far touchline towards the camera (0 to 68). For people it is where their feet are. For the ball it is wrong while the ball is in the air. It is `null` when the pitch wasn't recognized.
- `velocity` is how many meters the person moves along `x` and `y` in a second, and `speed` is the same without the direction. Both are `null` when the person was seen too briefly, and at the very start and end of a clip.
- `team_with_ball` is the team that had the ball last, or `null` before anyone had it.
- `opened_spaces` lists the spaces that are open because a defender left their place. Each has the ids of the `defender`, of the `target` they went to and of the `runner` who runs into the space (or `null`), and the `area` in square meters. On the video and the map these are yellow.
- `marking` is the id of the opponent that this player marks: the one they stay close to over time. It is `null` when they mark nobody, and for everyone in the team with the ball.
- `space` is how many square meters within 10 meters of the player they would reach before any opponent. The most possible is about 314. Only the part of the pitch that the camera shows is counted.
- `role` is `player`, `goalkeeper` or `referee`. `team` is `null` for referees.

## How it works

| File | Job |
| --- | --- |
| `tracking.py` | Finds people (YOLO) and links them between frames (ByteTrack) |
| `ball.py` | Finds things that look like the ball, then picks the path one real ball could take |
| `teams.py` | Reads shirt colors and splits the players into two teams (k-means) |
| `pitch.py` | Finds known points of the pitch and uses them to convert pixels to meters (homography) |
| `identity.py` | Repairs ids that the tracker lost or swapped when players hid each other |
| `marking.py` | Finds which team has the ball, and whom each defender marks |
| `space.py` | Finds which part of the pitch each team and player would reach first |
| `opened.py` | Finds the space that opens behind a defender who goes to an opponent, and who runs into it |
| `steady.py` | Chooses one option per frame without jumping back and forth. Used by `identity.py` and `marking.py` |
| `analysis.py` | Combines all frames into one result: roles, teams, ball, positions, speeds, marking. Defines the JSON |
| `rendering.py` | Draws the result on a frame |
| `minimap.py` | Draws the top-down map |
| `pipeline.py` | Reads the video, runs the steps above, writes the annotated video |
| `assets.py` | Downloads the sample clip and the models |
| `cli.py` | The `football-analyzer` command |

The reasons behind the main choices are in [docs/decisions.md](docs/decisions.md).

## Development

```bash
uv run pytest
uv run ruff check .
uv run mypy
```

## Credits

The models and sample clip come from [roboflow/sports](https://github.com/roboflow/sports). The clip is originally from the [DFL Bundesliga Data Shootout](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout). Detection uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
