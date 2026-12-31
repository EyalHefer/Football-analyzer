"""Download the sample clip and the football models published by roboflow/sports."""

from pathlib import Path

PLAYER_MODEL = "football-player-detection.pt"
BALL_MODEL = "football-ball-detection.pt"
PITCH_MODEL = "football-pitch-detection.pt"
SAMPLE_CLIP = "2e57b9_0.mp4"

# Google Drive ids, from examples/soccer/setup.sh in github.com/roboflow/sports.
DRIVE_IDS = {
    PLAYER_MODEL: "17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q",
    BALL_MODEL: "1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V",
    PITCH_MODEL: "1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf",
    SAMPLE_CLIP: "19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf",
}


def download_assets(directory: Path) -> list[Path]:
    """Download whatever is missing and return the path of every asset."""
    import gdown

    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, drive_id in DRIVE_IDS.items():
        path = directory / name
        if not path.exists():
            gdown.download(id=drive_id, output=str(path))
        paths.append(path)
    return paths
