import json
from pathlib import Path

import pytest

from football_analyzer import cli
from football_analyzer.ball import BallCandidate
from football_analyzer.cli import main
from football_analyzer.tracking import Role, TrackedPerson


@pytest.fixture
def weights(tmp_path: Path) -> list[str]:
    """Options that point at model files which exist but are empty."""
    player, ball = tmp_path / "player.pt", tmp_path / "ball.pt"
    player.touch()
    ball.touch()
    return ["--player-weights", str(player), "--ball-weights", str(ball)]


def test_analyze_saves_the_data_and_the_video(
    clip: Path,
    tmp_path: Path,
    weights: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    class FakeTracker:
        def __init__(self, *args: object) -> None: ...

        def track(self, frame: object) -> list[TrackedPerson]:
            return [TrackedPerson(1, Role.PLAYER, (10, 20, 30, 80), 0.9)]

    class FakeBallDetector:
        def __init__(self, *args: object) -> None: ...

        def detect(self, frame: object) -> list[BallCandidate]:
            return [BallCandidate(100, 50, 0.8)]

    monkeypatch.setattr(cli, "YoloPersonTracker", FakeTracker)
    monkeypatch.setattr(cli, "YoloBallDetector", FakeBallDetector)
    output = tmp_path / "results"

    assert main(["analyze", str(clip), str(output), "--max-frames", "7", *weights]) == 0

    assert len(json.loads((output / "analysis.json").read_text())["frames"]) == 7
    assert (output / "annotated.mp4").stat().st_size > 0
    assert "Ball: detected in 7 frames" in capsys.readouterr().out


def test_missing_video_is_a_clear_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert main(["analyze", str(tmp_path / "none.mp4"), str(tmp_path)]) == 1
    assert "no such video" in capsys.readouterr().err


def test_missing_model_says_how_to_get_it(
    clip: Path, tmp_path: Path, weights: list[str], capsys: pytest.CaptureFixture[str]
):
    (tmp_path / "ball.pt").unlink()
    assert main(["analyze", str(clip), str(tmp_path / "out"), *weights]) == 1
    assert "football-analyzer download" in capsys.readouterr().err


def test_input_video_is_never_overwritten(clip: Path, tmp_path: Path, weights: list[str]):
    source = clip.rename(tmp_path / "annotated.mp4")
    before = source.read_bytes()
    assert main(["analyze", str(source), str(tmp_path), *weights]) == 1
    assert source.read_bytes() == before


def test_max_frames_must_be_positive(clip: Path, tmp_path: Path):
    with pytest.raises(SystemExit):
        main(["analyze", str(clip), str(tmp_path), "--max-frames", "0"])
