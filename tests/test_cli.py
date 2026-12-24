from pathlib import Path

import pytest

from football_analyzer.cli import main


def test_missing_video_is_a_clear_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert main(["track", str(tmp_path / "none.mp4"), str(tmp_path / "out.mp4")]) == 1
    assert "no such video" in capsys.readouterr().err


def test_missing_model_says_how_to_get_it(
    clip: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    weights = str(tmp_path / "none.pt")
    assert main(["track", str(clip), str(tmp_path / "out.mp4"), "--weights", weights]) == 1
    assert "football-analyzer download" in capsys.readouterr().err


def test_input_video_is_never_overwritten(clip: Path, tmp_path: Path):
    weights = tmp_path / "model.pt"
    weights.touch()
    before = clip.read_bytes()
    assert main(["track", str(clip), str(clip), "--weights", str(weights)]) == 1
    assert clip.read_bytes() == before


def test_max_frames_must_be_positive(clip: Path, tmp_path: Path):
    with pytest.raises(SystemExit):
        main(["track", str(clip), str(tmp_path / "out.mp4"), "--max-frames", "0"])
