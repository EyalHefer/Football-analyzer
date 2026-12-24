from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import FRAME_COUNT

from football_analyzer.pipeline import VideoError, annotate_video
from football_analyzer.tracking import Role, TrackedObject


class FakeTracker:
    """Two players in every frame, and the ball in the first frame only."""

    def __init__(self) -> None:
        self.calls = 0

    def track(self, frame: np.ndarray) -> list[TrackedObject]:
        self.calls += 1
        objects = [
            TrackedObject(Role.PLAYER, (10, 20, 30, 80), 0.9, track_id=1),
            TrackedObject(Role.PLAYER, (60, 20, 80, 80), 0.9, track_id=2),
        ]
        if self.calls == 1:
            objects.append(TrackedObject(Role.BALL, (100, 50, 106, 56), 0.5, track_id=3))
        return objects


def test_output_has_every_frame_and_the_summary_counts_them(clip: Path, tmp_path: Path):
    target = tmp_path / "new_folder" / "out.mp4"

    summary = annotate_video(clip, target, FakeTracker())

    assert summary.frames == FRAME_COUNT
    assert summary.people_per_frame == 2
    assert summary.frames_with_ball == 1
    assert summary.track_ids == 2
    output = cv2.VideoCapture(str(target))
    assert output.get(cv2.CAP_PROP_FRAME_COUNT) == FRAME_COUNT
    assert output.get(cv2.CAP_PROP_FPS) == 25
    assert output.get(cv2.CAP_PROP_FRAME_WIDTH) == 160


def test_max_frames_stops_early(clip: Path, tmp_path: Path):
    assert annotate_video(clip, tmp_path / "out.mp4", FakeTracker(), max_frames=2).frames == 2


def test_file_that_is_not_a_video_is_rejected(tmp_path: Path):
    source = tmp_path / "notes.mp4"
    source.write_text("not a video")
    with pytest.raises(VideoError):
        annotate_video(source, tmp_path / "out.mp4", FakeTracker())
