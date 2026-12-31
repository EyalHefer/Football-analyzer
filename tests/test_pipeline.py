from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import FRAME_COUNT

from football_analyzer.ball import BallCandidate
from football_analyzer.pipeline import VideoError, analyze_video, render_video
from football_analyzer.pitch import PitchPoint
from football_analyzer.tracking import Role, TrackedPerson


class FakeTracker:
    """Two players in every frame."""

    def track(self, frame: np.ndarray) -> list[TrackedPerson]:
        return [
            TrackedPerson(1, Role.PLAYER, (10, 20, 30, 80), 0.9),
            TrackedPerson(2, Role.PLAYER, (60, 20, 80, 80), 0.9),
        ]


class FakeBallDetector:
    """A ball that is missed in the third frame."""

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, frame: np.ndarray) -> list[BallCandidate]:
        self.calls += 1
        return [] if self.calls == 3 else [BallCandidate(100, 50, 0.8)]


class FakePitchDetector:
    """The whole pitch fills the frame: its corners are the corners of the picture."""

    def detect(self, frame: np.ndarray) -> list[PitchPoint]:
        corners = {0: (0, 0), 5: (0, 96), 24: (160, 0), 29: (160, 96)}
        return [PitchPoint(index, x, y, 0.9) for index, (x, y) in corners.items()]


def test_video_is_analyzed_and_drawn_from_start_to_end(clip: Path, tmp_path: Path):
    target = tmp_path / "new_folder" / "out.mp4"

    analysis = analyze_video(clip, FakeTracker(), FakeBallDetector(), FakePitchDetector())
    render_video(clip, target, analysis)

    assert len(analysis.frames) == FRAME_COUNT
    assert (analysis.video.width, analysis.video.height, analysis.video.fps) == (160, 96, 25)
    assert all(len(frame.people) == 2 for frame in analysis.frames)
    assert all(person.position for frame in analysis.frames for person in frame.people)
    balls = [frame.ball for frame in analysis.frames]
    assert [ball is not None and ball.confidence is None for ball in balls[:4]] == [
        False,
        False,
        True,
        False,
    ]
    output = cv2.VideoCapture(str(target))
    assert output.get(cv2.CAP_PROP_FRAME_COUNT) == FRAME_COUNT
    assert output.get(cv2.CAP_PROP_FPS) == 25
    assert output.get(cv2.CAP_PROP_FRAME_WIDTH) == 160


def test_max_frames_stops_early(clip: Path, tmp_path: Path):
    target = tmp_path / "out.mp4"

    analysis = analyze_video(
        clip, FakeTracker(), FakeBallDetector(), FakePitchDetector(), max_frames=2
    )
    render_video(clip, target, analysis)

    assert len(analysis.frames) == 2
    assert cv2.VideoCapture(str(target)).get(cv2.CAP_PROP_FRAME_COUNT) == 2


def test_file_that_is_not_a_video_is_rejected(tmp_path: Path):
    source = tmp_path / "notes.mp4"
    source.write_text("not a video")
    with pytest.raises(VideoError):
        analyze_video(source, FakeTracker(), FakeBallDetector(), FakePitchDetector())
