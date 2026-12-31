"""Read a video, analyze it, and draw the result on a copy of it."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from football_analyzer.analysis import ClipAnalysis, FrameObservation, VideoInfo, analyze_clip
from football_analyzer.ball import BallDetector
from football_analyzer.minimap import add_minimap
from football_analyzer.pitch import PitchDetector
from football_analyzer.rendering import draw_frame
from football_analyzer.teams import shirt_color
from football_analyzer.tracking import PersonTracker


class VideoError(Exception):
    """The video can't be read or written."""


def analyze_video(
    source: Path,
    tracker: PersonTracker,
    ball_detector: BallDetector,
    pitch_detector: PitchDetector,
    max_frames: int | None = None,
) -> ClipAnalysis:
    with _open_video(source) as capture:
        video = VideoInfo(
            name=source.name,
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=capture.get(cv2.CAP_PROP_FPS),
        )
        observations = [
            observe_frame(frame, tracker, ball_detector, pitch_detector)
            for frame in _read_frames(capture, max_frames)
        ]
    if not observations:
        raise VideoError(f"No frames in video: {source}")
    return analyze_clip(video, observations)


def observe_frame(
    frame: np.ndarray,
    tracker: PersonTracker,
    ball_detector: BallDetector,
    pitch_detector: PitchDetector,
) -> FrameObservation:
    people = tracker.track(frame)
    colors = {person.track_id: shirt_color(frame, person.box) for person in people}
    return FrameObservation(
        people=people,
        shirt_colors={track_id: c for track_id, c in colors.items() if c is not None},
        ball_candidates=ball_detector.detect(frame),
        pitch_points=pitch_detector.detect(frame),
    )


def render_video(source: Path, target: Path, analysis: ClipAnalysis) -> None:
    """Write a copy of the video with the analysis drawn on it.

    The video is read a second time, because the ball and the teams are only known after
    the whole clip was seen, and keeping every frame in memory would take gigabytes.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    size = (analysis.video.width, analysis.video.height)
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(target), fourcc, analysis.video.fps, size)
    try:
        if not writer.isOpened():
            raise VideoError(f"Can't write video: {target}")
        with _open_video(source) as capture:
            frames = _read_frames(capture, max_frames=len(analysis.frames))
            for frame, result in zip(frames, analysis.frames, strict=True):
                canvas = draw_frame(frame, result)
                add_minimap(canvas, result)
                writer.write(canvas)
    finally:
        writer.release()


@contextmanager
def _open_video(source: Path) -> Iterator[cv2.VideoCapture]:
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise VideoError(f"Can't open video: {source}")
        yield capture
    finally:
        capture.release()


def _read_frames(capture: cv2.VideoCapture, max_frames: int | None) -> Iterator[np.ndarray]:
    count = 0
    while max_frames is None or count < max_frames:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame
        count += 1
