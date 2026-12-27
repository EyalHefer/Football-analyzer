"""Read a video, track every frame, and write an annotated copy."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from football_analyzer.rendering import draw_objects
from football_analyzer.tracking import Role, Tracker


class VideoError(Exception):
    """The video can't be read or written."""


@dataclass(frozen=True)
class RunSummary:
    frames: int
    people_per_frame: float
    frames_with_ball: int
    track_ids: int


def read_frames(capture: cv2.VideoCapture, max_frames: int | None) -> Iterator[np.ndarray]:
    count = 0
    while max_frames is None or count < max_frames:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame
        count += 1


def annotate_video(
    source: Path, target: Path, tracker: Tracker, max_frames: int | None = None
) -> RunSummary:
    capture = cv2.VideoCapture(str(source))
    writer: cv2.VideoWriter | None = None
    frames = people = frames_with_ball = 0
    track_ids: set[int] = set()
    try:
        if not capture.isOpened():
            raise VideoError(f"Can't open video: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)

        for frame in read_frames(capture, max_frames):
            if writer is None:
                writer = _open_writer(target, fps, frame)
            objects = tracker.track(frame)
            writer.write(draw_objects(frame, objects))

            frames += 1
            people += sum(obj.role is not Role.BALL for obj in objects)
            frames_with_ball += any(obj.role is Role.BALL for obj in objects)
            track_ids.update(
                obj.track_id
                for obj in objects
                if obj.track_id is not None and obj.role is not Role.BALL
            )
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frames == 0:
        raise VideoError(f"No frames in video: {source}")
    return RunSummary(frames, people / frames, frames_with_ball, len(track_ids))


def _open_writer(target: Path, fps: float, frame: np.ndarray) -> cv2.VideoWriter:
    target.parent.mkdir(parents=True, exist_ok=True)
    height, width = frame.shape[:2]
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(target), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise VideoError(f"Can't write video: {target}")
    return writer
