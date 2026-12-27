"""Find the ball.

A single frame is not enough: the ball is a few pixels wide, and the penalty spot, a
white boot or a scrap of paper can look just like it. So this happens in two steps:

1. A model lists everything in a frame that might be the ball ("candidates").
2. `choose_ball_path` looks at the whole clip and keeps the candidates that together
   form a path one real ball could have taken.
"""

from dataclasses import dataclass
from math import hypot
from pathlib import Path
from typing import Protocol

import numpy as np

from football_analyzer.tracking import load_yolo

# The fastest the ball may move across the picture, in picture widths per second.
# In the sample clip a long pass covers about 0.3.
MAX_SPEED = 1.0
# How far a detection may be off because the box is not exact, in picture widths.
POSITION_ERROR = 0.01
# A gap longer than this splits the path. Shorter gaps are filled in.
MAX_GAP_SECONDS = 0.6
# A piece of path with less detected time than this is treated as a false alarm.
MIN_PIECE_SECONDS = 0.2


@dataclass(frozen=True)
class BallCandidate:
    """Something that might be the ball. `x` and `y` are its center in pixels."""

    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class BallPosition:
    """Where the ball is in one frame. `confidence` is None if the position was filled in."""

    x: float
    y: float
    confidence: float | None


class BallDetector(Protocol):
    """Anything that lists ball candidates in a frame. Tests use a fake one."""

    def detect(self, frame: np.ndarray) -> list[BallCandidate]: ...


class YoloBallDetector:
    """A YOLO model trained only on the ball.

    The frame is given to it at 1920 pixels wide. At the usual 1280 the ball shrinks
    to about 7 pixels, and the model misses it more often.
    """

    def __init__(
        self,
        weights: Path,
        device: str | None = None,
        image_size: int = 1920,
        min_confidence: float = 0.3,
    ) -> None:
        self._model = load_yolo(weights)
        if "ball" not in self._model.names.values():
            raise ValueError(f"{weights} has no ball class: {self._model.names}")
        self._classes = [i for i, name in self._model.names.items() if name == "ball"]
        self._device = device
        self._image_size = image_size
        self._min_confidence = min_confidence

    def detect(self, frame: np.ndarray) -> list[BallCandidate]:
        result = self._model.predict(
            frame,
            classes=self._classes,
            conf=self._min_confidence,
            imgsz=self._image_size,
            device=self._device,
            verbose=False,
        )[0]
        candidates = []
        for box in result.boxes:
            x, y, _, _ = box.xywh[0].tolist()
            candidates.append(BallCandidate(x, y, float(box.conf)))
        return candidates


def choose_ball_path(
    candidates: list[list[BallCandidate]], fps: float, frame_width: int
) -> list[BallPosition | None]:
    """Pick at most one candidate per frame, then fill the short gaps between them.

    `candidates` holds one list per frame, and so does the result.
    """
    path = _best_path(candidates, fps, frame_width)
    pieces = _split_at_gaps(path, max_gap=round(MAX_GAP_SECONDS * fps))

    positions: list[BallPosition | None] = [None] * len(candidates)
    for piece in pieces:
        if len(piece) < MIN_PIECE_SECONDS * fps:
            continue
        for frame, ball in piece:
            positions[frame] = BallPosition(ball.x, ball.y, ball.confidence)
        for (start, before), (end, after) in zip(piece, piece[1:], strict=False):
            for frame in range(start + 1, end):
                progress = (frame - start) / (end - start)
                positions[frame] = BallPosition(
                    before.x + progress * (after.x - before.x),
                    before.y + progress * (after.y - before.y),
                    confidence=None,
                )
    return positions


Step = tuple[int, BallCandidate]  # (frame number, the candidate chosen in it)


def _best_path(candidates: list[list[BallCandidate]], fps: float, frame_width: int) -> list[Step]:
    """Find the physically possible path with the highest total confidence.

    This is dynamic programming, the same idea as "longest increasing subsequence": the
    best path ending at a candidate is that candidate plus the best path ending at any
    earlier candidate the ball could have come from.
    """
    max_step = MAX_SPEED * frame_width / fps
    slack = POSITION_ERROR * frame_width

    steps = [(frame, ball) for frame, balls in enumerate(candidates) for ball in balls]
    if not steps:
        return []
    totals: list[float] = []
    previous: list[int | None] = []
    for frame, ball in steps:
        best_total, best_index = 0.0, None
        for index, (other_frame, other) in enumerate(steps[: len(totals)]):
            if totals[index] <= best_total or other_frame == frame:
                continue
            distance = hypot(ball.x - other.x, ball.y - other.y)
            if distance <= max_step * (frame - other_frame) + slack:
                best_total, best_index = totals[index], index
        totals.append(best_total + ball.confidence)
        previous.append(best_index)

    path = []
    current: int | None = max(range(len(steps)), key=totals.__getitem__)
    while current is not None:
        path.append(steps[current])
        current = previous[current]
    return path[::-1]


def _split_at_gaps(path: list[Step], max_gap: int) -> list[list[Step]]:
    """Cut the path wherever more than `max_gap` frames in a row have no ball."""
    pieces: list[list[Step]] = []
    for step in path:
        if pieces and step[0] - pieces[-1][-1][0] - 1 <= max_gap:
            pieces[-1].append(step)
        else:
            pieces.append([step])
    return pieces
