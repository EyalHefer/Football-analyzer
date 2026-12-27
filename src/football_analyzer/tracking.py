"""Find the people and the ball in each frame, and keep a stable id for each of them."""

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class Role(Enum):
    PLAYER = "player"
    GOALKEEPER = "goalkeeper"
    REFEREE = "referee"
    BALL = "ball"


@dataclass(frozen=True)
class TrackedObject:
    """One object in one frame. `box` is (left, top, right, bottom) in pixels."""

    role: Role
    box: tuple[float, float, float, float]
    confidence: float
    track_id: int | None


class Tracker(Protocol):
    """Anything that turns a frame into tracked objects. Tests use a fake one."""

    def track(self, frame: np.ndarray) -> list[TrackedObject]: ...


# The football model names its classes after our roles. General-purpose YOLO models
# are trained on COCO, which only knows "person" and "sports ball".
ROLE_BY_CLASS_NAME = {
    "player": Role.PLAYER,
    "goalkeeper": Role.GOALKEEPER,
    "referee": Role.REFEREE,
    "ball": Role.BALL,
    "person": Role.PLAYER,
    "sports ball": Role.BALL,
}


def roles_by_class_id(class_names: dict[int, str]) -> dict[int, Role]:
    """Map a model's class ids to roles, dropping classes we don't need (e.g. "car")."""
    return {
        class_id: ROLE_BY_CLASS_NAME[name]
        for class_id, name in class_names.items()
        if name in ROLE_BY_CLASS_NAME
    }


class YoloTracker:
    """YOLO finds objects in each frame; ByteTrack links them between frames.

    An instance remembers the previous frames, so use a new one for each video.
    """

    def __init__(
        self,
        weights: Path,
        device: str | None = None,
        image_size: int = 1280,
        min_confidence: float = 0.25,
    ) -> None:
        # Ultralytics limits itself to one CPU core unless this is set before the import.
        os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 1))
        # Imported here because it loads PyTorch, which takes seconds.
        from ultralytics import YOLO

        self._model: Any = YOLO(str(weights))
        self._roles = roles_by_class_id(self._model.names)
        if not self._roles:
            raise ValueError(f"{weights} has no player or ball classes: {self._model.names}")
        self._device = device
        self._image_size = image_size
        self._min_confidence = min_confidence

    def track(self, frame: np.ndarray) -> list[TrackedObject]:
        result = self._model.track(
            frame,
            persist=True,  # continue from the previous frame instead of starting over
            tracker="bytetrack.yaml",
            classes=list(self._roles),
            conf=self._min_confidence,
            imgsz=self._image_size,
            device=self._device,
            verbose=False,
        )[0]
        return [
            TrackedObject(
                role=self._roles[int(box.cls)],
                box=tuple(box.xyxy[0].tolist()),
                confidence=float(box.conf),
                track_id=None if box.id is None else int(box.id),
            )
            for box in result.boxes
        ]
