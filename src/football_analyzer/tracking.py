"""Find the people in each frame, and keep a stable id for each of them."""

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


@dataclass(frozen=True)
class TrackedPerson:
    """One person in one frame. `box` is (left, top, right, bottom) in pixels."""

    track_id: int
    role: Role
    box: tuple[float, float, float, float]
    confidence: float


class PersonTracker(Protocol):
    """Anything that turns a frame into tracked people. Tests use a fake one."""

    def track(self, frame: np.ndarray) -> list[TrackedPerson]: ...


# The football model names its classes after our roles. General-purpose YOLO models
# are trained on COCO, which only knows "person".
ROLE_BY_CLASS_NAME = {
    "player": Role.PLAYER,
    "goalkeeper": Role.GOALKEEPER,
    "referee": Role.REFEREE,
    "person": Role.PLAYER,
}


def load_yolo(weights: Path) -> Any:
    # Ultralytics limits itself to one CPU core unless this is set before the import.
    os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 1))
    # Imported here because it loads PyTorch, which takes seconds.
    from ultralytics import YOLO

    return YOLO(str(weights))


def roles_by_class_id(class_names: dict[int, str]) -> dict[int, Role]:
    """Map a model's class ids to roles, dropping classes we don't need (e.g. "ball")."""
    return {
        class_id: ROLE_BY_CLASS_NAME[name]
        for class_id, name in class_names.items()
        if name in ROLE_BY_CLASS_NAME
    }


class YoloPersonTracker:
    """YOLO finds people in each frame; ByteTrack links them between frames.

    An instance remembers the previous frames, so use a new one for each video.
    """

    def __init__(
        self,
        weights: Path,
        device: str | None = None,
        image_size: int = 1280,
        min_confidence: float = 0.25,
    ) -> None:
        self._model = load_yolo(weights)
        self._roles = roles_by_class_id(self._model.names)
        if not self._roles:
            raise ValueError(f"{weights} has no player classes: {self._model.names}")
        self._device = device
        self._image_size = image_size
        self._min_confidence = min_confidence

    def track(self, frame: np.ndarray) -> list[TrackedPerson]:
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
            TrackedPerson(
                track_id=int(box.id),
                role=self._roles[int(box.cls)],
                box=tuple(box.xyxy[0].tolist()),
                confidence=float(box.conf),
            )
            for box in result.boxes
            if box.id is not None
        ]
