"""Draw tracked objects on a frame."""

import cv2
import numpy as np

from football_analyzer.tracking import Role, TrackedObject

# OpenCV colors are (blue, green, red).
COLOR_BY_ROLE = {
    Role.PLAYER: (255, 191, 0),
    Role.GOALKEEPER: (147, 20, 255),
    Role.REFEREE: (0, 215, 255),
    Role.BALL: (255, 255, 255),
}


def draw_objects(frame: np.ndarray, objects: list[TrackedObject]) -> np.ndarray:
    """Return a copy of the frame with a box, and an id where there is one, per object."""
    canvas = frame.copy()
    for obj in objects:
        left, top, right, bottom = (round(value) for value in obj.box)
        color = COLOR_BY_ROLE[obj.role]
        cv2.rectangle(canvas, (left, top), (right, bottom), color, thickness=2)
        if obj.role is not Role.BALL and obj.track_id is not None:
            cv2.putText(
                canvas,
                str(obj.track_id),
                (left, max(top - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
    return canvas
