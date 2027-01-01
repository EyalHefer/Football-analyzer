"""Draw the analysis of a frame on top of it."""

import cv2
import numpy as np

from football_analyzer.analysis import FrameAnalysis, Person
from football_analyzer.opened import OpenedSpace
from football_analyzer.pitch import convert
from football_analyzer.teams import Team
from football_analyzer.tracking import Role

# OpenCV colors are (blue, green, red).
COLOR_BY_TEAM = {Team.A: (60, 60, 255), Team.B: (255, 191, 0)}
REFEREE_COLOR = (0, 215, 255)
UNKNOWN_COLOR = (170, 170, 170)
BALL_COLOR = (255, 255, 255)
BALL_RADIUS = 14
OPENED_COLOR = (0, 230, 255)
OPENED_STRENGTH = 0.45  # how much of the color is mixed into the grass
# In meters per second. Slower than this is walking or standing, and gets no arrow.
RUNNING_SPEED = 2.0


def person_color(person: Person) -> tuple[int, int, int]:
    if person.role is Role.REFEREE:
        return REFEREE_COLOR
    return UNKNOWN_COLOR if person.team is None else COLOR_BY_TEAM[person.team]


def place_in_one_second(person: Person) -> tuple[float, float] | None:
    """Where a runner will be, in meters, if they keep going. None if they aren't running."""
    if person.position is None or person.velocity is None or person.speed is None:
        return None
    if person.speed < RUNNING_SPEED:
        return None
    return person.position[0] + person.velocity[0], person.position[1] + person.velocity[1]


def marked_people(analysis: FrameAnalysis) -> list[tuple[Person, Person]]:
    """List each defender together with the opponent they mark."""
    by_id = {person.track_id: person for person in analysis.people}
    return [
        (person, by_id[person.marking])
        for person in analysis.people
        if person.marking is not None and person.marking in by_id
    ]


def draw_frame(frame: np.ndarray, analysis: FrameAnalysis) -> np.ndarray:
    """Return a copy of the frame with a box and id per person, and a circle on the ball.

    Runners get an arrow that ends where they will be in one second if they keep going.
    A line in the defender's color joins the feet of a defender and the opponent they mark.

    Space that a defender left open is painted on the grass, with a white arrow from the
    place they left, and a thick box around an opponent who runs into it.

    The circle is thick where the ball was detected and thin where it was filled in.
    """
    canvas = frame.copy()
    to_pixels = None if analysis.to_pitch is None else np.linalg.inv(analysis.to_pitch)
    if to_pixels is not None:
        for space in analysis.opened:
            _draw_opened_space(canvas, space, analysis.people, to_pixels)
    for defender, opponent in marked_people(analysis):
        cv2.line(canvas, _feet(defender), _feet(opponent), person_color(defender), 3, cv2.LINE_AA)
    for person in analysis.people:
        left, top, right, bottom = (round(value) for value in person.box)
        color = person_color(person)
        cv2.rectangle(canvas, (left, top), (right, bottom), color, thickness=2)
        target = place_in_one_second(person)
        if to_pixels is not None and target is not None:
            ends = convert(to_pixels, np.array([person.position, target]))
            start, end = ((round(x), round(y)) for x, y in ends.tolist())
            cv2.arrowedLine(canvas, start, end, color, 2, cv2.LINE_AA, tipLength=0.25)
        label = str(person.track_id)
        if person.role is Role.GOALKEEPER:
            label += " GK"
        position = (left, max(top - 6, 12))
        cv2.putText(canvas, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    if analysis.ball is not None:
        center = (round(analysis.ball.x), round(analysis.ball.y))
        thickness = 1 if analysis.ball.confidence is None else 3
        cv2.circle(canvas, center, BALL_RADIUS, BALL_COLOR, thickness, cv2.LINE_AA)
    return canvas


def _draw_opened_space(
    canvas: np.ndarray, space: OpenedSpace, people: list[Person], to_pixels: np.ndarray
) -> None:
    # Ten pixels per meter and a blur turn the squares into an area with smooth edges.
    squares = cv2.resize(space.squares.astype(np.uint8) * 255, None, fx=10, fy=10)
    squares = cv2.GaussianBlur(squares, (0, 0), 8)
    size = (canvas.shape[1], canvas.shape[0])
    area = cv2.warpPerspective(squares, to_pixels @ np.diag([0.1, 0.1, 1.0]), size) > 127
    mixed = canvas[area] * (1 - OPENED_STRENGTH) + np.array(OPENED_COLOR) * OPENED_STRENGTH
    canvas[area] = mixed.astype(np.uint8)
    for person in people:
        if person.track_id == space.defender:
            x, y = convert(to_pixels, np.array([space.place]))[0].tolist()
            cv2.arrowedLine(
                canvas,
                (round(x), round(y)),
                _feet(person),
                BALL_COLOR,
                2,
                cv2.LINE_AA,
                tipLength=0.1,
            )
        if person.track_id == space.runner:
            left, top, right, bottom = (round(value) for value in person.box)
            cv2.rectangle(canvas, (left - 5, top - 5), (right + 5, bottom + 5), OPENED_COLOR, 4)


def _feet(person: Person) -> tuple[int, int]:
    left, _, right, bottom = person.box
    return round((left + right) / 2), round(bottom)
