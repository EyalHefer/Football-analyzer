"""Choose one option per frame without jumping back and forth."""

import numpy as np


def steadiest_choice(costs: np.ndarray, change_cost: float) -> list[int]:
    """Pick one column per row so that the picked costs and the changes are cheapest in total.

    Rows are frames and columns are the options. This is dynamic programming, like the
    ball's path: the cheapest way to end a row in some column either stays in that column,
    or changes to it from the cheapest column of the row before.
    """
    totals = costs[0]
    came_from = []
    for row in costs[1:]:
        cheapest = int(totals.argmin())
        after_change = totals[cheapest] + change_cost
        came_from.append(np.where(totals <= after_change, np.arange(len(totals)), cheapest))
        totals = np.minimum(totals, after_change) + row

    choices = [int(totals.argmin())]
    for sources in reversed(came_from):
        choices.append(int(sources[choices[-1]]))
    return choices[::-1]
