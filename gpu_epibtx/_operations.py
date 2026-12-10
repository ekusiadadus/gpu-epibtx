"""LoRR operation ordering and geometric equivalence."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import product

from ._grid import HEADINGS
from .model import YX


def relative_state(operation: str) -> tuple[int, tuple[YX, ...]]:
    y = x = heading = 0
    path = []
    for action in operation:
        if action == "F":
            dy, dx = HEADINGS[heading]
            y, x = y + dy, x + dx
        elif action in ("R", "C"):
            heading = (heading + (1 if action == "R" else -1)) % 4
        path.append((y, x))
    return heading, tuple(path)


def _valid(operation: str) -> bool:
    segments = operation.split("F")
    if any(turn in segments[-1] for turn in ("R", "C")):
        return False
    for segment in segments:
        if ("R" in segment and "C" in segment) or segment.count("R") + segment.count(
            "C"
        ) > 2:
            return False
        if "WR" in segment or "WC" in segment:
            return False
    return True


def _weight(operation: str) -> int:
    score = 0
    for remaining, action in enumerate(reversed(operation), 1):
        if action == "F":
            score += 10 * (remaining + 1)
        else:
            score -= remaining * (3 if action == "W" else 2)
    return score


@dataclass(frozen=True, slots=True)
class OperationPool:
    depth: int
    ops: tuple[str, ...]
    horizons: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.ops)

    def horizon(self, index: int) -> str:
        return self.horizons[index]


@cache
def operation_pool(depth: int) -> OperationPool:
    if depth < 1:
        raise ValueError("depth must be >= 1")
    ranked = sorted(
        (
            op
            for actions in product("FRCW", repeat=depth)
            if _valid(op := "".join(actions))
        ),
        key=_weight,
    )
    wait = "W" * depth
    ranked.remove(wait)
    unique = {}
    for op in (wait, *ranked):
        unique.setdefault(relative_state(op), op)
    ops = tuple(unique.values())
    return OperationPool(depth, ops, tuple(op.rstrip("W") or "W" for op in ops))
