"""Inputs and diagnostics for the EPiBTx planning boundary."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isnan
from types import MappingProxyType
from typing import Protocol

YX = tuple[int, int]
Edge = tuple[YX, YX]


@dataclass(frozen=True, slots=True)
class AgentState:
    robot: str
    cell: YX
    heading: int  # East, south, west, north in that order.
    goal: YX | None
    locked: bool = False
    inherited: str | None = None
    lock: str | None = None


@dataclass(frozen=True, slots=True)
class EpibtxConfig:
    depth: int = 3
    revisit: int = 10
    solve_passes: int = 4
    wait_retry_passes: int = 10
    op_inherit: bool = True
    inherit_bonus: float = 24.0
    power_exponent: float = 3.0
    action_weight: int = 2
    lns: str = "sweep"
    time_budget_s: float = 0.2
    force_rotate_all_wait: int = 5
    force_rotate_per_agent: int = 100
    lns_seed: int = 0xC0FFEE
    locked_seed: str = "hold"


@dataclass(slots=True)
class SolveStats:
    agents: int = 0
    construct_ms: float = 0.0
    lns_ms: float = 0.0
    passes: int = 0
    lns_sweeps: int = 0
    lns_accepts: int = 0
    pushes: int = 0
    waits: int = 0
    skipped: int = 0
    forced_rotation: str | None = None
    timed_out: bool = False
    score: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)


class AgentOffGraphError(ValueError):
    def __init__(self, robots: Mapping[str, YX]) -> None:
        self.robots = dict(robots)
        detail = ", ".join(f"{robot}@{cell}" for robot, cell in sorted(robots.items()))
        super().__init__(f"agents outside the free graph: {detail}")


class Guidance(Protocol):
    @property
    def version(self) -> int: ...

    @property
    def is_empty(self) -> bool: ...

    def weight_yx(self, src: YX, dst: YX) -> float: ...


class GuidanceGraph:
    """Directed forward-edge multipliers, keyed by (row, column) cells."""

    __slots__ = ("_weights", "_version")

    def __init__(self, weights: Mapping[Edge, float] | None = None) -> None:
        active = {}
        for (src, dst), value in (weights or {}).items():
            weight = float(value)
            if sum(abs(a - b) for a, b in zip(src, dst, strict=True)) != 1:
                raise ValueError(f"non-adjacent guidance edge: {src} -> {dst}")
            if weight <= 0 or isnan(weight):
                raise ValueError(f"guidance weight must be positive: {weight}")
            if weight != 1.0:
                active[src, dst] = weight
        self._weights = MappingProxyType(active)
        self._version = hash(frozenset(active.items()))

    @property
    def version(self) -> int:
        return self._version

    @property
    def is_empty(self) -> bool:
        return not self._weights

    def weight_yx(self, src: YX, dst: YX) -> float:
        return self._weights.get((src, dst), 1.0)
