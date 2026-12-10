"""Oriented graph and lazy reverse shortest-path heuristics."""

from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Iterable
from heapq import heappop, heappush
from math import inf, isfinite

from .model import Guidance, YX

HEADINGS = ((0, 1), (1, 0), (0, -1), (-1, 0))
INF = 1 << 30
ACTION_INDEX = {name: index for index, name in enumerate("FRCW")}


class OrientedGrid:
    def __init__(self, free_cells: Iterable[YX]) -> None:
        self.cells = sorted(set(free_cells))
        self.index = {cell: i for i, cell in enumerate(self.cells)}
        self.n_cells = len(self.cells)
        self.to_node: list[tuple[int, int, int, int]] = []
        self.fwd_edges: list[tuple[int, ...]] = []
        for cell_id, (y, x) in enumerate(self.cells):
            base = 4 * cell_id
            for heading, (dy, dx) in enumerate(HEADINGS):
                dst = self.index.get((y + dy, x + dx))
                forward = -1 if dst is None else 4 * dst + heading
                right, left = (heading + 1) % 4, (heading - 1) % 4
                self.to_node.append(
                    (forward, base + right, base + left, base + heading)
                )
                if dst is None:
                    self.fwd_edges.append(())
                else:
                    # Mask 51 reserves the motion, its reverse, and the side exits.
                    edges = [self.edge_id(cell_id, dst), self.edge_id(dst, cell_id)]
                    dst_y, dst_x = self.cells[dst]
                    for turn in (right, left):
                        side_y, side_x = HEADINGS[turn]
                        exit_cell = self.index.get((dst_y + side_y, dst_x + side_x))
                        if exit_cell is not None:
                            edges.append(self.edge_id(dst, exit_cell))
                    self.fwd_edges.append(tuple(edges))

    def cell_yx(self, node: int) -> YX:
        return self.cells[node // 4]

    def node(self, cell: YX, heading: int) -> int:
        return self.index[cell] * 4 + heading

    def edge_id(self, start: int, finish: int) -> int:
        return start * self.n_cells + finish


class HeuristicMatrix:
    def __init__(
        self, grid: OrientedGrid, action_weight: int, guidance: Guidance | None
    ) -> None:
        self.grid = grid
        self.weight = action_weight
        self.guidance = guidance
        self._rows: dict[int, list[int | float]] = {}
        self._packed_rows: dict[int, array] = {}
        self.reverse_forward = [-1] * len(grid.to_node)
        for node, (forward, *_rest) in enumerate(grid.to_node):
            if forward >= 0:
                self.reverse_forward[forward] = node

    def row(self, target: int) -> list[int | float]:
        if target not in self._rows:
            source = range(4 * target, 4 * target + 4)
            self._rows[target] = (
                self._bfs(source) if self.guidance is None else self._dijkstra(source)
            )
        return self._rows[target]

    def packed_row(self, target: int) -> array:
        if target not in self._packed_rows:
            self._packed_rows[target] = array("d", self.row(target))
        return self._packed_rows[target]

    def _bfs(self, source: range) -> list[int | float]:
        distance = [INF] * len(self.reverse_forward)
        for node in source:
            distance[node] = 0
        queue = deque(source)
        while queue:
            node = queue.popleft()
            next_distance = distance[node] + 1
            _, right, left, _ = self.grid.to_node[node]
            for pred in (self.reverse_forward[node], left, right):
                if pred >= 0 and distance[pred] > next_distance:
                    distance[pred] = next_distance
                    queue.append(pred)
        return [step * self.weight if step < INF else INF for step in distance]

    def _dijkstra(self, source: range) -> list[int | float]:
        assert self.guidance is not None
        distance = [inf] * len(self.reverse_forward)
        queue = [(0.0, node) for node in source]
        for node in source:
            distance[node] = 0.0
        weight = float(self.weight)
        while queue:
            current, node = heappop(queue)
            if current > distance[node]:
                continue
            _, right, left, _ = self.grid.to_node[node]
            pred = self.reverse_forward[node]
            if pred >= 0:
                edge = self.guidance.weight_yx(
                    self.grid.cell_yx(pred), self.grid.cell_yx(node)
                )
                if isfinite(edge):
                    value = current + weight * edge
                    if value < distance[pred]:
                        distance[pred] = value
                        heappush(queue, (value, pred))
            for pred in (left, right):
                value = current + weight
                if value < distance[pred]:
                    distance[pred] = value
                    heappush(queue, (value, pred))
        return [value if value < inf else INF for value in distance]
