"""Host orchestration for the CUDA EPiBTx search."""

from __future__ import annotations

import logging
import math
import random
import time
from array import array
from collections.abc import Mapping, Sequence
from threading import Lock

from ._grid import ACTION_INDEX, INF, HeuristicMatrix, OrientedGrid
from ._native import Agent, Double, Int, Node, Parameters, Workspace
from ._operations import operation_pool, relative_state
from .model import (
    AgentOffGraphError,
    AgentState,
    EpibtxConfig,
    Guidance,
    SolveStats,
    YX,
)

logger = logging.getLogger(__name__)
WAIT = "W"
_EPS = 1e-9
_ACTIONS = Int * 4
_MAX_INT = (1 << 31) - 1
_MAX_NS = (1 << 64) - 1


class CudaEpibtxSolver:
    """Use CUDA for candidate preparation, construction and LNS."""

    def __init__(
        self, free_cells: Sequence[YX], config: EpibtxConfig, *, device: int = 0
    ) -> None:
        self.config = config
        self.grid = OrientedGrid(free_cells)
        self.guidance: Guidance | None = None
        self.hm = HeuristicMatrix(self.grid, config.action_weight, self.guidance)
        self.pool = operation_pool(config.depth)
        self._lock = Lock()
        self.exclusive: dict[YX, str] = {}
        self._rng = random.Random(config.lns_seed)
        self._consec_all_wait = 0
        self._consec_wait: dict[str, int] = {}
        self._last_forced = -1
        self.last_stats = SolveStats()
        self._cuda = Workspace(device)
        actions = [ACTION_INDEX[action] for op in self.pool.ops for action in op]
        self._actions = (Int * len(actions))(*actions)
        self._op_indices = {op: i for i, op in enumerate(self.pool.ops)}
        self._op_states = {
            relative_state(op): i for i, op in reversed(tuple(enumerate(self.pool.ops)))
        }
        self._encoded_grid = None
        self._encoded_guidance = None
        self._nodes = None
        self._reservation_slots = 0
        logger.info(
            "epibtx_cuda_ready device=%s depth=%d", self._cuda.device, config.depth
        )

    def set_free_cells(self, free_cells: Sequence[YX]) -> None:
        cells = sorted(set(free_cells))
        with self._lock:
            if cells != self.grid.cells:
                self.grid = OrientedGrid(cells)
                self.hm = HeuristicMatrix(
                    self.grid, self.config.action_weight, self.guidance
                )

    def set_guidance(self, graph: Guidance | None) -> bool:
        graph = graph if graph is not None and not graph.is_empty else None
        with self._lock:
            old_version = self.guidance.version if self.guidance is not None else None
            new_version = graph.version if graph is not None else None
            if old_version == new_version:
                return False
            self.guidance = graph
            self.hm = HeuristicMatrix(self.grid, self.config.action_weight, graph)
            return True

    def set_exclusive_cells(self, cells: Mapping[YX, str]) -> None:
        with self._lock:
            self.exclusive = dict(cells)

    def reset_state(self) -> None:
        """Start a new planning episode on the current grid and guidance."""
        with self._lock:
            self._rng.seed(self.config.lns_seed)
            self._consec_all_wait = 0
            self._consec_wait.clear()
            self._last_forced = -1
            self.last_stats = SolveStats()

    def _encode_grid(self):
        if (
            self._encoded_grid is not self.grid
            or self._encoded_guidance is not self.guidance
        ):
            grid = self.grid
            resources: dict[int, int] = {}
            nodes = []
            for transitions, edges in zip(grid.to_node, grid.fwd_edges, strict=True):
                registered = [
                    resources.setdefault(edge, grid.n_cells + len(resources))
                    for edge in edges
                ]
                registered.extend([-1] * (4 - len(registered)))
                excess = 0.0
                if self.guidance is not None and transitions[0] >= 0:
                    src = grid.cell_yx(len(nodes))
                    dst = grid.cell_yx(transitions[0])
                    excess = self.config.action_weight * (
                        self.guidance.weight_yx(src, dst) - 1.0
                    )
                nodes.append(
                    Node(_ACTIONS(*transitions), _ACTIONS(*registered), excess)
                )
            self._reservation_slots = (grid.n_cells + len(resources)) * self.pool.depth
            self._nodes = (Node * len(nodes))(*nodes)
            self._encoded_grid = self.grid
            self._encoded_guidance = self.guidance
        return self._nodes

    def plan(self, agents: list[AgentState]) -> dict[str, list[str]]:
        if not agents:
            return {}
        with self._lock:
            run = _CudaSolve(self, agents)
            rng_state = self._rng.getstate() if self.config.lns != "off" else None
            try:
                horizons = run.run()
            except BaseException:
                if rng_state is not None:
                    self._rng.setstate(rng_state)
                raise
            self.last_stats = run.stats
            return horizons


class _CudaSolve:
    """Collect the input and drive the ordered CUDA passes."""

    def __init__(self, solver: CudaEpibtxSolver, agents: list[AgentState]) -> None:
        self.cuda_solver = solver
        self.cfg = solver.config
        self.pool = solver.pool
        self.grid = solver.grid
        self.hm = solver.hm
        self.agents = agents
        self.n = len(agents)
        self.depth = self.pool.depth
        self.end_time = time.perf_counter() + self.cfg.time_budget_s
        self.timed_out = False
        self.stats = SolveStats(agents=self.n)
        off_graph = {a.robot: a.cell for a in agents if a.cell not in self.grid.index}
        if off_graph:
            raise AgentOffGraphError(off_graph)
        self.node = [self.grid.node(a.cell, a.heading) for a in agents]
        self.target = [
            self.grid.index.get(a.goal, -1) if a.goal is not None else -1
            for a in agents
        ]
        self.lock = [
            (a.lock or ("F" if a.locked else ""))[: self.depth] for a in agents
        ]
        self.priority = [
            INF * 2 if target < 0 else self.hm.row(target)[node]
            for node, target in zip(self.node, self.target, strict=True)
        ]
        by_priority = sorted(range(self.n), key=lambda r: (self.priority[r], r))
        self.power = [0.0] * self.n
        for rank, r in enumerate(by_priority):
            if self.target[r] >= 0:
                self.power[r] = (
                    (self.n + 1 - rank) / (self.n + 1)
                ) ** self.cfg.power_exponent
        self.order = sorted(range(self.n), key=lambda r: (-self.power[r], -r))
        self.inherited = self._inherited_ops()
        self.forced: tuple[int, str] | None = None
        self.des: list[int] = []

    def _inherited_ops(self) -> list[int]:
        # CUDA checks that the operation is feasible, respects the lock and
        # does not enter a foreign exclusive cell before applying bias.
        inherited = [0] * self.n
        if self.cfg.op_inherit:
            for r, agent in enumerate(self.agents):
                if agent.inherited:
                    text = (agent.inherited + WAIT * self.depth)[: self.depth]
                    index = self.cuda_solver._op_indices.get(text)
                    if index is None:
                        index = self.cuda_solver._op_states.get(relative_state(text), 0)
                    inherited[r] = index
        return inherited

    def _remaining_ns(self) -> int:
        seconds = self.end_time - time.perf_counter()
        if seconds <= 0:
            return 0
        if not math.isfinite(seconds) or seconds >= _MAX_NS / 1e9:
            return _MAX_NS
        return int(seconds * 1e9)

    def _update_force_rotation(self) -> tuple[int, str] | None:
        solver = self.cuda_solver
        first = [self.pool.ops[op][0] for op in self.des]
        if all(first[r] == WAIT for r in range(self.n) if self.target[r] >= 0):
            solver._consec_all_wait += 1
        else:
            solver._consec_all_wait = 0
        for r, agent in enumerate(self.agents):
            solver._consec_wait[agent.robot] = (
                solver._consec_wait.get(agent.robot, 0) + 1 if first[r] == WAIT else 0
            )

        def forceable(r: int) -> bool:
            return self.target[r] >= 0 and not self.lock[r] and self.priority[r] > 0

        forced = None
        longest = self.cfg.force_rotate_per_agent
        for r, agent in enumerate(self.agents):
            waits = solver._consec_wait[agent.robot]
            if waits > longest and forceable(r):
                forced, longest = r, waits
        if forced is None and solver._consec_all_wait > self.cfg.force_rotate_all_wait:
            for offset in range(1, self.n + 1):
                r = (solver._last_forced + offset) % self.n
                if forceable(r):
                    forced = r
                    break
        if forced is None:
            return None

        _, right, left, _ = self.grid.to_node[self.node[forced]]
        row = self.hm.row(self.target[forced])
        right_open = self.grid.to_node[right][0] >= 0
        left_open = self.grid.to_node[left][0] >= 0
        solver._consec_all_wait = 0
        if not (right_open or left_open):
            return None
        solver._last_forced = forced
        solver._consec_wait[self.agents[forced].robot] = 0
        action = (
            "R" if right_open and (not left_open or row[right] <= row[left]) else "C"
        )
        return forced, action

    def _prepare(self) -> None:
        solver = self.cuda_solver
        nodes = solver._encode_grid()
        encoded = []
        locks = []
        rows = array("d")
        offsets = {}
        n_ops = len(self.pool)
        if (
            max(
                self.n * n_ops,
                solver._reservation_slots,
                self.n * self.depth,
                n_ops * self.depth,
            )
            > _MAX_INT
        ):
            raise OverflowError("EPiBTx CUDA input exceeds int32 index capacity")
        for r, node in enumerate(self.node):
            # Python's CPU implementation accepts negative list indices.
            if node < 0:
                node += len(nodes)
            if not 0 <= node < len(nodes):
                raise IndexError("EPiBTx agent node index outside the grid")
            target = self.target[r]
            offset = -1
            if target >= 0:
                if target not in offsets:
                    offsets[target] = len(rows)
                    rows.extend(self.hm.packed_row(target))
                offset = offsets[target]
                if offset + len(nodes) > _MAX_INT:
                    raise OverflowError(
                        "EPiBTx CUDA heuristic rows exceed int32 index capacity"
                    )
            prefix = self.lock[r]
            padded = prefix.ljust(self.depth, WAIT)
            hold = -1
            if prefix and self.cfg.locked_seed == "hold":
                hold = solver._op_indices.get(padded, -1)
            locks.extend(ACTION_INDEX.get(action, -1) for action in padded)
            encoded.append(
                Agent(
                    node,
                    target,
                    offset,
                    len(prefix),
                    self.inherited[r],
                    hold,
                    self.priority[r],
                    self.power[r],
                )
            )

        owners = {agent.robot: r for r, agent in enumerate(self.agents)}
        # Use a separate sentinel for an exclusive owner absent from the solve.
        exclusive = [
            owners.get(solver.exclusive[cell], -2) if cell in solver.exclusive else -1
            for cell in self.grid.cells
        ]
        cfg = Parameters(
            self.n,
            n_ops,
            self.depth,
            self.grid.n_cells,
            solver._reservation_slots,
            solver.guidance is not None,
            self.cfg.op_inherit,
            min(max(self.cfg.wait_retry_passes, 0), _MAX_INT),
            min(max(self.cfg.revisit, 0), _MAX_INT),
            self.cfg.inherit_bonus,
        )
        solver._cuda.prepare(
            cfg,
            (Agent * self.n)(*encoded),
            nodes,
            solver._actions,
            (Int * len(locks))(*locks),
            (Int * len(exclusive))(*exclusive),
            (Double * len(rows)).from_buffer(rows),
            (Int * self.n)(*self.order),
        )

    def run(self) -> dict[str, list[str]]:
        cuda = self.cuda_solver._cuda
        start = time.perf_counter()
        self._prepare()
        prepared_at = time.perf_counter()

        cuda.construct(initial=True, budget_ns=self._remaining_ns())
        desires_by_pass = [list(cuda.des)]
        self.stats.passes = 1
        prev = cuda.stats.score
        passes = max(self.cfg.solve_passes, 2 if self.cfg.op_inherit else 1)
        for _ in range(passes - 1):
            budget = self._remaining_ns()
            if not budget:
                self.timed_out = True
                break
            cuda.construct(initial=False, budget_ns=budget)
            desires_by_pass.append(list(cuda.des))
            self.stats.passes += 1
            if cuda.stats.score <= prev + _EPS:
                break
            prev = cuda.stats.score
        constructed_at = time.perf_counter()

        if self.cfg.lns != "off":
            order = list(self.order)
            while self._remaining_ns():
                self.cuda_solver._rng.shuffle(order)
                before = cuda.stats.score
                cuda.sweep(order, self._remaining_ns())
                self.stats.lns_sweeps += 1
                if cuda.stats.score <= before + _EPS:
                    break
            else:
                self.timed_out = True
        end = time.perf_counter()

        # Rotation bookkeeping depends on each completed construction pass.
        # Replay it after CUDA completes so a failed launch cannot advance it.
        for desires in desires_by_pass:
            self.des = desires
            self.forced = self._update_force_rotation()
        self.des = list(cuda.des)
        stats = self.stats
        stats.construct_ms = (constructed_at - start) * 1000.0
        stats.lns_ms = (end - constructed_at) * 1000.0
        stats.pushes = cuda.stats.pushes
        stats.lns_accepts = cuda.stats.accepts
        stats.skipped = cuda.stats.skipped
        stats.score = cuda.stats.score
        stats.timed_out = self.timed_out or bool(cuda.stats.timed_out)
        stats.waits = self.des.count(0)
        stats.extra["cuda_prepare_ms"] = (prepared_at - start) * 1000.0
        stats.extra["cuda_search_ms"] = cuda.stats.kernel_ns / 1e6

        horizons: dict[str, list[str]] = {}
        for r, agent in enumerate(self.agents):
            actions = list(self.pool.horizon(self.des[r]))
            if self.forced is not None and self.forced[0] == r:
                actions[0] = self.forced[1]
                stats.forced_rotation = agent.robot
            horizons[agent.robot] = actions[len(self.lock[r]) :]
        logger.debug(
            "epibtx_cuda_plan refs=%d agents=%d depth=%d ops=%d prepare_ms=%.3f "
            "gpu_search_ms=%.3f construct_ms=%.3f lns_ms=%.3f passes=%d sweeps=%d "
            "pushes=%d skipped=%d timed_out=%s score=%.9g",
            self.grid.n_cells,
            self.n,
            self.depth,
            len(self.pool),
            stats.extra["cuda_prepare_ms"],
            stats.extra["cuda_search_ms"],
            stats.construct_ms,
            stats.lns_ms,
            stats.passes,
            stats.lns_sweeps,
            stats.pushes,
            stats.skipped,
            stats.timed_out,
            stats.score,
        )
        return horizons
