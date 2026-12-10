"""Concurrent CUDA solver instances and persistent planning state.

Run with EPIBTX_TEST_CUDA=1 on a machine with the native library and GPU.
Each solver owns its workspace; comparisons use fresh sequential instances of
the same implementation so they test isolation without a timing benchmark.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from threading import Barrier

import pytest

from gpu_epibtx import AgentState, CudaEpibtxSolver, EpibtxConfig

pytestmark = pytest.mark.skipif(
    os.environ.get("EPIBTX_TEST_CUDA") != "1",
    reason="set EPIBTX_TEST_CUDA=1 for same-device CUDA concurrency checks",
)


def test_large_grid_reservation_table():
    cells = _grid(64, 64)
    planner = CudaEpibtxSolver(cells, EpibtxConfig(depth=3, time_budget_s=10.0))
    agents = [
        AgentState("east", (0, 0), 0, (0, 63)),
        AgentState("west", (63, 63), 2, (63, 0)),
    ]
    assert planner.plan(agents) == {"east": ["F"] * 3, "west": ["F"] * 3}
    assert not planner.last_stats.timed_out


def _grid(width: int, height: int) -> list[tuple[int, int]]:
    return [(y, x) for y in range(height) for x in range(width)]


def _snapshot(solver: CudaEpibtxSolver, agents: list[AgentState]):
    horizons = solver.plan(agents)
    stats = asdict(solver.last_stats)
    assert not stats["timed_out"]
    # Elapsed times and CUDA timing extras depend on scheduling. Search output,
    # counters, score and persistent state must be deterministic per instance.
    for key in ("construct_ms", "lns_ms", "extra"):
        stats.pop(key)
    state = (
        solver._consec_all_wait,
        dict(solver._consec_wait),
        solver._last_forced,
        solver._rng.getstate(),
    )
    return horizons, stats, state


def _assert_same_trace(actual, expected) -> None:
    assert len(actual) == len(expected)
    for observed, baseline in zip(actual, expected, strict=True):
        observed_horizons, observed_stats, observed_state = observed
        expected_horizons, expected_stats, expected_state = baseline
        assert observed_horizons == expected_horizons
        assert observed_state == expected_state
        score = observed_stats["score"]
        reference_score = expected_stats["score"]
        assert math.isclose(score, reference_score, rel_tol=1e-7, abs_tol=1e-6)
        assert {
            key: value for key, value in observed_stats.items() if key != "score"
        } == {key: value for key, value in expected_stats.items() if key != "score"}


def test_distinct_workspaces_plan_concurrently_on_one_device():
    cells = _grid(8, 4)
    configs = [
        EpibtxConfig(depth=depth, lns="off", time_budget_s=10.0)
        for depth in (1, 2, 3, 4)
    ]
    batches = [
        [
            AgentState(f"r{i}", (i, 0), 0, (i, 7)),
            AgentState(f"s{i}", (i, 7), 2, (i, 0)),
        ]
        for i in range(4)
    ]
    expected = [
        _snapshot(CudaEpibtxSolver(cells, cfg), agents)
        for cfg, agents in zip(configs, batches, strict=True)
    ]
    solvers = [CudaEpibtxSolver(cells, cfg) for cfg in configs]
    assert len({id(solver._cuda) for solver in solvers}) == len(solvers)
    start = Barrier(len(solvers))

    def plan_one(index: int):
        start.wait(timeout=10)
        return _snapshot(solvers[index], batches[index])

    with ThreadPoolExecutor(max_workers=len(solvers)) as workers:
        actual = list(workers.map(plan_one, range(len(solvers))))
    _assert_same_trace(actual, expected)


def test_parallel_multiboundary_state_matches_sequential_instances():
    cases = [
        (
            _grid(3, 2),
            EpibtxConfig(
                lns="off",
                time_budget_s=10.0,
                force_rotate_all_wait=1,
                force_rotate_per_agent=1,
            ),
            [
                AgentState("a", (1, 1), 2, (1, 0)),
                AgentState("b", (1, 0), 3, (0, 0)),
            ],
        ),
        (
            _grid(7, 3),
            EpibtxConfig(lns="sweep", lns_seed=177, time_budget_s=10.0),
            [
                AgentState("a", (0, 0), 0, (0, 6), inherited="FFF"),
                AgentState("b", (0, 4), 2, (0, 0)),
                AgentState("c", (2, 3), 0, (2, 6)),
            ],
        ),
    ]
    sequential = [CudaEpibtxSolver(cells, cfg) for cells, cfg, _ in cases]
    expected = [
        [_snapshot(solver, agents) for _ in range(6)]
        for solver, (_, _, agents) in zip(sequential, cases, strict=True)
    ]
    parallel = [CudaEpibtxSolver(cells, cfg) for cells, cfg, _ in cases]
    boundary = Barrier(len(parallel))

    def run_boundaries(index: int):
        solver = parallel[index]
        agents = cases[index][2]
        trace = []
        for _ in range(6):
            boundary.wait(timeout=10)
            trace.append(_snapshot(solver, agents))
        return trace

    with ThreadPoolExecutor(max_workers=len(parallel)) as workers:
        actual = list(workers.map(run_boundaries, range(len(parallel))))
    for observed, baseline in zip(actual, expected, strict=True):
        _assert_same_trace(observed, baseline)
    assert any(entry[1]["forced_rotation"] for entry in expected[0])
    assert any(entry[1]["lns_sweeps"] for entry in expected[1])


def test_exclusive_and_configuration_state_do_not_leak_between_solvers():
    cells = _grid(6, 2)
    blocked_cfg = EpibtxConfig(depth=2, lns="off", time_budget_s=10.0)
    open_cfg = EpibtxConfig(depth=3, lns="off", time_budget_s=10.0)
    blocked_agents = [AgentState("visitor", (0, 0), 0, (0, 5))]
    open_agents = [AgentState("visitor", (1, 0), 0, (1, 5))]

    reference_blocked = CudaEpibtxSolver(cells, blocked_cfg)
    reference_blocked.set_exclusive_cells({(0, 1): "other"})
    reference_open = CudaEpibtxSolver(cells, open_cfg)
    expected_blocked = _snapshot(reference_blocked, blocked_agents)
    expected_open = _snapshot(reference_open, open_agents)

    blocked = CudaEpibtxSolver(cells, blocked_cfg)
    opened = CudaEpibtxSolver(cells, open_cfg)
    blocked.set_exclusive_cells({(0, 1): "other"})
    start = Barrier(2)

    def run(solver, agents):
        start.wait(timeout=10)
        return _snapshot(solver, agents)

    with ThreadPoolExecutor(max_workers=2) as workers:
        blocked_future = workers.submit(run, blocked, blocked_agents)
        open_future = workers.submit(run, opened, open_agents)
        observed_blocked = blocked_future.result()
        observed_open = open_future.result()
    _assert_same_trace([observed_blocked], [expected_blocked])
    _assert_same_trace([observed_open], [expected_open])
    assert len(observed_blocked[0]["visitor"]) <= blocked_cfg.depth
    assert len(observed_open[0]["visitor"]) <= open_cfg.depth

    # Replacing one instance's map cannot change another instance's next plan.
    blocked.set_exclusive_cells({})
    reference_open_next = _snapshot(reference_open, open_agents)
    observed_open_next = _snapshot(opened, open_agents)
    _assert_same_trace([observed_open_next], [reference_open_next])
