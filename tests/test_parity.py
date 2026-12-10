"""Public API parity between the CUDA EPIBTX solver and the CPU reference.

The fixed cases cover behavior used by the rolling horizon executor. Random
cases are seeded and use a generous deadline so scheduler load is not an
input to the expected plan.
"""

from __future__ import annotations

import logging
import math
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pytest

_reference_src = os.environ.get("EPIBTX_REFERENCE_SRC")
if _reference_src is None:
    pytest.skip(
        "external CPU reference requires EPIBTX_REFERENCE_SRC",
        allow_module_level=True,
    )
_reference_root = Path(_reference_src).expanduser().resolve()
_reference_solver = _reference_root / "domain" / "services" / "epibtx" / "solver.py"
if not _reference_solver.is_file():
    raise RuntimeError(
        f"EPIBTX_REFERENCE_SRC must be a Python source root with "
        f"domain/services/epibtx/solver.py; received {_reference_root}"
    )
sys.path.insert(0, str(_reference_root))

from gpu_epibtx import AgentState as GpuAgentState  # noqa: E402
from gpu_epibtx import EpibtxConfig as GpuEpibtxConfig  # noqa: E402
from gpu_epibtx import CudaEpibtxSolver  # noqa: E402
from domain.services.epibtx.solver import (  # noqa: E402
    AgentOffGraphError,
    AgentState,
    EpibtxConfig,
    EpibtxSolver,
)
from domain.value_objects.grid_cell import GridCell  # noqa: E402
from domain.value_objects.guidance_graph import GuidanceGraph  # noqa: E402

LOG = logging.getLogger(__name__)


def test_shared_solver_serializes_concurrent_boundaries():
    cells = [(y, x) for y in range(4) for x in range(8)]
    cfg = EpibtxConfig(lns="off", time_budget_s=10.0)
    cuda = CudaEpibtxSolver(cells, GpuEpibtxConfig(**asdict(cfg)))
    inputs = [
        [AgentState(f"a{i}", (i % 4, 0), 0, (i % 4, 5 + i % 3))] for i in range(12)
    ]
    expected = [EpibtxSolver(cells, cfg).plan(agents) for agents in inputs]
    converted = [
        [GpuAgentState(**asdict(agent)) for agent in agents] for agents in inputs
    ]
    with ThreadPoolExecutor(max_workers=4) as threads:
        assert list(threads.map(cuda.plan, converted)) == expected


def test_failed_sweep_keeps_state_and_reset_restarts_an_episode(monkeypatch):
    cells = [(0, x) for x in range(6)]
    config = GpuEpibtxConfig(time_budget_s=10.0)
    agents = [GpuAgentState("a", (0, 0), 0, (0, 5))]
    cuda = CudaEpibtxSolver(cells, config)
    reference = CudaEpibtxSolver(cells, config)
    assert cuda.plan(agents) == reference.plan(agents)
    before = cuda.last_stats

    def fail(*_args):
        raise RuntimeError("sweep failed")

    with monkeypatch.context() as patch:
        patch.setattr(cuda._cuda, "sweep", fail)
        with pytest.raises(RuntimeError, match="sweep failed"):
            cuda.plan(agents)
    assert cuda.last_stats is before
    assert cuda._rng.getstate() == reference._rng.getstate()
    assert cuda._consec_wait == reference._consec_wait
    assert cuda.plan(agents) == reference.plan(agents)

    cuda.reset_state()
    assert cuda.last_stats.agents == 0
    fresh = CudaEpibtxSolver(cells, config)
    assert cuda._rng.getstate() == fresh._rng.getstate()
    assert cuda._consec_wait == fresh._consec_wait
    assert cuda.plan(agents) == fresh.plan(agents)


def _grid(width: int, height: int, blocked=()) -> list[tuple[int, int]]:
    return [
        (y, x) for y in range(height) for x in range(width) if (y, x) not in blocked
    ]


def _pair(cells, **overrides):
    cfg = EpibtxConfig(time_budget_s=10.0, **overrides)
    gpu_cfg = GpuEpibtxConfig(**asdict(cfg))
    return EpibtxSolver(cells, cfg), CudaEpibtxSolver(cells, gpu_cfg)


def _same_number(expected: float, actual: float) -> None:
    if math.isnan(expected):
        assert math.isnan(actual)
    elif math.isinf(expected):
        assert actual == expected
    else:
        assert math.isfinite(actual)
        assert math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-6)


def _assert_stats(cpu, cuda, *, allow_timeout=False) -> None:
    expected, actual = cpu.last_stats, cuda.last_stats
    # Wall clock measurements are diagnostic, not deterministic solver output.
    for name in ("construct_ms", "lns_ms"):
        for value in (getattr(expected, name), getattr(actual, name)):
            assert math.isfinite(value) and value >= 0, (name, value)
    for name in (
        "agents",
        "passes",
        "lns_sweeps",
        "lns_accepts",
        "pushes",
        "waits",
        "skipped",
        "forced_rotation",
        "timed_out",
    ):
        assert getattr(actual, name) == getattr(expected, name), (
            name,
            getattr(expected, name),
            getattr(actual, name),
        )
    if not allow_timeout:
        assert not expected.timed_out and not actual.timed_out
    _same_number(expected.score, actual.score)
    for key in expected.extra:
        _same_number(expected.extra[key], actual.extra[key])
    assert actual.extra["cuda_prepare_ms"] >= 0
    assert actual.extra["cuda_search_ms"] > 0


def _plan_pair(cpu, cuda, agents, *, allow_timeout=False):
    expected = cpu.plan(agents)
    gpu_agents = [GpuAgentState(**asdict(agent)) for agent in agents]
    actual = cuda.plan(gpu_agents)
    assert actual == expected
    _assert_stats(cpu, cuda, allow_timeout=allow_timeout)
    LOG.info(
        "parity agents=%d depth=%d cpu_construct_ms=%.3f cuda_construct_ms=%.3f "
        "cpu_lns_ms=%.3f cuda_lns_ms=%.3f",
        len(agents),
        cpu.config.depth,
        cpu.last_stats.construct_ms,
        cuda.last_stats.construct_ms,
        cpu.last_stats.lns_ms,
        cuda.last_stats.lns_ms,
    )
    return expected


@pytest.mark.parametrize("depth", range(1, 6))
def test_depth_one_to_five(depth):
    cpu, cuda = _pair(_grid(7, 4), depth=depth, lns="off")
    agents = [
        AgentState("east", (0, 0), 0, (0, 6)),
        AgentState("west", (1, 6), 2, (1, 0)),
        AgentState("turn", (3, 3), 3, (0, 3)),
    ]
    _plan_pair(cpu, cuda, agents)


@pytest.mark.parametrize("seed", [7, 23, 91])
def test_seeded_dense_fleet_of_one_hundred(seed):
    rng = random.Random(seed)
    cells = _grid(12, 10)
    starts = rng.sample(cells, 100)
    goals = rng.choices(cells, k=100)
    agents = [
        AgentState(f"r{i:03d}", starts[i], rng.randrange(4), goals[i])
        for i in range(100)
    ]
    cpu, cuda = _pair(cells, depth=3, lns="off")
    _plan_pair(cpu, cuda, agents)


def test_guidance_version_empty_and_weighted_edges():
    cells = _grid(6, 2)
    cpu, cuda = _pair(cells, lns="off")
    agents = [
        AgentState("east", (0, 0), 0, (0, 5)),
        AgentState("west", (0, 5), 2, (0, 0)),
    ]
    assert cpu.set_guidance(None) is cuda.set_guidance(None) is False
    assert (
        cpu.set_guidance(GuidanceGraph.empty())
        == cuda.set_guidance(GuidanceGraph.empty())
        is False
    )
    _plan_pair(cpu, cuda, agents)
    weights = {}
    for x in range(5):
        weights[(GridCell(x + 1, 0), GridCell(x, 0))] = 10.0
        weights[(GridCell(x, 1), GridCell(x + 1, 1))] = 10.0
    guided = GuidanceGraph(weights)
    assert cpu.set_guidance(guided) is cuda.set_guidance(guided) is True
    _plan_pair(cpu, cuda, agents)
    equivalent = GuidanceGraph(weights)
    assert cpu.set_guidance(equivalent) is cuda.set_guidance(equivalent) is False
    _plan_pair(cpu, cuda, agents)
    assert cpu.set_guidance(None) is cuda.set_guidance(None) is True
    _plan_pair(cpu, cuda, agents)


def test_disconnected_goals_and_disabled_agents():
    cells = _grid(7, 3, {(y, 3) for y in range(3)})
    cpu, cuda = _pair(cells, lns="off")
    agents = [
        AgentState("unreachable", (1, 0), 0, (1, 6)),
        AgentState("disabled", (2, 0), 0, None),
        AgentState("local", (1, 6), 2, (0, 4)),
    ]
    _plan_pair(cpu, cuda, agents)


@pytest.mark.parametrize(
    "options",
    [
        {"solve_passes": 1, "wait_retry_passes": 0, "op_inherit": False},
        {"solve_passes": 6, "wait_retry_passes": 3, "revisit": 1},
        {
            "action_weight": 4,
            "power_exponent": 1.5,
            "inherit_bonus": 0.0,
            "op_inherit": True,
        },
    ],
)
def test_config_surface(options):
    cpu, cuda = _pair(_grid(6, 3), lns="off", **options)
    agents = [
        AgentState("a", (0, 0), 0, (0, 5), inherited="FFF"),
        AgentState("b", (0, 4), 2, (0, 0)),
        AgentState("c", (2, 3), 3, (1, 3)),
    ]
    _plan_pair(cpu, cuda, agents)


def test_goal_at_current_cell_and_goal_outside_free_graph():
    cells = _grid(4, 2, {(1, 1)})
    cpu, cuda = _pair(cells, lns="off")
    agents = [
        AgentState("arrived", (0, 0), 0, (0, 0)),
        AgentState("missing_goal", (0, 2), 2, (1, 1)),
        AgentState("no_goal", (1, 3), 3, None),
    ]
    _plan_pair(cpu, cuda, agents)


def test_exclusive_cell_replacement_and_foreign_start():
    cpu, cuda = _pair(_grid(6, 2), lns="off")
    agents = [
        AgentState("owner", (1, 0), 0, (0, 2)),
        AgentState("visitor", (0, 0), 0, (0, 5)),
    ]
    for exclusive in ({(0, 1): "owner"}, {(0, 0): "owner"}, {}):
        cpu.set_exclusive_cells(exclusive)
        cuda.set_exclusive_cells(exclusive)
        _plan_pair(cpu, cuda, agents)


@pytest.mark.parametrize("locked_seed", ["hold", "best"])
def test_locked_f_and_ff_seed_modes(locked_seed):
    cpu, cuda = _pair(_grid(7, 2), lns="off", locked_seed=locked_seed)
    agents = [
        AgentState("locked_f", (0, 0), 0, (0, 6), locked=True, inherited="FFF"),
        AgentState("locked_ff", (1, 0), 0, (1, 6), lock="FF", inherited="FFF"),
        AgentState("free", (0, 3), 0, (0, 0)),
    ]
    horizons = _plan_pair(cpu, cuda, agents)
    assert len(horizons["locked_f"]) <= 2
    assert len(horizons["locked_ff"]) <= 1


@pytest.mark.parametrize("locked_seed, expected_skipped", [("hold", 0), ("best", 1)])
def test_locked_seed_known_dead_end_behavior(locked_seed, expected_skipped):
    # CPU reference behavior from test_solver: best seeds the locked robot's
    # continuation first and can leave its neighbor skipped in this corridor.
    cpu, cuda = _pair(_grid(4, 1), lns="off", locked_seed=locked_seed)
    agents = [
        AgentState("locked", (0, 0), 0, (0, 3), locked=True),
        AgentState("neighbor", (0, 2), 0, (0, 0)),
    ]
    _plan_pair(cpu, cuda, agents)
    assert cpu.last_stats.skipped == expected_skipped


@pytest.mark.parametrize("inherit", [False, True])
@pytest.mark.parametrize("lns", ["off", "sweep"])
def test_inheritance_and_lns(inherit, lns):
    cpu, cuda = _pair(_grid(7, 3), op_inherit=inherit, lns=lns, lns_seed=0xC0FFEE)
    agents = [
        AgentState("a", (0, 0), 0, (0, 6), inherited="FFR"),
        AgentState("b", (0, 4), 2, (0, 0), inherited="RFF"),
        AgentState("c", (1, 2), 0, (1, 6), inherited="FFF"),
        AgentState("d", (2, 3), 2, (2, 0)),
    ]
    _plan_pair(cpu, cuda, agents)
    _plan_pair(cpu, cuda, agents)  # persistent RNG advances for sweep


def test_repeated_boundaries_and_forced_rotation():
    cpu, cuda = _pair(
        _grid(3, 2),
        lns="off",
        force_rotate_all_wait=1,
        force_rotate_per_agent=1,
    )
    agents = [
        AgentState("a", (1, 1), 2, (1, 0)),
        AgentState("b", (1, 0), 3, (0, 0)),
    ]
    forced = []
    for _ in range(5):
        _plan_pair(cpu, cuda, agents)
        forced.append(cpu.last_stats.forced_rotation)
    assert "a" in forced  # pinned CPU case; forces a rotation before dispatch


def test_free_cell_rebuild_and_empty_plan():
    cpu, cuda = _pair(_grid(5, 3), lns="off")
    agent = [AgentState("a", (1, 0), 0, (1, 4))]
    before = _plan_pair(cpu, cuda, agent)
    for solver in (cpu, cuda):
        solver.set_free_cells(_grid(5, 3, {(1, 2)}))
    after = _plan_pair(cpu, cuda, agent)
    assert before != after
    assert cpu.plan([]) == cuda.plan([]) == {}


def test_small_state_enumeration_and_path_invariants():
    cells = _grid(3, 2)
    free = set(cells)
    cpu, cuda = _pair(cells, depth=2, lns="off")
    rng = random.Random(2048)
    states = [
        (
            rng.sample(cells, 2),
            rng.choices(cells, k=2),
            (rng.randrange(4), rng.randrange(4)),
        )
        for _ in range(24)
    ]
    # Include every initial heading, plus repeated goals and opposing traffic.
    for heading in range(4):
        states[heading] = ([(0, 0), (0, 1)], [(0, 1), (0, 0)], (heading, heading))
    for starts, goals, headings in states:
        agents = [
            AgentState(f"r{i}", starts[i], headings[i], goals[i]) for i in range(2)
        ]
        horizons = _plan_pair(cpu, cuda, agents)
        for agent in agents:
            y, x = agent.cell
            heading = agent.heading
            for action in (horizons[agent.robot] + ["W"] * 2)[:2]:
                assert action in "FRCW"
                if action == "F":
                    dy, dx = ((0, 1), (1, 0), (0, -1), (-1, 0))[heading]
                    y, x = y + dy, x + dx
                    assert (y, x) in free
                elif action == "R":
                    heading = (heading + 1) % 4
                elif action == "C":
                    heading = (heading - 1) % 4


def test_off_graph_input_reports_robot_and_cell():
    cpu, cuda = _pair([(0, 0), (0, 1)], lns="off")
    agents = [AgentState("outside", (5, 9), 0, None)]
    with pytest.raises(AgentOffGraphError) as cpu_error:
        cpu.plan(agents)
    with pytest.raises(ValueError) as gpu_error:
        cuda.plan([GpuAgentState(**asdict(agent)) for agent in agents])
    assert type(gpu_error.value).__name__ == type(cpu_error.value).__name__
    assert gpu_error.value.robots == cpu_error.value.robots == {"outside": (5, 9)}


def test_zero_time_budget_seeds_without_improvement():
    cfg = EpibtxConfig(lns="off", time_budget_s=0.0)
    agents = [AgentState("a", (0, 0), 0, (0, 3))]
    cpu = EpibtxSolver(_grid(4, 1), cfg)
    cuda = CudaEpibtxSolver(_grid(4, 1), GpuEpibtxConfig(**asdict(cfg)))
    _plan_pair(cpu, cuda, agents, allow_timeout=True)
    assert cpu.last_stats.timed_out


def test_tiny_positive_budget_has_bounded_output():
    cfg = EpibtxConfig(lns="sweep", time_budget_s=1e-9)
    cells = _grid(4, 1)
    agents = [AgentState("a", (0, 0), 0, (0, 3))]
    cpu = EpibtxSolver(cells, cfg)
    cuda = CudaEpibtxSolver(cells, GpuEpibtxConfig(**asdict(cfg)))
    # Both implementations must seed even when the deadline has already
    # elapsed; elapsed-time counters can depend on when that happens.
    _plan_pair(cpu, cuda, agents, allow_timeout=True)
    assert cpu.last_stats.timed_out and cuda.last_stats.timed_out


@pytest.mark.parametrize("depth", range(1, 6))
def test_seeded_stress_across_twenty_live_boundaries(depth):
    rng = random.Random(8760 + depth)
    blocked = set(rng.sample(_grid(21, 10), 16))
    cells = _grid(21, 10, blocked)
    free = set(cells)
    cpu, cuda = _pair(cells, depth=depth, lns="sweep")
    edges = {}
    for y, x in cells:
        if (y, x + 1) in free and rng.random() < 0.15:
            edges[GridCell(x, y), GridCell(x + 1, y)] = rng.choice((0.5, 1.5, 3.0))
    graph = GuidanceGraph(edges)
    for solver in cpu, cuda:
        solver.set_guidance(graph)

    previous = {}
    for boundary in range(20):
        starts = rng.sample(cells, 100)
        reserved = set(starts)
        goals = rng.sample(cells, 100)
        exclusive = {cell: "parked" for cell in rng.sample(cells, 5)}
        agents = []
        for i, (start, goal) in enumerate(zip(starts, goals, strict=True)):
            robot = f"r{i}"
            heading = rng.randrange(4)
            lock = None
            if i < 12 and heading == 0:
                y, x = start
                following = (y, x + 1)
                if following in free and following not in reserved:
                    lock = "F"
                    reserved.add(following)
            inherited = "".join(previous.get(robot, ()))
            agents.append(
                AgentState(
                    robot,
                    start,
                    heading,
                    goal if i % 17 else None,
                    inherited=inherited,
                    lock=lock,
                )
            )
        for solver in cpu, cuda:
            solver.set_exclusive_cells(exclusive)
        try:
            previous = _plan_pair(cpu, cuda, agents)
        except AssertionError as error:
            raise AssertionError(
                f"depth={depth}, stress boundary={boundary}"
            ) from error
