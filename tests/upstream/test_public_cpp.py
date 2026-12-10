"""Compare the CUDA public API with the public C++ planner's actual output.

The C++ executable is built from the archive's unmodified planner sources.
Its CLI emits the chosen horizon through the public EPIBTX getter.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import pytest


_binary_name = os.environ.get("EPIBTX_UPSTREAM_REPLAY")
if not _binary_name:
    pytest.skip(
        "set EPIBTX_UPSTREAM_REPLAY",
        allow_module_level=True,
    )
_binary = Path(_binary_name).expanduser().resolve()
assert _binary.is_file(), _binary

from gpu_epibtx import AgentState, CudaEpibtxSolver, EpibtxConfig  # noqa: E402


@dataclass(frozen=True)
class Case:
    name: str
    rows: tuple[str, ...]
    agents: tuple[tuple[tuple[int, int], int, tuple[int, int] | None], ...]
    depth: int = 3
    locks: tuple[int, ...] = ()


CASES = (
    Case("straight", ("......",), (((0, 0), 0, (0, 5)),)),
    Case("already_arrived", ("....",), (((0, 1), 0, (0, 1)),)),
    Case("initial_turn", ("....", "...."), (((1, 1), 3, (1, 3)),)),
    Case(
        "separate_lanes",
        ("......", "......"),
        (((0, 0), 0, (0, 5)), ((1, 5), 2, (1, 0))),
    ),
    Case(
        "shared_crossing",
        (".....", ".....", "....."),
        (((1, 0), 0, (1, 4)), ((0, 2), 1, (2, 2))),
    ),
    Case(
        "obstacle_detour",
        (".....", "..#..", "....."),
        (((1, 0), 0, (1, 4)), ((2, 4), 2, (2, 0))),
    ),
    Case(
        "disabled_observer",
        (".....", "....."),
        (((0, 0), 0, (0, 4)), ((1, 2), 0, None)),
    ),
    Case(
        "locked_forward",
        (".....", "....."),
        (((0, 0), 0, (0, 4)), ((1, 4), 2, (1, 0))),
        locks=(0,),
    ),
)

_delta = ((0, 1), (1, 0), (0, -1), (-1, 0))


def _free(case: Case) -> set[tuple[int, int]]:
    return {
        (y, x)
        for y, row in enumerate(case.rows)
        for x, cell in enumerate(row)
        if cell == "."
    }


def _neutral_distance(
    start: tuple[int, int],
    heading: int,
    target: tuple[int, int] | None,
    free: set[tuple[int, int]],
) -> int:
    if target is None:
        return (1 << 30) * 2
    queue = deque([(start, heading, 0)])
    seen = {(start, heading)}
    while queue:
        cell, direction, steps = queue.popleft()
        if cell == target:
            return 2 * steps
        for next_direction in ((direction + 1) % 4, (direction - 1) % 4):
            state = (cell, next_direction)
            if state not in seen:
                seen.add(state)
                queue.append((cell, next_direction, steps + 1))
        dy, dx = _delta[direction]
        next_cell = (cell[0] + dy, cell[1] + dx)
        state = (next_cell, direction)
        if next_cell in free and state not in seen:
            seen.add(state)
            queue.append((next_cell, direction, steps + 1))
    return 1 << 30


def _generated_cases() -> tuple[Case, ...]:
    layouts = {
        "open": ("........",) * 5,
        "bottleneck": ("........", "####.###", "........", "###.####", "........"),
        "maze": ("........", ".###.#..", "...#....", ".#...#..", "........"),
        "lanes": ("........", "...#....", "........", "....#...", "........"),
        "room": ("........", ".##..##.", "........", ".##..##.", "........"),
    }
    out = []
    for layout_name, rows in layouts.items():
        free = [
            (y, x)
            for y, row in enumerate(rows)
            for x, cell in enumerate(row)
            if cell == "."
        ]
        for seed in range(6):
            rng = random.Random(f"{layout_name}:{seed}")
            starts = rng.sample(free, 4)
            agents = []
            for start in starts:
                heading = rng.randrange(4)
                reachable = [
                    goal
                    for goal in free
                    if goal != start
                    and _neutral_distance(start, heading, goal, set(free)) < (1 << 30)
                ]
                agents.append((start, heading, rng.choice(reachable)))
            out.append(
                Case(
                    f"{layout_name}_{seed}",
                    rows,
                    tuple(agents),
                    depth=(2, 2, 3, 4, 5, 3)[seed],
                )
            )
    return tuple(out)


ALL_CASES = CASES + _generated_cases()
assert len(ALL_CASES) >= 30


def _snapshot(case: Case, directory: Path) -> Path:
    height = len(case.rows)
    width = len(case.rows[0])
    assert all(len(row) == width for row in case.rows)
    assert all(
        start in _free(case) and (target is None or target in _free(case))
        for start, _, target in case.agents
    )
    environment = {
        "format_version": 2,
        "planner_type": "EPIBTX",
        "map_type": "SIMPLE",
        "rows": height,
        "cols": width,
        "map": [int(cell == "#") for row in case.rows for cell in row],
        "guidance_enabled": False,
        "gg": "",
        "num_agents": len(case.agents),
        "env": {
            "LORR_EPIBT_DEPTH": str(case.depth),
            "LORR_EPIBTX_SOLVE_PASSES": "4",
            "LORR_EPIBTX_OP_INHERIT": "0",
            "LORR_EPIBTX_DIJKSTRA_LAMBDA": "0",
            "LORR_EPIBTX_STUCK_LAMBDA": "0",
            "LORR_EPIBTX_ALLOW_TRAILING_TURNS": "0",
            "LORR_EPIBTX_DELAY_WAIT_PREFIX": "0",
            "LORR_EPIBTX_BARGAINING_MODE": "0",
        },
    }
    robots = []
    for i, (start, direction, target) in enumerate(case.agents):
        sy, sx = start
        target_cell = 0 if target is None else target[0] * width + target[1] + 1
        robots.append(
            {
                "cell": sy * width + sx + 1,
                "dir": direction,
                "task_id": 0,
                "target": target_cell,
                "targets": [],
                "task_opened": True,
                "priority": (
                    (1 << 32) - 1
                    if target is None
                    else _neutral_distance(start, direction, target, _free(case))
                ),
                "move_phase": 0 if i in case.locks else 3,
                "primitive_progress": 1 if i in case.locks else 0,
                "primitive_duration": 2 if i in case.locks else 0,
                "in_delay": False,
                "delay_prefix_ticks": 0,
            }
        )
    (directory / "env.json").write_text(json.dumps(environment), encoding="utf-8")
    snapshot = directory / "snap_t0.json"
    snapshot.write_text(
        json.dumps(
            {
                "tick": 0,
                "budget_ms": 10000,
                "ref_score": 0,
                "robots": robots,
            }
        ),
        encoding="utf-8",
    )
    return snapshot


def _probe(snapshot: Path, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(_binary), str(snapshot), *options],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _public_pool(stdout: str) -> list[str]:
    pool = [
        line.split("\t") for line in stdout.splitlines() if line.startswith("POOL\t")
    ]
    assert pool and [int(parts[1]) for parts in pool] == list(range(len(pool)))
    return [parts[2] for parts in pool]


def _public_plan(snapshot: Path, directory: Path) -> tuple[list[str], list[str], float]:
    result = _probe(snapshot)
    (directory / "public_stdout.log").write_text(result.stdout, encoding="utf-8")
    (directory / "public_stderr.log").write_text(result.stderr, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    lines = [
        line.split("\t")
        for line in result.stdout.splitlines()
        if line.startswith("PLAN\t")
    ]
    assert [int(parts[1]) for parts in lines] == list(range(len(lines)))
    scores = [
        line.split("\t")[1]
        for line in result.stdout.splitlines()
        if line.startswith("SCORE\t")
    ]
    assert len(scores) == 1
    return [parts[2] for parts in lines], _public_pool(result.stdout), float(scores[0])


def _cuda_plan(case: Case) -> tuple[list[str], list[str], float]:
    cfg = EpibtxConfig(
        depth=case.depth,
        time_budget_s=10.0,
        solve_passes=4,
        op_inherit=False,
        lns="off",
    )
    solver = CudaEpibtxSolver(sorted(_free(case)), cfg)
    agents = [
        AgentState(f"agent_{i}", start, heading, target, locked=i in case.locks)
        for i, (start, heading, target) in enumerate(case.agents)
    ]
    result = solver.plan(agents)
    assert not solver.last_stats.timed_out
    horizons = [
        ("F" if i in case.locks else "") + "".join(result[agent.robot])
        for i, agent in enumerate(agents)
    ]
    return horizons, list(solver.pool.ops), solver.last_stats.score


def _inspect(case: Case, horizons: list[str]) -> dict[str, int]:
    assert len(horizons) == len(case.agents)
    free = _free(case)
    occupied: dict[tuple[int, tuple[int, int]], int] = {}
    edge_slots: dict[tuple[int, tuple[int, int], tuple[int, int]], int] = {}
    progress = 0
    forward = 0
    waits = 0
    for robot, ((start, heading, target), horizon) in enumerate(
        zip(case.agents, horizons, strict=True)
    ):
        assert 1 <= len(horizon) <= case.depth, (case.name, robot, horizon)
        if robot in case.locks:
            assert horizon.startswith("F"), (case.name, robot, horizon)
        position = start
        for depth, action in enumerate((horizon + "W" * case.depth)[: case.depth]):
            assert action in "FRCW", (case.name, robot, action)
            previous = position
            if action == "R":
                heading = (heading + 1) % 4
            elif action == "C":
                heading = (heading - 1) % 4
            elif action == "F":
                dy, dx = _delta[heading]
                position = (position[0] + dy, position[1] + dx)
                forward += 1
            else:
                waits += 1
            assert position in free, (case.name, robot, depth, position)
            cell_key = (depth, position)
            assert cell_key not in occupied, (
                case.name,
                robot,
                depth,
                occupied[cell_key],
            )
            occupied[cell_key] = robot
            if action == "F":
                side_edges = []
                for side in ((heading + 1) % 4, (heading + 3) % 4):
                    dy, dx = _delta[side]
                    neighbor = (position[0] + dy, position[1] + dx)
                    if neighbor in free:
                        side_edges.append((position, neighbor))
                for a, b in ((previous, position), (position, previous), *side_edges):
                    key = (depth, a, b)
                    assert key not in edge_slots, (
                        case.name,
                        robot,
                        depth,
                        edge_slots.get(key),
                        key,
                    )
                    edge_slots[key] = robot
        if target is not None:
            before = abs(start[0] - target[0]) + abs(start[1] - target[1])
            after = abs(position[0] - target[0]) + abs(position[1] - target[1])
            progress += before - after
    return {"progress": progress, "forward": forward, "waits": waits}


@pytest.mark.parametrize("case", ALL_CASES, ids=lambda case: case.name)
def test_public_cpp_comparison(case: Case, tmp_path: Path) -> None:
    public, public_pool, public_score = _public_plan(
        _snapshot(case, tmp_path), tmp_path
    )
    cuda, cuda_pool, cuda_score = _cuda_plan(case)
    assert cuda_pool == public_pool, {
        "case": case.name,
        "depth": case.depth,
        "public_pool": public_pool,
        "cuda_pool": cuda_pool,
    }
    public_metrics = _inspect(case, public)
    cuda_metrics = _inspect(case, cuda)
    comparison = {
        "case": case.name,
        "depth": case.depth,
        "public": public,
        "cuda": cuda,
        "public_score": public_score,
        "cuda_score": cuda_score,
        "public_metrics": public_metrics,
        "cuda_metrics": cuda_metrics,
    }
    (tmp_path / "comparison.json").write_text(
        json.dumps(comparison, indent=2),
        encoding="utf-8",
    )
    assert cuda == public, comparison


def test_depth_one_pool_matches_and_public_constructor_rejects_it(tmp_path: Path):
    case = Case("depth_one", ("....",), (((0, 0), 0, (0, 3)),), depth=1)
    snapshot = _snapshot(case, tmp_path)
    operations = _probe(snapshot, "--pool-only")
    assert operations.returncode == 0, operations.stderr
    cuda, cuda_pool, _ = _cuda_plan(case)
    assert _public_pool(operations.stdout) == cuda_pool == ["W", "F"]
    assert cuda == ["F"]

    public = _probe(snapshot)
    (tmp_path / "public_depth_one.log").write_text(public.stderr, encoding="utf-8")
    assert public.returncode != 0
    assert (
        "operations pool must contain at least one operation per starting action"
        in (public.stdout + public.stderr)
    )
