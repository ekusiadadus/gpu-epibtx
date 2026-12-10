from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from math import ceil
from random import Random
from statistics import median
from time import perf_counter_ns

from gpu_epibtx import AgentState, CudaEpibtxSolver, EpibtxConfig, GuidanceGraph


def scenario(seed, guided):
    rng = Random(seed)
    cells = [(y, x) for y in range(10) for x in range(21)]
    blocked = set(rng.sample(cells, 16)) if guided else set()
    cells = sorted(set(cells) - blocked)
    free = set(cells)
    weights = {}
    if guided:
        for src in cells:
            dst = (src[0], src[1] + 1)
            if dst in free and rng.random() < 0.15:
                weights[src, dst] = rng.choice((0.5, 1.5, 3.0))
    boundaries = []
    for _ in range(24):
        starts, goals = rng.sample(cells, 100), rng.sample(cells, 100)
        agents = [
            AgentState(
                f"r{i}",
                src,
                rng.randrange(4),
                dst if i % 17 else None,
                inherited=rng.choice((None, "F", "FF", "RFF", "WRF")),
            )
            for i, (src, dst) in enumerate(zip(starts, goals, strict=True))
        ]
        boundaries.append(agents)
    return cells, weights, boundaries


def make_cpu(cells, cfg, weights):
    from domain.services.epibtx.solver import AgentState as CpuAgent
    from domain.services.epibtx.solver import EpibtxConfig as CpuConfig
    from domain.services.epibtx.solver import EpibtxSolver
    from domain.value_objects.grid_cell import GridCell
    from domain.value_objects.guidance_graph import GuidanceGraph as CpuGuidance

    planner = EpibtxSolver(cells, CpuConfig(**asdict(cfg)))
    planner.set_guidance(
        CpuGuidance(
            {
                (GridCell(src[1], src[0]), GridCell(dst[1], dst[0])): weight
                for (src, dst), weight in weights.items()
            }
        )
    )
    return planner, CpuAgent


def timed(planner, agents):
    start = perf_counter_ns()
    horizons = planner.plan(agents)
    wall_ms = (perf_counter_ns() - start) / 1e6
    s = planner.last_stats
    return horizons, {
        "wall_ms": wall_ms,
        "gpu_search_ms": s.extra.get("cuda_search_ms", 0),
        "gpu_prepare_ms": s.extra.get("cuda_prepare_ms", 0),
        "launches": s.passes + s.lns_sweeps + (2 if "cuda_search_ms" in s.extra else 0),
        "pushes": s.pushes,
        "score": s.score,
        "timed_out": s.timed_out,
    }


def stats(samples, key):
    ordered = sorted(s[key] for s in samples)
    return {
        "p50": round(median(ordered), 3),
        "p95": round(ordered[ceil(len(ordered) * 0.95) - 1], 3),
        "max": round(ordered[-1], 3),
    }


def run(name, depth, guided, seed, budget, gpu_only):
    cfg = EpibtxConfig(depth=depth, time_budget_s=budget)
    cells, weights, boundaries = scenario(seed, guided)
    cuda = CudaEpibtxSolver(cells, cfg)
    cuda.set_guidance(GuidanceGraph(weights))
    if not gpu_only:
        cpu, cpu_agent = make_cpu(cells, cfg, weights)
    metrics = {"cuda": [], "cpu": []}
    digests = {k: hashlib.sha256() for k in metrics}
    matches = 0
    for i, agents in enumerate(boundaries):
        order = ("cpu", "cuda") if i % 2 == 0 else ("cuda", "cpu")
        plans = {}
        cpu_agents = [] if gpu_only else [cpu_agent(**asdict(a)) for a in agents]
        for engine in order:
            if engine == "cpu" and gpu_only:
                continue
            horizons, timing = (
                timed(cuda, agents) if engine == "cuda" else timed(cpu, cpu_agents)
            )
            plans[engine] = horizons
            if i >= 4:
                metrics[engine].append(timing)
                digests[engine].update(json.dumps(horizons, sort_keys=True).encode())
        if i >= 4 and not gpu_only:
            matches += plans["cpu"] == plans["cuda"]
    results = {}
    for engine, samples in metrics.items():
        if samples:
            results[engine] = {
                "wall_ms": stats(samples, "wall_ms"),
                "search_ms": stats(samples, "gpu_search_ms"),
                "prepare_ms": stats(samples, "gpu_prepare_ms"),
                "launches": stats(samples, "launches"),
                "pushes": stats(samples, "pushes"),
                "score": stats(samples, "score"),
                "timed_out": sum(s["timed_out"] for s in samples),
                "wall_gt_200": sum(s["wall_ms"] > 200 for s in samples),
                "digest": digests[engine].hexdigest(),
            }
    print(
        json.dumps(
            {
                "scenario": name,
                "depth": depth,
                "budget_ms": budget * 1000,
                "agents": len(boundaries[0]),
                "samples": len(metrics["cuda"]),
                "matching_horizons": None if gpu_only else matches,
                **results,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-only", action="store_true")
    args = parser.parse_args()
    for budget_s in (10.0, 0.2):
        for scenario_name, scenario_depth, with_guidance, seed in (
            ("open", 3, False, 701),
            ("guided_obstacles", 3, True, 8763),
            ("guided_obstacles", 5, True, 8765),
        ):
            run(
                scenario_name,
                scenario_depth,
                with_guidance,
                seed,
                budget_s,
                args.gpu_only,
            )
