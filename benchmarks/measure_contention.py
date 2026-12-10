from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter_ns, sleep

from gpu_epibtx import CudaEpibtxSolver, EpibtxConfig, GuidanceGraph
from measure_epibtx import scenario, stats, timed


def verify(workload, high_priority, planning, depth):
    active = Event()
    ready = Event()
    stop = Event()
    calls = []
    errors = []

    def policy_worker():
        handle = workload.policy_create(high_priority)
        if not handle:
            errors.append("could not initialize cuBLAS workload")
            ready.set()
            return
        try:
            for _ in range(4):
                if workload.policy_run(handle):
                    errors.append("cuBLAS warm-up failed")
                    ready.set()
                    return
            ready.set()
            while not stop.is_set():
                start = perf_counter_ns()
                if workload.policy_run(handle):
                    errors.append("cuBLAS run failed")
                    break
                wall_ms = (perf_counter_ns() - start) / 1e6
                if active.is_set():
                    calls.append({"model_ms": wall_ms})
                stop.wait(max(0, 0.002 - wall_ms / 1000))
        finally:
            workload.policy_destroy(handle)

    cells, weights, boundaries = scenario(8765 if depth == 5 else 8763, True)
    planner = CudaEpibtxSolver(cells, EpibtxConfig(depth=depth, time_budget_s=10.0))
    planner.set_guidance(GuidanceGraph(weights))
    for agents in boundaries[:4]:
        planner.plan(agents)
    worker = Thread(target=policy_worker)
    worker.start()
    samples = []
    digest = hashlib.sha256()
    try:
        assert ready.wait(10) and not errors, errors
        active.set()
        started = perf_counter_ns()
        if planning:
            for agents in boundaries[4:]:
                horizons, details = timed(planner, agents)
                samples.append(details)
                digest.update(json.dumps(horizons, sort_keys=True).encode())
        else:
            sleep(2)
        elapsed_s = (perf_counter_ns() - started) / 1e9
        active.clear()
    finally:
        stop.set()
        worker.join()
    assert calls and not errors, errors
    return {
        "depth": depth,
        "planner_active": planning,
        "high_priority_model": high_priority,
        "model_calls": len(calls),
        "model_calls_per_s": round(len(calls) / elapsed_s, 3),
        "model_ms": stats(calls, "model_ms"),
        "plan_wall_ms": stats(samples, "wall_ms") if samples else None,
        "plan_gpu_search_ms": stats(samples, "gpu_search_ms") if samples else None,
        "plan_timeout_count": sum(s["timed_out"] for s in samples),
        "plan_digest": digest.hexdigest() if samples else None,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-library", type=Path, required=True)
    args = ap.parse_args()
    lib = ct.CDLL(str(args.policy_library))
    lib.policy_create.argtypes, lib.policy_create.restype = [ct.c_int], ct.c_void_p
    lib.policy_run.argtypes, lib.policy_run.restype = [ct.c_void_p], ct.c_int
    lib.policy_destroy.argtypes, lib.policy_destroy.restype = [ct.c_void_p], None
    for high in (False, True):
        for planning, depth in ((False, 3), (True, 3), (True, 5)):
            print(json.dumps(verify(lib, high, planning, depth)), flush=True)
