# CUDA EPiBTx

A CUDA implementation of EPiBTx for orientation-aware multi-agent path finding.
The planner produces one short action horizon per agent on a four-connected
grid. CUDA evaluates candidates, builds reservation-constrained plans with
priority inheritance, and runs the LNS improvement sweeps. The Python host
prepares oriented shortest-path heuristics and handles the planning deadline,
seeded sweep order, and forced rotations.

Search probes four candidates per warp against the same reservation state.
It commits only the first eligible candidate in the original priority order.
The score, rollback order, and number of search passes follow the same rules
as the reference.

## Build

Use Python 3.12+, CMake 3.20+, and an NVIDIA GPU with a compatible CUDA toolkit
on Linux or WSL 2. CUDA 12.4 was used for the builds targeting compute
capabilities 7.5 and 8.9.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
python -m pip install -e '.[test]'
```

Choose the architecture for your GPU. CMake can also locate the compiler through
`CUDACXX`. The editable installation uses `build/libepibtx_cuda.so`. Set
`EPIBTX_CUDA_LIBRARY` to the absolute library path when using a different build
directory or a regular Python installation.

## Plan

```python
from gpu_epibtx import AgentState, CudaEpibtxSolver, EpibtxConfig

cells = [(0, column) for column in range(6)]
planner = CudaEpibtxSolver(cells, EpibtxConfig(depth=3))
horizons = planner.plan([AgentState("a", (0, 0), heading=0, goal=(0, 5))])
assert horizons == {"a": ["F", "F", "F"]}
```

Cells use `(row, column)`. Headings are east, south, west, and north in that
order, starting at zero. Actions are `F` (forward), `R` (clockwise), `C`
(counterclockwise), and `W` (wait). A committed `lock` such as `"FF"` remains
reserved during planning. The returned actions start after that prefix.

Keep the planner instance across calls to retain its random generator and
wait counters. Use `set_free_cells`, `set_exclusive_cells`, and `set_guidance`
to change the planning environment, and `reset_state` when starting a new
episode on the same environment. `last_stats` records the score, search
counters, elapsed time, and deadline status of the latest successful solve.
Integrations with a backend selector enable the CUDA planner through
`EPIBTX_BACKEND=cuda`.

Calls that change one solver's state are serialized. Independent solvers own
separate CUDA streams and workspaces. To run planning and model inference
together, submit `plan` to a host worker thread and enqueue the model on its
own CUDA stream. A failed solve preserves the previous episode state and
published statistics.

## Tests

Run the standalone model tests with `python -m pytest -q`. To enable the exact
CPU compatibility checks, supply the external reference source directory.

```sh
EPIBTX_REFERENCE_SRC=/path/to/reference/src \
  python -m pytest -q tests/test_parity.py
```

Run the hardware tests for concurrent solver instances and episode state with
`EPIBTX_TEST_CUDA=1 python -m pytest -q tests/test_thread_state.py`.

These tests compare every agent's action list and the discrete search counters.
They allow floating-point tolerance in the objective. The cases cover
operation depths 1–5, guidance and blocked cells, exclusive ownership, locks,
inherited horizons, deadlocks, configuration variants, and repeated
100-agent stress runs. The stress cases use a 10-second deadline to allow both
solvers to finish. Real-time cutoffs can produce different horizons when the
solvers reach their deadlines at different points in the search.

### Public C++ reference

The public comparison compiles the unmodified planner and environment sources
from Team No Man's Sky's [LoRR 2026 submission][submission]. A small probe
exposes the actual public solver's action horizons for the same grid and
agents. It uses the single-thread EPIBTX constructor with a neutral heuristic
and disables inheritance and dynamic scoring layers for the comparison. The
competition's parallel LNS and executor are outside this profile.

Install the C++20 toolchain and Boost program_options, filesystem, log, and
log_setup development libraries. In the Python test environment, install
`pybind11` to configure the upstream CMake project. Then run:

```sh
entry="2026 Competition/Team_No_Man's_Sky/413bca5814933b32a620a0a7faba03323219afa0"
revision=72220d9e72d30c43f8d1047e9d84d7e4379099f7
git clone --filter=blob:none --sparse https://github.com/MAPF-Competition/Code-Archive.git .references/upstream
git -C .references/upstream sparse-checkout set "$entry"
git -C .references/upstream checkout --detach "$revision"
cmake -S tests/upstream -B build-upstream \
  -DEPIBTX_UPSTREAM_ROOT="$PWD/.references/upstream/$entry" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DLORR_CRASH_STACKTRACE=OFF \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build-upstream --target epibtx_plan_probe -j
EPIBTX_UPSTREAM_REPLAY="$PWD/build-upstream/epibtx_plan_probe" \
  python -m pytest -q tests/upstream
```

The 38 cases at depths 2–5 assert exact operation-pool order and action horizons,
and independently check cell and edge reservations. The depth-1 test compares
the operation pools and verifies the public constructor's assertion for the
missing rotation prefixes. Diagnostics and objective values go to pytest's
temporary directory.

## Performance measurements

The benchmark runs fixed 100-agent scenarios with and without obstacles,
alternates CPU and CUDA order, and records end-to-end latency, search counters,
timeouts, scores, and horizon digests. It also supports a CUDA-only run.

```sh
PYTHONPATH=.:/path/to/reference/src python benchmarks/measure_epibtx.py
PYTHONPATH=. python benchmarks/measure_epibtx.py --gpu-only
```

The contention benchmark runs six FP16 cuBLAS matrix multiplications per
synthetic inference on a separate host thread and CUDA stream. It records the
latency of both workloads while sharing one GPU.

```sh
nvcc -O3 -Xcompiler=-fPIC -shared benchmarks/policy_load.cu -lcublas -o build/policy_load.so
LD_LIBRARY_PATH=/usr/local/cuda/lib64 PYTHONPATH=. \
  python benchmarks/measure_contention.py --policy-library build/policy_load.so
```

The CPU and CUDA planners ran on the same WSL 2 host with an RTX 2060 SUPER.
Each workload used 20 measured plans with 100 agents and a 10-second budget.

| Workload | CPU p95 | CUDA p95 | Speedup |
| --- | ---: | ---: | ---: |
| Open grid, depth 3 | 19.7 ms | 13.4 ms | 1.47× |
| Weighted edges and obstacles, depth 3 | 22.3 ms | 18.6 ms | 1.20× |
| Weighted edges and obstacles, depth 5 | 215.9 ms | 82.1 ms | 2.63× |

The CPU and CUDA planners produced identical horizons for all 60 measured
plans. In the depth-5 workload, CUDA p95 was 90.6 ms on an L4 sharing the GPU
with two active processes and 100.9 ms on the RTX 2060 SUPER with concurrent
synthetic cuBLAS inference. With a 200 ms budget, CUDA finished all 20 depth-5
plans on each GPU in the planning benchmark.

## License

MIT. The [license](LICENSE) retains the applicable Team No Man's Sky and
straple copyright notices. The public comparison obtains its C++ reference
from a separate checkout.

[submission]: https://github.com/MAPF-Competition/Code-Archive/tree/72220d9e72d30c43f8d1047e9d84d7e4379099f7/2026%20Competition/Team_No_Man%27s_Sky/413bca5814933b32a620a0a7faba03323219afa0
