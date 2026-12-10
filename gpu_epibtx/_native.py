"""Synchronous ctypes bridge to the CUDA workspace."""

from __future__ import annotations

import ctypes as ct
import os
import weakref
from functools import cache
from pathlib import Path

Int = ct.c_int
Double = ct.c_double
UInt64 = ct.c_ulonglong
IntPtr = ct.POINTER(Int)


class Agent(ct.Structure):
    _fields_ = [
        ("node", Int),
        ("target", Int),
        ("row_offset", Int),
        ("lock_length", Int),
        ("inherited", Int),
        ("hold", Int),
        ("priority", Double),
        ("power", Double),
    ]


class Node(ct.Structure):
    _fields_ = [("next", Int * 4), ("edges", Int * 4), ("excess", Double)]


class Parameters(ct.Structure):
    _fields_ = [
        ("agents", Int),
        ("ops", Int),
        ("depth", Int),
        ("cells", Int),
        ("slots", Int),
        ("guided", Int),
        ("op_inherit", Int),
        ("wait_retry_passes", Int),
        ("revisit", Int),
        ("inherit_bonus", Double),
    ]


class SearchStats(ct.Structure):
    _fields_ = [
        ("score", Double),
        ("pushes", UInt64),
        ("accepts", UInt64),
        ("kernel_ns", UInt64),
        ("timed_out", Int),
        ("skipped", Int),
        ("error", Int),
    ]


@cache
def _load(path: str) -> ct.CDLL:
    try:
        lib = ct.CDLL(path)
    except OSError as error:
        raise RuntimeError(
            f"Cannot load EPiBTx CUDA library at {path}: {error}"
        ) from error

    signatures = {
        "error": (ct.c_char_p, []),
        "create": (ct.c_void_p, [Int]),
        "destroy": (None, [ct.c_void_p]),
        "device": (ct.c_char_p, [ct.c_void_p]),
        "prepare": (
            Int,
            [
                ct.c_void_p,
                ct.POINTER(Parameters),
                ct.POINTER(Agent),
                ct.POINTER(Node),
                IntPtr,
                IntPtr,
                IntPtr,
                ct.POINTER(Double),
                ct.c_size_t,
                IntPtr,
            ],
        ),
        "construct": (Int, [ct.c_void_p, Int, UInt64, IntPtr, ct.POINTER(SearchStats)]),
        "sweep": (Int, [ct.c_void_p, IntPtr, UInt64, IntPtr, ct.POINTER(SearchStats)]),
    }
    for name, (result, args) in signatures.items():
        function = getattr(lib, f"epibtx_cuda_{name}")
        function.restype = result
        function.argtypes = args
    return lib


class Workspace:
    def __init__(self, device: int) -> None:
        default = Path(__file__).resolve().parents[1] / "build" / "libepibtx_cuda.so"
        path = os.environ.get("EPIBTX_CUDA_LIBRARY", str(default))
        self._lib = _load(path)
        self._handle = self._lib.epibtx_cuda_create(device)
        if not self._handle:
            self._raise_error()
        self._finalizer = weakref.finalize(
            self, self._lib.epibtx_cuda_destroy, self._handle
        )
        self.device = self._lib.epibtx_cuda_device(self._handle).decode()

    def _raise_error(self) -> None:
        raise RuntimeError(self._lib.epibtx_cuda_error().decode())

    def prepare(
        self,
        cfg: Parameters,
        agents: ct.Array,
        nodes: ct.Array,
        actions: ct.Array,
        locks: ct.Array,
        exclusive: ct.Array,
        hm: ct.Array,
        order: ct.Array,
    ) -> None:
        if self._lib.epibtx_cuda_prepare(
            self._handle,
            ct.byref(cfg),
            agents,
            nodes,
            actions,
            locks,
            exclusive,
            hm,
            len(hm),
            order,
        ):
            self._raise_error()
        self.des = (Int * cfg.agents)()
        self.stats = SearchStats()

    def construct(self, initial: bool, budget_ns: int) -> None:
        if self._lib.epibtx_cuda_construct(
            self._handle, initial, budget_ns, self.des, ct.byref(self.stats)
        ):
            self._raise_error()

    def sweep(self, order: list[int], budget_ns: int) -> None:
        if self._lib.epibtx_cuda_sweep(
            self._handle,
            (Int * len(order))(*order),
            budget_ns,
            self.des,
            ct.byref(self.stats),
        ):
            self._raise_error()
