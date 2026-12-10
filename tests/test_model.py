"""Deterministic tests for the standalone input and graph model."""

import math

import pytest

from gpu_epibtx import GuidanceGraph
from gpu_epibtx._grid import INF, HeuristicMatrix, OrientedGrid
from gpu_epibtx._operations import operation_pool, relative_state


@pytest.mark.parametrize("depth,count", [(1, 2), (2, 6), (3, 17), (4, 48), (5, 136)])
def test_operation_order_and_geometric_uniqueness(depth, count):
    pool = operation_pool(depth)
    assert len(pool) == count
    assert pool.ops[0] == "W" * depth
    assert pool.horizon(0) == "W"
    assert pool.ops[-1] == "F" * depth
    assert len({relative_state(op) for op in pool.ops}) == count


def test_published_depth_three_order():
    expected = (
        "WWW",
        "WWF",
        "RWF",
        "CWF",
        "RRF",
        "WFW",
        "RFW",
        "CFW",
        "FWW",
        "WFF",
        "RFF",
        "CFF",
        "FWF",
        "FRF",
        "FCF",
        "FFW",
        "FFF",
    )
    assert operation_pool(3).ops == expected


def test_forward_reservations_include_reverse_and_destination_side_exits():
    grid = OrientedGrid([(0, 0), (0, 1), (1, 0), (1, 1), (2, 1)])
    src, dst, up, down = (grid.index[c] for c in [(1, 0), (1, 1), (0, 1), (2, 1)])
    assert grid.fwd_edges[grid.node((1, 0), 0)] == (
        grid.edge_id(src, dst),
        grid.edge_id(dst, src),
        grid.edge_id(dst, down),
        grid.edge_id(dst, up),
    )


def test_reverse_heuristic_respects_directed_weights_turns_and_unreachable_cells():
    grid = OrientedGrid([(0, 0), (0, 1), (0, 2), (0, 4)])
    directed = GuidanceGraph({((0, 0), (0, 1)): 3.0})
    weighted = HeuristicMatrix(grid, action_weight=2, guidance=directed)
    assert weighted.row(grid.index[0, 2])[grid.node((0, 0), 0)] == 8
    assert weighted.row(grid.index[0, 0])[grid.node((0, 2), 2)] == 4
    assert weighted.row(grid.index[0, 0])[grid.node((0, 2), 0)] == 8
    assert weighted.row(grid.index[0, 2])[grid.node((0, 4), 0)] == INF
    blocked = GuidanceGraph({((0, 0), (0, 1)): math.inf})
    removed = HeuristicMatrix(grid, action_weight=2, guidance=blocked)
    assert removed.row(grid.index[0, 2])[grid.node((0, 0), 0)] == INF


def test_guidance_is_normalized_and_immutable():
    edge = ((0, 0), (0, 1))
    weights = {edge: 3.0}
    graph = GuidanceGraph(weights)
    weights[edge] = 1.0
    assert graph.weight_yx(*edge) == 3.0
    assert graph.version == GuidanceGraph({edge: 3.0}).version
    assert GuidanceGraph(weights).is_empty
    with pytest.raises(ValueError):
        GuidanceGraph({edge: math.nan})
    with pytest.raises(ValueError):
        GuidanceGraph({((0, 0), (1, 1)): 3.0})
