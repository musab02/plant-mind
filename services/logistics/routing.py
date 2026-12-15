"""OR-Tools vehicle routing solver for spare-parts delivery."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from services.logistics.inventory import RANDOM_SEED


def _synthetic_coords(stops: Sequence[str], seed: int = RANDOM_SEED) -> np.ndarray:
    """Generate deterministic 2D coordinates (km) for depot + intermediate stops."""
    rng = np.random.default_rng(seed + len(stops))
    n = len(stops)
    # Place depot at (0, 0) and plant at (450, 120), intermediate hubs along the corridor
    coords = np.zeros((n, 2), dtype=np.float64)
    for i in range(1, n - 1):
        frac = i / max(1, n - 1)
        coords[i, 0] = frac * 450.0 + float(rng.uniform(-40.0, 40.0))
        coords[i, 1] = frac * 120.0 + float(rng.uniform(-50.0, 50.0))
    if n > 1:
        coords[-1] = [450.0, 120.0]
    return coords


def solve_route(stops: Sequence[str], seed: int = RANDOM_SEED) -> tuple[list[str], float]:
    """Solve a single-depot route visiting 5-8 stops using OR-Tools.

    Returns (ordered_stop_names, total_distance_km).
    """
    n = len(stops)
    if n <= 2:
        return list(stops), 0.0

    coords = _synthetic_coords(stops, seed=seed)
    dist_matrix = [
        [
            int(round(math.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1])))
            for j in range(n)
        ]
        for i in range(n)
    ]

    manager = pywrapcp.RoutingIndexManager(n, 1, [0], [n - 1])
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return dist_matrix[from_node][to_node]

    transit_cb_idx = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )

    solution = routing.SolveWithParameters(search_params)
    if solution is None:
        return list(stops), float(sum(dist_matrix[i][i + 1] for i in range(n - 1)))

    ordered: list[str] = []
    index = routing.Start(0)
    total_km = 0
    while not routing.IsEnd(index):
        node = manager.IndexToNode(index)
        ordered.append(stops[node])
        next_index = solution.Value(routing.NextVar(index))
        total_km += routing.GetArcCostForVehicle(index, next_index, 0)
        index = next_index
    ordered.append(stops[manager.IndexToNode(index)])
    return ordered, float(total_km)
