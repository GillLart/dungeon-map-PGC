# calls karths solver and restarts loop
import sys
from collections import Counter
from pathlib import Path
import tileset as T 
import numpy as np
from validity import find_violations
KARTH_DIR = Path(__file__).resolve().parent.parent / "external" / "wfc_2019f"
sys.path.insert(0, str(KARTH_DIR))
from wfc import wfc_solver 
from measure import map_metrics

# as tileset.ADJACENCY[direction][i], so only the direction keys change.
_N_TILES = len(T.TILES)

# Converts ADJACENCY to the format karths makeAdj expects
def build_adjecency():
    adj_lists = {}
    for name, (dx, dy) in T.DIRECTIONS.items():
        adj_lists[(dx, dy)] = [sorted(T.ADJACENCY[name][t]) for t in range(_N_TILES)]
    return wfc_solver.makeAdj(adj_lists)


_ADJ = build_adjecency()
_WEIGHTS = np.array([T.WEIGHTS[t] for t in range(_N_TILES)], dtype=float)

# one step into the map from each side, for the cell inside an entrance
_INWARD = {"left": (1, 0), "right": (-1, 0), "top": (0, 1), "bottom": (0, -1)}

# one run of the solver makeWave then run 
#should return a grid or None on a Contradiction
def wfc_attempt(rng):
    """Run the solver once. Returns a grid, or None if it hit a contradiction.

    Before solving, the map's outer ring is fixed to WALL (matching
    validity.py, which treats everything outside the map as wall), except for
    one START and one EXIT pre-placed on opposite sides and the cell just inside each is FLOOR, as for the GA.
    WFC cannot place START or EXIT anywhere else; it fills in everything else.
    """
    width, height = T.GRID_SIZE

    # The solver draws tiles with NumPy's global random generator, so seed it
    # from our own generator to make every attempt reproducible.
    np.random.seed(int(rng.integers(2**32)))

    # choose the entrances: a random side for START, the opposite side for EXIT
    start_side = T.SIDES[int(rng.integers(len(T.SIDES)))]
    start_x, start_y = T.border_cell(start_side, int(rng.integers(10**6)))
    exit_x, exit_y = T.border_cell(T.OPPOSITE_SIDE[start_side], int(rng.integers(10**6)))

    # shape (tiles, x, y)
    wave = wfc_solver.makeWave(_N_TILES, width, height)  
    wave[T.START, :, :] = False
    wave[T.EXIT, :, :] = False
    border = np.zeros((width, height), dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    wave[:, border] = False
    wave[T.WALL, border] = True
    for (x, y), tile in (((start_x, start_y), T.START), ((exit_x, exit_y), T.EXIT)):
        wave[:, x, y] = False
        wave[tile, x, y] = True

    for (x, y), tile in (((start_x, start_y), T.START), ((exit_x, exit_y), T.EXIT)):
        wave[:, x, y] = False
        wave[tile, x, y] = True
        # the cell just inside each entrance is FLOOR, so a wall can't seal it
        dx, dy = _INWARD[T.side_of(x, y)]
        wave[:, x + dx, y + dy] = False
        wave[T.FLOOR, x + dx, y + dy] = True        

    # Small random values only break ties between equally uncertain cells.
    tie_break = rng.random((width, height)) * 0.1
    location_heuristic = wfc_solver.makeEntropyLocationHeuristic(tie_break)
    pattern_heuristic = wfc_solver.makeWeightedPatternHeuristic(_WEIGHTS)

    try:
        solution = wfc_solver.run(wave, _ADJ,
                                  locationHeuristic=location_heuristic,
                                  patternHeuristic=pattern_heuristic,
                                  periodic=False, backtracking=False)
    except wfc_solver.Contradiction:
        return None
    return solution.T  # solver gives [x, y]; the project uses [y, x]


# repeat attempts until is_valid passes or its budget runs out
# returns a map and counds of contradictiosn and failed checks
def gen_valid_map(rng, budget):
    """Keep attempting until a valid map appears or `budget` attempts are used.

    Returns a dict:
      grid             the valid map, or None if the budget ran out
      attempts         candidate maps checked (contradictions included)
      contradictions   attempts that ended in a solver contradiction
      failed_checks    finished maps rejected by validity.py
      failure_kinds    Counter of violation kinds across rejected maps
                       ("adjacency", "count", "placement", "reachability")
      rejected         the rooms and obstacles of each rejected map        
    """
    result = {"grid": None, "attempts": 0, "contradictions": 0,
              "failed_checks": 0, "failure_kinds": Counter(), "rejected": []}
    for _ in range(budget):
        result["attempts"] += 1
        grid = wfc_attempt(rng)
        if grid is None:
            result["contradictions"] += 1
            continue

        violations = find_violations(grid)
        if not violations:
            result["grid"] = grid
            return result

        result["failed_checks"] += 1
        result["failure_kinds"].update({kind for kind, _ in violations})
        m = map_metrics(grid)
        result["rejected"].append((m["rooms"], m["obstacles"]))
    return result