# validity checker for WFC and GA maps
import tileset as T
import numpy as np
from scipy import ndimage

# neighbour tiles are up down left and right
_FOUR_NEIGHB = np.array([
    [0,1,1],
    [1,1,1],
    [0,1,0]
    ])
# lookup tables for adjacency checks
_N = len(T.TILES)
_ALLOWED_RIGHT =  np.zeros((_N, _N), dtype=bool)
_ALLOWED_DOWN = np.zeros((_N, _N), dtype=bool)
for _a in T.ALL_TILES:
    for _b in T.ADJACENCY["right"][_a]:
        _ALLOWED_RIGHT[_a, _b] = True
    for _b in T.ADJACENCY["down"][_a]:
        _ALLOWED_DOWN[_a, _b] = True

_WALKABLE = np.array(sorted(T.WALKABLE))
_UNLOCKED_DOORS = np.array(sorted(T.DOORS))

# HELPERS
#a room shpuld be a connected area of walkable tiles split by walls and doors 
def  label_rooms(grid):
    walkable = np.isin(grid, _WALKABLE)
    labels, n_rooms = ndimage.label(walkable, structure=_FOUR_NEIGHB)

    return labels, n_rooms  

# flood fill from STARTS, collect keys and opening their doors
def reachable_area(grid):
    start_cells = np.argwhere(grid == T.START)
    if len(start_cells) != 1:
        return np.zeros(grid.shape, dtype=bool), set()
    sy, sx = start_cells[0]

    passable = np.isin(grid, _WALKABLE) | np.isin(grid, _UNLOCKED_DOORS)
    keys_collected = set()

    while True:
        labels, _ = ndimage.label(passable, structure=_FOUR_NEIGHB)
        reached = labels == labels[sy, sx]

        keys_collected = {int(t) for t in np.unique(grid[reached]) if t in T.KEYS}

        # Open every locked door whose key is held and which the player can
        # walk up to (it touches a reached tile).
        touching = ndimage.binary_dilation(reached, structure=_FOUR_NEIGHB)
        opened_any = False
        for door in T.LOCKED_DOORS:
            if T.KEY_FOR_DOOR[door] not in keys_collected:
                continue
            can_open = (grid == door) & touching & ~passable
            if can_open.any():
                passable |= can_open
                opened_any = True
        if not opened_any:
            return reached, keys_collected
        
  
# check that every pair of neighbouring tiles follows ADJECENCY (will be defined in tileset.py)
def is_adjacent(grid):
    #Every pair of neighbouring tiles must be allowed by the adjacency rules
    # outside the map = wall
    padded = np.pad(grid, 1, constant_values=T.WALL)  
    bad_right = ~_ALLOWED_RIGHT[padded[:, :-1], padded[:, 1:]]
    bad_down = ~_ALLOWED_DOWN[padded[:-1, :], padded[1:, :]]
    violations = []
    for y, x in np.argwhere(bad_right):
        violations.append(("adjacency", f"tiles at ({x - 1},{y - 1}) and ({x},{y - 1})"))
    for y, x in np.argwhere(bad_down):
        violations.append(("adjacency", f"tiles at ({x - 1},{y - 1}) and ({x - 1},{y})"))
    return violations

# check there is one START, one EXIT, and matching key-door pairs for each colour
def check_counts(grid):
    
    violations = []
    for tile, name in ((T.START, "start"), (T.EXIT, "exit")):
        n = int(np.count_nonzero(grid == tile))
        if n != 1:
            violations.append(("count", f"{n} {name} tiles (need exactly 1)"))

    for colour in T.COLOURS:
        n_keys = int(np.count_nonzero(grid == T.KEY[colour]))
        n_doors = int(np.count_nonzero(
            (grid == T.LOCKED_DOOR_H[colour]) | (grid == T.LOCKED_DOOR_V[colour])))
        if n_keys > 1:
            violations.append(("count", f"{n_keys} {colour} keys (max 1)"))
        if n_doors > 1:
            violations.append(("count", f"{n_doors} {colour} locked doors (max 1)"))
        if n_keys and not n_doors:
            violations.append(("count", f"{colour} key has no door"))
        if n_doors and not n_keys:
            violations.append(("count", f"{colour} door has no key"))
    return violations

# check exit, everyroom and every key must be reachable (i.e blue key comes before blue door)
def is_reachable(grid):
    
    if np.count_nonzero(grid == T.START) != 1:
        # already reported by check_counts; nothing to flood from
        return [] 

    violations = []
    reached, _ = reachable_area(grid)

    exit_cells = grid == T.EXIT
    if exit_cells.any() and not reached[exit_cells].any():
        violations.append(("reachability", "exit not reachable"))

    for colour in T.COLOURS:
        key_cells = grid == T.KEY[colour]
        if key_cells.any() and not reached[key_cells].all():
            violations.append(("reachability", f"{colour} key not reachable"))

    # A locked door counts as reached once it has been opened (it then lies
    # inside the reached area).
    for door in T.LOCKED_DOORS:
        door_cells = grid == door
        if door_cells.any() and not reached[door_cells].all():
            violations.append(("reachability",
                               f"{T.COLOUR_OF[door]} locked door never opened"))

    labels, n_rooms = label_rooms(grid)
    reached_rooms = set(np.unique(labels[reached])) - {0}
    for room in range(1, n_rooms + 1):
        if room not in reached_rooms:
            violations.append(("reachability", f"room {room} not reachable"))
   
    return violations

# runs the checks and combines the results
def find_violations(grid):
    #gives all violations as a list of (kind, description) pairs
    # kind is "adjacency", "count" or "reachability", so failures logged by type
    grid = np.asarray(grid) 
    return is_adjacent(grid) + check_counts(grid) + is_reachable(grid)

def is_valid(grid):
    #True if the map breaks no rule
    return len(find_violations(grid)) == 0
