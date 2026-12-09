# validity checker for WFC and GA maps
import tileset as T
import numpy as np
from scipy import ndimage

# neighbour tiles are up down left and right
_FOUR_NEIGHB = np.array([
    [0,1,0],
    [1,1,1],
    [0,1,0]
    ])
# lookup tables for adjacency checks
_N = len(T.TILES)
_ALLOWED_RIGHT =  np.zeros((_N, _N), dtype=bool)
_ALLOWED_DOWN = np.zeros((_N, _N), dtype=bool)
for _a in T.TILES:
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

# which labelled areas are real rooms: those containing at least one 2x2 block
# of walkable tiles (so one-tile hallways and tiny pockets are not rooms).
# measure.py uses this too, so rooms are defined the same way when checked
# and when counted
def real_rooms(labels):
    walkable = labels > 0
    # True at (y, x) when the 2x2 block starting there is all walkable
    block = (walkable[:-1, :-1] & walkable[1:, :-1] &
             walkable[:-1, 1:] & walkable[1:, 1:])
    # every cell of such a block is in the same area, so its top-left
    # corner's label identifies the area
    return set(int(r) for r in np.unique(labels[:-1, :-1][block]))

# the most the player can reach from START, opening locked doors with keys.
# any key opens any one locked door and is then used up, so the ORDER of
# opening doors can matter (opening a door to a dead end can waste the key
# needed elsewhere). this searches every order: each state is the set of
# doors opened so far, so with at most T.MAX_LOCKED_DOORS doors there are at
# most 2**MAX states. returns (reached, n_opened): a mask of reachable tiles in
# the best state found (all locked doors opened if any order allows it), and
# how many locked doors were opened there.
def reachable_area(grid):
    start_cells = np.argwhere(grid == T.START)
    if len(start_cells) != 1:
        return np.zeros(grid.shape, dtype=bool), 0
    sy, sx = start_cells[0]

    base = np.isin(grid, _WALKABLE) | np.isin(grid, _UNLOCKED_DOORS)
    doors = [tuple(c) for c in np.argwhere(np.isin(grid, list(T.LOCKED_DOORS)))]
    if len(doors) > T.MAX_LOCKED_DOORS:
        # too many to search; already a count violation
        doors = []
    key_mask = grid == T.KEY

    def reach(opened):
        passable = base.copy()
        for i in opened:
            passable[doors[i]] = True
        labels, _ = ndimage.label(passable, structure=_FOUR_NEIGHB)
        return labels == labels[sy, sx]

    best_reached, best_opened = reach(frozenset()), 0
    seen = set()
    stack = [frozenset()]
    while stack:
        opened = stack.pop()
        if opened in seen:
            continue
        seen.add(opened)
        reached = reach(opened)
        if (len(opened), reached.sum()) > (best_opened, best_reached.sum()):
            best_reached, best_opened = reached, len(opened)
        if len(opened) == len(doors):
            # every locked door opened
            return reached, len(opened)
        spare_keys = int(np.count_nonzero(key_mask & reached)) - len(opened)
        if spare_keys <= 0:
            continue
        touching = ndimage.binary_dilation(reached, structure=_FOUR_NEIGHB)
        for i, cell in enumerate(doors):
            if i not in opened and touching[cell]:
                stack.append(opened | {i})
    return best_reached, best_opened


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

# check there is one START, one EXIT, as many keys as locked doors, and not too many locked doors
def check_counts(grid):

    violations = []
    for tile, name in ((T.START, "start"), (T.EXIT, "exit")):
        n = int(np.count_nonzero(grid == tile))
        if n != 1:
            violations.append(("count", f"{n} {name} tiles (need exactly 1)"))

    n_keys = int(np.count_nonzero(grid == T.KEY))
    n_doors = int(np.count_nonzero(np.isin(grid, list(T.LOCKED_DOORS))))
    if n_keys != n_doors:
        violations.append(("count", f"{n_keys} keys for {n_doors} locked doors (need equal)"))
    if n_doors > T.MAX_LOCKED_DOORS:
        violations.append(("count", f"{n_doors} locked doors (max {T.MAX_LOCKED_DOORS})"))
    return violations

# check START and EXIT are in the outer wall, between walls, on opposite sides
def check_entrances(grid):
    starts = np.argwhere(grid == T.START)
    exits = np.argwhere(grid == T.EXIT)
    if len(starts) != 1 or len(exits) != 1:
        # already reported by check_counts
        return []

    violations = []
    sides = {}
    for (y, x), name in ((starts[0], "start"), (exits[0], "exit")):
        side = T.side_of(int(x), int(y), grid.shape[1], grid.shape[0])
        sides[name] = side
        if side is None:
            violations.append(("placement", f"{name} not on the outer wall"))
            continue
        if side == "corner":
            violations.append(("placement", f"{name} in a corner"))
            continue
        if side in ("left", "right"):
            along = [(x, y - 1), (x, y + 1)]
        else:
            along = [(x - 1, y), (x + 1, y)]
        if any(grid[ny, nx] != T.WALL for nx, ny in along):
            violations.append(("placement", f"{name} not between walls"))

    if (sides["start"] in T.OPPOSITE_SIDE and sides["exit"] in T.OPPOSITE_SIDE
            and T.OPPOSITE_SIDE[sides["start"]] != sides["exit"]):
        violations.append(("placement", "start and exit not on opposite sides"))
    return violations

# check exit, every real room, every key, locked door, enemy and trap can be reached
# (in some order of opening doors); tiny sealed-off pockets with nothing in them are allowed
def is_reachable(grid):
    
    if np.count_nonzero(grid == T.START) != 1:
        # already reported by check_counts; nothing to flood from
        return [] 

    violations = []
    reached, _ = reachable_area(grid)

    exit_cells = grid == T.EXIT
    if exit_cells.any() and not reached[exit_cells].any():
        violations.append(("reachability", "exit not reachable"))

    # one violation per unreachable key and per locked door never opened, so
    # the GA's fitness improves step by step as it fixes them
    n_keys_missed = int(np.count_nonzero((grid == T.KEY) & ~reached))
    for _ in range(n_keys_missed):
        violations.append(("reachability", "key not reachable"))

    # a locked door counts as reached once it has been opened (it then lies
    # inside the reached area)
    locked = np.isin(grid, list(T.LOCKED_DOORS))
    for _ in range(int(np.count_nonzero(locked & ~reached))):
        violations.append(("reachability", "locked door never opened"))

    # enemies and traps the player can never meet should not count on the
    # obstacle axis, so they must be reachable too
    for tile, name in ((T.ENEMY, "enemy"), (T.TRAP, "trap")):
        for _ in range(int(np.count_nonzero((grid == tile) & ~reached))):
            violations.append(("reachability", f"{name} not reachable"))

    # only real rooms (with a 2x2 block) must be reachable
    labels, _ = label_rooms(grid)
    reached_areas = set(int(r) for r in np.unique(labels[reached])) - {0}
    for room in sorted(real_rooms(labels) - reached_areas):
        violations.append(("reachability", f"room {room} not reachable"))
   
    return violations

# runs the checks and combines the results
def find_violations(grid):
    #gives all violations as a list of (kind, description) pairs
    # kind is "adjacency", "count", "placement" or "reachability", so failures logged by type
    grid = np.asarray(grid) 
    return (is_adjacent(grid) + check_counts(grid) +
            check_entrances(grid) + is_reachable(grid))

def is_valid(grid):
    #True if the map breaks no rule
    return len(find_violations(grid)) == 0