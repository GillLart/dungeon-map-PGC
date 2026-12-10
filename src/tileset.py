# For tiles, adjacency rules and weights (WFC and GA will both use) 

GRID_SIZE = (25,25)
# any key opens any one locked door and is then used up.
# a valid map has as many keys as locked doors, and at most MAX_LOCKED_DOORS
# locked doors (keeps the validity check fast, as it tries different orders
# of opening doors; also caps the locked-door part of the obstacle axis)
MAX_LOCKED_DOORS = 6

# doors are either vertical or horizontal as they depend on the walls directions.
# a wall comming from above and below: vertical door, wall coming from left and right : horizontal door
WALL = 0
FLOOR = 1
DOOR_HZ = 2
DOOR_VER = 3
ENEMY = 4
TRAP = 5
START = 6
EXIT = 7

KEY = 8
LOCKED_DOOR_HZ = 9
LOCKED_DOOR_VER = 10

TILES = list(range(11))

KEYS = {KEY}
LOCKED_DOORS_H = {LOCKED_DOOR_HZ}
LOCKED_DOORS_V = {LOCKED_DOOR_VER}
LOCKED_DOORS = LOCKED_DOORS_H | LOCKED_DOORS_V
DOORS = {DOOR_HZ, DOOR_VER}    

# tiles a player could stand on
WALKABLE = {FLOOR, ENEMY, TRAP, START, EXIT} | KEYS

# tiles counted on the obsticle axis of the ERA plot
OBSTACLE_TILES = {ENEMY, TRAP} | LOCKED_DOORS 

# WFC weights: how often WFC picks each tile (relative, not percentages)
WEIGHTS = {
    WALL: 2.0,
    FLOOR: 10.0,
    DOOR_HZ: 0.3,
    DOOR_VER: 0.3,
    ENEMY: 0.3,
    TRAP: 0.2,
    # START and EXIT weights are unused: WFC never chooses them, they are
    # pre-placed (see ENTRANCES below)
    START: 0.05,
    EXIT: 0.05,
    KEY: 0.02,
    LOCKED_DOOR_HZ: 0.01,
    LOCKED_DOOR_VER: 0.01,
}

# ADJENCENY RULES
# Directions as (dx, dy), with y increasing downwards.
DIRECTIONS = {"up": (0, -1), "right": (1, 0), "down": (0, 1), "left": (-1, 0)}
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}

# ADJACENCY[direction][tile] = set of tiles allowed on that side of `tile`.
ADJACENCY = {d: {t: set() for t in TILES} for d in DIRECTIONS}

def _allow(a, direction, b):
    """Allow tile b on the `direction` side of tile a (and the mirror rule)."""
    ADJACENCY[direction][a].add(b)
    ADJACENCY[OPPOSITE[direction]][b].add(a)


def _build_rules():
    for d in DIRECTIONS:
        # walls join walls
        _allow(WALL, d, WALL)                 
        for a in WALKABLE:
            # walkable tiles may touch walls
            _allow(a, d, WALL) 
            for b in WALKABLE:
                # walkable tiles may touch each other
                _allow(a, d, b) 

    # Doors: walls on two opposite sides, walkable tiles on the other two.
    for door in {DOOR_HZ} | LOCKED_DOORS_H:
        _allow(door, "left", WALL)
        _allow(door, "right", WALL)
        for f in WALKABLE:
            _allow(door, "up", f)
            _allow(door, "down", f)
    for door in {DOOR_VER} | LOCKED_DOORS_V:
        _allow(door, "up", WALL)
        _allow(door, "down", WALL)
        for f in WALKABLE:
            _allow(door, "left", f)
            _allow(door, "right", f)

_build_rules()


def check_rules_symmetric():
    """If b may sit right of a, a must be allowed left of b. Returns problems."""
    problems = []
    for d, rules in ADJACENCY.items():
        for a, allowed in rules.items():
            for b in allowed:
                if a not in ADJACENCY[OPPOSITE[d]][b]:
                    problems.append((a, d, b))
    return problems   

# ENTRANCES: where START and EXIT may go
# START and EXIT are entrances in the map's outer wall, like doors to the
# outside: on the border but not in a corner, with wall on both sides along
# the border, and on OPPOSITE sides of the map (left/right or top/bottom).
# both generators place them this way, and validity.py checks it.
SIDES = ("left", "right", "top", "bottom")
OPPOSITE_SIDE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}


def border_cell(side, i):
    """The (x, y) of the i-th non-corner cell on a side of the map.

    i is taken modulo the number of non-corner cells on that side, so any
    whole number gives a valid position.
    """
    width, height = GRID_SIZE
    if side in ("left", "right"):
        y = 1 + i % (height - 2)
        return (0 if side == "left" else width - 1), y
    x = 1 + i % (width - 2)
    return x, (0 if side == "top" else height - 1)


def side_of(x, y, width=None, height=None):
    """Which side of the map (x, y) is on: a side name, "corner" or None.

    width and height default to GRID_SIZE; pass a grid's own size to check
    maps of other sizes (e.g. the hand-drawn test maps).
    """
    if width is None:
        width, height = GRID_SIZE
    on_x_edge = x in (0, width - 1)
    on_y_edge = y in (0, height - 1)
    if on_x_edge and on_y_edge:
        return "corner"
    if on_x_edge:
        return "left" if x == 0 else "right"
    if on_y_edge:
        return "top" if y == 0 else "bottom"
    return None


# Characters for printing maps while debugging
TILE_CHARS = {
    WALL: "#", FLOOR: ".", DOOR_HZ: "-", DOOR_VER: "|",
    ENEMY: "e", TRAP: "^", START: "S", EXIT: "X",
    KEY: "k", LOCKED_DOOR_HZ: "L", LOCKED_DOOR_VER: "L",
}


def print_map(grid):
    """Print a grid (2D array indexed [y][x]) using TILE_CHARS."""
    for row in grid:
        print("".join(TILE_CHARS[int(t)] for t in row))


if __name__ == "__main__":
    print("Tiles:", len(TILES))
    print("Symmetry problems:", check_rules_symmetric() or "none")
    print("Obstacle tiles:", sorted(OBSTACLE_TILES))
    assert set(WEIGHTS) == set(TILES), "every tile needs a weight"