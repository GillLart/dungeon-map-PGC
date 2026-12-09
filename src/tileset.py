# For tiles, adjacency rules and weights (WFC and GA will both use) 

GRID_SIZE = (25,25)
# number of colours is the max number of locked doors allowed in a map
COLOURS = ["RED", "BLUE", "GREEN", "YELLOW", "PURPLE", "ORANGE"]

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

_next_id = 8
KEY = {}

# if red then title ID of it will be LOCKED_DOOR_HZ["RED"] for a horizontal door
LOCKED_DOOR_HZ ={}
LOCKED_DOOR_VER ={}

for _c in COLOURS:
    KEY[_c] = _next_id
    LOCKED_DOOR_HZ[_c] = _next_id + 1
    LOCKED_DOOR_VER[_c] = _next_id + 2
    _next_id += 3

TILES = list(range(_next_id))

# for colour lookups used by validity.py
COLOUR_OF = {}
for _c in COLOURS:
    COLOUR_OF[KEY[_c]] = _c
    COLOUR_OF[LOCKED_DOOR_HZ[_c]] = _c
    COLOUR_OF[LOCKED_DOOR_VER[_c]] = _c

# which key tile opens a given locked-door tile
KEY_FOR_DOOR = {}
for _c in COLOURS:
    KEY_FOR_DOOR[LOCKED_DOOR_HZ[_c]] = KEY[_c] 
    KEY_FOR_DOOR[LOCKED_DOOR_VER[_c]] = KEY[_c]

KEYS = set(KEY.values())
LOCKED_DOORS_H = set(LOCKED_DOOR_HZ.values())
LOCKED_DOORS_V = set(LOCKED_DOOR_VER.values())
LOCKED_DOORS = LOCKED_DOORS_H | LOCKED_DOORS_V
DOORS = {DOOR_HZ, DOOR_VER}    

# tiles a player could stand on
WALKABLE = {FLOOR, ENEMY, TRAP, START, EXIT} | KEYS

# tiles counted on the obsticle axis of the ERA plot
OBSTACLE_TILES = {ENEMY, TRAP} | LOCKED_DOORS 

# WFC weights: how often WFC picks each tile (relative, not percentages)
WEIGHTS = {
    WALL: 6.0,
    FLOOR: 10.0,
    DOOR_HZ: 0.3,
    DOOR_VER: 0.3,
    ENEMY: 0.3,
    TRAP: 0.2,
    START: 0.05,
    EXIT: 0.05,
}
for _c in COLOURS:
    WEIGHTS[KEY[_c]] = 0.05
    WEIGHTS[LOCKED_DOOR_HZ[_c]] = 0.05
    WEIGHTS[LOCKED_DOOR_VER[_c]] = 0.05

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

# Characters for printing maps while debugging
# Keys print as the colour's lower-case initial (r, b, g) and locked doors as
# its upper-case initial (R, B, G). Colours need different initials.
TILE_CHARS = {
    WALL: "#", FLOOR: ".", DOOR_HZ: "-", DOOR_VER: "|",
    ENEMY: "e", TRAP: "^", START: "S", EXIT: "X",
}
for _c in COLOURS:
    TILE_CHARS[KEY[_c]] = _c[0].lower()
    TILE_CHARS[LOCKED_DOOR_HZ[_c]] = _c[0].upper()
    TILE_CHARS[LOCKED_DOOR_VER[_c]] = _c[0].upper()


def print_map(grid):
    """Print a grid (2D array indexed [y][x]) using TILE_CHARS."""
    for row in grid:
        print("".join(TILE_CHARS[int(t)] for t in row))


if __name__ == "__main__":
    print("Tiles:", len(TILES))
    print("Symmetry problems:", check_rules_symmetric() or "none")
    print("Key for each locked door:",
          {door: KEY_FOR_DOOR[door] for door in sorted(LOCKED_DOORS)})
    print("Obstacle tiles:", sorted(OBSTACLE_TILES))
    assert len({c[0] for c in COLOURS}) == len(COLOURS), "colour initials must differ"
    assert set(WEIGHTS) == set(TILES), "every tile needs a weight"
