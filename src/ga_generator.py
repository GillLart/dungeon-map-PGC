#DEAP setup,, genome, decoder, fitness

import random
from collections import Counter

import numpy as np
import tileset as T
from deap import base, creator, tools
from validity import find_violations

POP_SIZE = 50
# chance a pair of parents is crossed over
CX_PROB = 0.7  
# chance an individual is mutated         
MUT_PROB = 0.2           
TOURNAMENT_SIZE = 3

# room count of random starting individuals (uniform)
INITIAL_ROOMS = (3, 10) 
# room interior width/height range (2 = smallest real room)
ROOM_SIDE = (2, 6)
# enemies, traps and keys in a starting individual       
INITIAL_OBJECTS = (0, 12) 
# locked doors in a starting individual 
INITIAL_LOCKS = (0, 3)     

# Object kinds stored in genes.
KIND_ENEMY, KIND_TRAP, KIND_KEY = 0, 1, 2


# Genome
# An individual is a dict:
#   "rooms":   [[x, y, w, h, bend], ...]   interior rectangle; bend chooses
#                                          the corridor's turn direction
#   "objects": [[kind, room, rx, ry], ...]   enemy, trap or key
#                                          placed inside a room
#   "locks":   [[corridor], ...]          locks the door where that
#                                          corridor enters its target room
#   "start":   [side, position]           entrance in the outer wall
#   "exit":    [position]                 entrance on the side opposite START
# Room, corridor and position numbers are taken modulo the current number of
# rooms / room size, so genes stay usable when rooms are added or removed.

if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", dict, fitness=creator.FitnessMax)

def _random_room():
    width, height = T.GRID_SIZE
    w = random.randint(*ROOM_SIDE)
    h = random.randint(*ROOM_SIDE)
    x = random.randint(1, width - 1 - w)    # leaves room for the wall ring
    y = random.randint(1, height - 1 - h)
    return [x, y, w, h, random.randint(0, 1)]


def _random_object():
    return [random.choice((KIND_ENEMY, KIND_TRAP, KIND_KEY)),
            random.randrange(100), random.randrange(100), random.randrange(100)]


def _random_lock():
    return [random.randrange(100)]


def _random_start():
    return [random.randrange(len(T.SIDES)), random.randrange(1000)]


def _random_exit():
    return [random.randrange(1000)]

# a random room list (room count drawn evenly from defined range) and obsticle list 
def random_individual():
    """A random genome; its room count is drawn uniformly from INITIAL_ROOMS."""
    return creator.Individual(
        rooms=[_random_room() for _ in range(random.randint(*INITIAL_ROOMS))],
        objects=[_random_object() for _ in range(random.randint(*INITIAL_OBJECTS))],
        locks=[_random_lock() for _ in range(random.randint(*INITIAL_LOCKS))],
        start=_random_start(),
        exit=_random_exit(),
    )

 
# Decoder: genome -> tile grid

def _cell_in_room(room, rx, ry):
    x, y, w, h, _ = room
    return x + rx % w, y + ry % h

# turns the room and obsticle list into a tile grid 
# Place walls and doors correctly here, so most adjacency rules hold automatically (the Yiu et al. risk)
def decode(individual):
    """Build the tile grid (indexed [y, x]) described by a genome.

    1. Start from solid wall.
    2. Carve each room's interior as floor, skipping any room that would
       overlap an earlier room or its wall ring, so rooms never merge
       (as in So et al. 2024, who exclude overlapping rooms).
    3. Join each room to the previous one with an L-shaped corridor; where
       the corridor crosses a room's wall, place a door oriented to suit it.
    4. Put START in the outer wall and EXIT on the opposite side, and join
       each to its nearest room with a corridor in the same way.
    5. Lock the chosen doors, then place enemies, traps and keys in rooms.
    """
    width, height = T.GRID_SIZE
    grid = np.full((height, width), T.WALL)
    rooms = separate_rooms(individual["rooms"])
    if not rooms:
        return grid

    interior = np.zeros((height, width), dtype=bool)
    for x, y, w, h, _ in rooms:
        interior[y:y + h, x:x + w] = True
    grid[interior] = T.FLOOR

    # Corridors between rooms. door_cells[k] is where corridor k enters room k.
    door_cells = {}
    for k in range(1, len(rooms)):
        ax, ay = _centre(rooms[k - 1])
        bx, by = _centre(rooms[k])
        path = _l_path(ax, ay, bx, by, horizontal_first=bool(rooms[k][4]))
        for cell, room_entered in _carve(grid, interior, rooms, path):
            if room_entered == k:
                door_cells[k] = cell

    # Entrances: START on one side, EXIT on the opposite side, each joined to
    # its nearest room. The first path cell is the entrance itself (in the
    # outer wall), so carving starts from the cell inside it.
    side_index, start_pos = individual["start"]
    start_side = T.SIDES[side_index % len(T.SIDES)]
    (exit_pos,) = individual["exit"]
    for side, pos, tile in ((start_side, start_pos, T.START),
                            (T.OPPOSITE_SIDE[start_side], exit_pos, T.EXIT)):
        ex, ey = T.border_cell(side, pos)
        rx, ry = min((_centre(r) for r in rooms),
                     key=lambda c: abs(c[0] - ex) + abs(c[1] - ey))
        path = _l_path(ex, ey, rx, ry, horizontal_first=side in ("left", "right"))
        _carve(grid, interior, rooms, path, skip_first=True)
        grid[ey, ex] = tile

    # Locked doors.
    if door_cells:
        corridors = sorted(door_cells)
        for (corridor,) in individual["locks"]:
            cx, cy = door_cells[corridors[corridor % len(corridors)]]
            if grid[cy, cx] == T.DOOR_HZ:
                grid[cy, cx] = T.LOCKED_DOOR_HZ
            elif grid[cy, cx] == T.DOOR_VER:
                grid[cy, cx] = T.LOCKED_DOOR_VER

    # Enemies, traps and keys inside rooms.
    for kind, room, rx, ry in individual["objects"]:
        cx, cy = _cell_in_room(rooms[room % len(rooms)], rx, ry)
        if kind == KIND_ENEMY:
            grid[cy, cx] = T.ENEMY
        elif kind == KIND_TRAP:
            grid[cy, cx] = T.TRAP
        else:
            grid[cy, cx] = T.KEY
    return grid


# keeps rooms in genome order, skipping any that would overlap an earlier
# kept room or its wall ring; kept rooms are separated by at least one wall,
# so they never merge into one area
def separate_rooms(rooms):
    kept = []
    for room in rooms:
        x, y, w, h, _ = room
        clashes = any(x < kx + kw + 1 and kx < x + w + 1 and
                      y < ky + kh + 1 and ky < y + h + 1
                      for kx, ky, kw, kh, _ in kept)
        if not clashes:
            kept.append(room)
    return kept


def _l_path(x0, y0, x1, y1, horizontal_first):
    """Cells on an L-shaped path from (x0, y0) to (x1, y1)."""
    if horizontal_first:
        return _line(x0, y0, x1, y0) + _line(x1, y0, x1, y1)[1:]
    return _line(x0, y0, x0, y1) + _line(x0, y1, x1, y1)[1:]


def _carve(grid, interior, rooms, path, skip_first=False):
    """Carve a corridor along path: floor through solid wall, and a door
    wherever the path crosses into or out of a room.

    Returns [(door cell, index of the room it opens into, or None), ...].
    """
    doors = []
    for i, (cx, cy) in enumerate(path):
        if (skip_first and i == 0) or interior[cy, cx]:
            continue
        px, py = path[i - 1] if i else (cx, cy)
        moving_horizontally = cy == py
        nx, ny = path[i + 1] if i + 1 < len(path) else (cx, cy)
        enters_room = interior[ny, nx]
        leaves_room = interior[py, px]
        if (enters_room or leaves_room) and grid[cy, cx] == T.WALL:
            grid[cy, cx] = T.DOOR_VER if moving_horizontally else T.DOOR_HZ
            doors.append(((cx, cy), _room_at(rooms, nx, ny) if enters_room else None))
        elif grid[cy, cx] == T.WALL:
            grid[cy, cx] = T.FLOOR
    return doors


def _centre(room):
    x, y, w, h, _ = room
    return x + w // 2, y + h // 2


def _line(x0, y0, x1, y1):
    """Cells on a straight horizontal or vertical line, both ends included."""
    if y0 == y1:
        step = 1 if x1 >= x0 else -1
        return [(x, y0) for x in range(x0, x1 + step, step)]
    step = 1 if y1 >= y0 else -1
    return [(x0, y) for y in range(y0, y1 + step, step)]


def _room_at(rooms, x, y):
    """Index of the last room whose interior contains (x, y), or None."""
    found = None
    for i, (rx, ry, w, h, _) in enumerate(rooms):
        if rx <= x < rx + w and ry <= y < ry + h:
            found = i
    return found


# never reward room or obsticle counts
def evaluate(individual):
    #Fitness = minus the number of validity violations. 0 means vali
    return (-len(find_violations(decode(individual))),)

def _swap_tails(a, b):
    #One-point crossover for two lists of different lengths
    i = random.randint(0, len(a))
    j = random.randint(0, len(b))
    a[i:], b[j:] = b[j:], a[i:]

# swaps parts of two room lists
def crossover(a, b):
    #Swap the tails of the room, object and lock lists; maybe swap start/exit
    for key in ("rooms", "objects", "locks"):
        _swap_tails(a[key], b[key])
    if not a["rooms"]:
        a["rooms"].append(_random_room())
    if not b["rooms"]:
        b["rooms"].append(_random_room())
    for key in ("start", "exit"):
        if random.random() < 0.5:
            a[key], b[key] = b[key], a[key]
    return a, b

# adds removes moves or resizes a room or obsicle
def mutate(individual):
    """Make one random structural change."""
    rooms, objects, locks = individual["rooms"], individual["objects"], individual["locks"]
    choice = random.randrange(9)
    if choice == 0:                                   # move or resize a room
        rooms[random.randrange(len(rooms))] = _random_room()
    elif choice == 1:                                 # add a room
        rooms.insert(random.randint(0, len(rooms)), _random_room())
    elif choice == 2 and len(rooms) > 1:              # remove a room
        rooms.pop(random.randrange(len(rooms)))
    elif choice == 3:                                 # add an object
        objects.append(_random_object())
    elif choice == 4 and objects:                     # remove an object
        objects.pop(random.randrange(len(objects)))
    elif choice == 5 and objects:                     # change an object
        objects[random.randrange(len(objects))] = _random_object()
    elif choice == 6:                                 # add a lock
        locks.append(_random_lock())
    elif choice == 7 and locks:                       # remove a lock
        locks.pop(random.randrange(len(locks)))
    else:                                             # move the start or exit
        if random.random() < 0.5:
            individual["start"] = _random_start()
        else:
            individual["exit"] = _random_exit()
    return (individual,)


toolbox = base.Toolbox()
toolbox.register("individual", random_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate", evaluate)
toolbox.register("mate", crossover)
toolbox.register("mutate", mutate)
toolbox.register("select", tools.selTournament, tournsize=TOURNAMENT_SIZE)

# one ga run, stop when a valid map appears or the evaluation budget is used up.
# returns the map and evaluations used
def gen_valid_map(rng, budget):
    """Evolve until a valid map appears or `budget` evaluations are used.

    Returns a dict:
      grid          the valid map, or None if the budget ran out
      attempts      candidate maps checked (fitness evaluations)
      generations   generations completed
      best_history  best fitness after each generation (0 = valid)
      failed_checks candidates rejected by validity.py
      failure_kinds Counter of violation kinds across rejected candidates
    """
    random.seed(int(rng.integers(2**32)))   # DEAP uses Python's random module
    result = {"grid": None, "attempts": 0, "generations": 0, "best_history": [],
              "failed_checks": 0, "failure_kinds": Counter()}

    def evaluate_all(individuals):
        for ind in individuals:
            if result["attempts"] >= budget:
                return None
            # same as toolbox.evaluate, but keeps the violations to classify failures
            violations = find_violations(decode(ind))
            ind.fitness.values = (-len(violations),)
            result["attempts"] += 1
            if not violations:
                return ind
            result["failed_checks"] += 1
            result["failure_kinds"].update({kind for kind, _ in violations})
        return None

    population = toolbox.population(n=POP_SIZE)
    found = evaluate_all(population)

    while found is None and result["attempts"] < budget:
        offspring = [toolbox.clone(ind) for ind in toolbox.select(population, len(population))]
        for a, b in zip(offspring[::2], offspring[1::2]):
            if random.random() < CX_PROB:
                toolbox.mate(a, b)
                del a.fitness.values, b.fitness.values
        for ind in offspring:
            if random.random() < MUT_PROB:
                toolbox.mutate(ind)
                del ind.fitness.values

        found = evaluate_all([ind for ind in offspring if not ind.fitness.valid])
        population = [ind for ind in offspring if ind.fitness.valid]
        if len(population) < POP_SIZE:   # budget ran out mid-generation
            break
        result["generations"] += 1
        result["best_history"].append(max(ind.fitness.values[0] for ind in population))

    if found is not None:
        result["grid"] = decode(found)
    return result