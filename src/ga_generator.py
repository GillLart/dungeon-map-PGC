#DEAP setup,, genome, decoder, fitness

import random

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
N_COLOURS = len(T.COLOURS)


# Genome
# An individual is a dict:
#   "rooms":   [[x, y, w, h, bend], ...]   interior rectangle; bend chooses
#                                          the corridor's turn direction
#   "objects": [[kind, colour, room, rx, ry], ...]   enemy, trap or key
#                                          placed inside a room
#   "locks":   [[corridor, colour], ...]   locks the door where that
#                                          corridor enters its target room
#   "start":   [room, rx, ry]
#   "exit":    [room, rx, ry]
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
            random.randrange(N_COLOURS), random.randrange(100),
            random.randrange(100), random.randrange(100)]


def _random_lock():
    return [random.randrange(100), random.randrange(N_COLOURS)]


def _random_place():
    return [random.randrange(100), random.randrange(100), random.randrange(100)]

# a random room list (room count drawn evenly from defined range) and obsticle list 
def random_individual():
    """A random genome; its room count is drawn uniformly from INITIAL_ROOMS."""
    return creator.Individual(
        rooms=[_random_room() for _ in range(random.randint(*INITIAL_ROOMS))],
        objects=[_random_object() for _ in range(random.randint(*INITIAL_OBJECTS))],
        locks=[_random_lock() for _ in range(random.randint(*INITIAL_LOCKS))],
        start=_random_place(),
        exit=_random_place(),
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
    2. Carve each room's interior as floor.
    3. Join each room to the previous one with an L-shaped corridor; where
       the corridor crosses a room's wall, place a door oriented to suit it.
    4. Lock the chosen doors, then place enemies, traps and keys in rooms.
    5. Place exactly one start and one exit last, so nothing overwrites them.
    """
    width, height = T.GRID_SIZE
    grid = np.full((height, width), T.WALL)
    rooms = individual["rooms"]
    if not rooms:
        return grid

    interior = np.zeros((height, width), dtype=bool)
    for x, y, w, h, _ in rooms:
        interior[y:y + h, x:x + w] = True
    grid[interior] = T.FLOOR

    # Corridors and doors. door_cells[k] is where corridor k enters room k.
    door_cells = {}
    for k in range(1, len(rooms)):
        ax, ay = _centre(rooms[k - 1])
        bx, by = _centre(rooms[k])
        if rooms[k][4]:   # horizontal leg first, then vertical
            path = _line(ax, ay, bx, ay) + _line(bx, ay, bx, by)[1:]
        else:             # vertical leg first, then horizontal
            path = _line(ax, ay, ax, by) + _line(ax, by, bx, by)[1:]

        for i, (cx, cy) in enumerate(path):
            if interior[cy, cx]:
                continue
            px, py = path[i - 1] if i else (cx, cy)
            moving_horizontally = cy == py
            next_cell = path[i + 1] if i + 1 < len(path) else (cx, cy)
            enters_room = interior[next_cell[1], next_cell[0]]
            leaves_room = interior[py, px]
            if (enters_room or leaves_room) and grid[cy, cx] == T.WALL:
                grid[cy, cx] = T.DOOR_VER if moving_horizontally else T.DOOR_HZ
                if enters_room and _room_at(rooms, *next_cell) == k:
                    door_cells[k] = (cx, cy)
            elif grid[cy, cx] == T.WALL:
                grid[cy, cx] = T.FLOOR

    # Locked doors.
    if door_cells:
        corridors = sorted(door_cells)
        for corridor, colour in individual["locks"]:
            cx, cy = door_cells[corridors[corridor % len(corridors)]]
            name = T.COLOURS[colour % N_COLOURS]
            if grid[cy, cx] == T.DOOR_HZ:
                grid[cy, cx] = T.LOCKED_DOOR_HZ[name]
            elif grid[cy, cx] == T.DOOR_VER:
                grid[cy, cx] = T.LOCKED_DOOR_VER[name]

    # Enemies, traps and keys inside rooms.
    for kind, colour, room, rx, ry in individual["objects"]:
        cx, cy = _cell_in_room(rooms[room % len(rooms)], rx, ry)
        if kind == KIND_ENEMY:
            grid[cy, cx] = T.ENEMY
        elif kind == KIND_TRAP:
            grid[cy, cx] = T.TRAP
        else:
            grid[cy, cx] = T.KEY[T.COLOURS[colour % N_COLOURS]]

    # Exactly one start and one exit. If both genes point at the same cell,
    # the exit moves one cell along (every room is at least 2 wide).
    room, rx, ry = individual["start"]
    start_room = rooms[room % len(rooms)]
    sx, sy = _cell_in_room(start_room, rx, ry)
    room, rx, ry = individual["exit"]
    exit_room = rooms[room % len(rooms)]
    ex, ey = _cell_in_room(exit_room, rx, ry)
    if (ex, ey) == (sx, sy):
        ex, ey = _cell_in_room(exit_room, rx + 1, ry)
    grid[sy, sx] = T.START
    grid[ey, ex] = T.EXIT
    return grid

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
        individual[random.choice(("start", "exit"))] = _random_place()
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
    """
    random.seed(int(rng.integers(2**32)))   # DEAP uses Python's random module
    result = {"grid": None, "attempts": 0, "generations": 0, "best_history": []}

    def evaluate_all(individuals):
        for ind in individuals:
            if result["attempts"] >= budget:
                return None
            ind.fitness.values = toolbox.evaluate(ind)
            result["attempts"] += 1
            if ind.fitness.values[0] == 0:
                return ind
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