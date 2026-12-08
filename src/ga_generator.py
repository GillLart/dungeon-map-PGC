#DEAP setup,, genome, decoder, fitness
import tileset as T
from deap import base, creator, tools

# registers the fitness type indavidual and operators with DEAPS creator and toolbox
def setup_deap():

    return NotImplemented

# a random room list (room count drawn evenly from defined range) and obsticle list 
def random_indavidual(rng):

    return NotImplemented

# turns the room and obsticle list into a tile grid 
# Place walls and doors correctly here, so most adjacency rules hold automatically (the Yiu et al. risk)
def decode(indavidual):

    return NotImplemented

# never reward room or obsticle counts
def evaluate(indavidual):

    return NotImplemented

# swaps parts of two room lists
def crossover(a, b):

    return NotImplemented

# adds removes moves or resizes a room or obsicle
def mutate():

    return NotImplemented 

# one ga run, stop when a valid map appears or the evaluation budget is used up.
# returns the map and evaluations used
def gen_valid_map(rng, budget):

    return NotImplemented  