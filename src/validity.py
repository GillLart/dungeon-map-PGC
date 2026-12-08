# validity checker for WFC and GA maps
import tileset as T

# check that every pair of neighbouring tiles follows ADJECENCY (will be defined in tileset.py)
def is_adjacent(grid):
    violations = []
      
    #return violations
    return NotImplemented

# check exit, everyroom and every key must be reachable (i.e blue key comes before blue door)
def is_reachable(grid):
    violations = []
      
    #return violations
    return NotImplemented

# runs the checks and combines the results
def find_violations(grid):
    violations = []

    #return violations
    return NotImplemented

def is_valid(grid):
    valid = False 
    if len(find_violations(grid)) == 0:
        valid = True
    else:
        return valid 

    #return valid
    return valid
