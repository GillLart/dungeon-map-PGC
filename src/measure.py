# room and obsticle counts ,coverage, eveness
import tileset as T

# a regiom is a room if it contains atleast one 2x2 block of walkable tiles
def is_room():

    return NotImplemented

#num of seprate floor regions bounded by walls and doors (find using flood fill on the grid)
def count_rooms(grid):

    return NotImplemented

# total obsticles, and a count for each type 
def count_obsticles(grid):

    return NotImplemented

#which histogram bin a map falls in
def to_bin(rooms, obsticles):

    return NotImplemented

#count of maps in each bin 
def histogram(maps):

    return NotImplemented

# bins that eitehr genrator reached
def feasible_bins(hist_wfc, hist_ga):

    return NotImplemented 

# share of feasable bins that are occupied
def coverage(hist, feasible):

    return NotImplemented

# shannon entropy devided by logN
def evenness(hist, feasible):

    return NotImplemented

# e-distance between the two sets of (rooms, obsticles) points, (with a permutation p-value)
def e_distance_test(points_a, points_b, n_perm):

    return NotImplemented

# correlation between room and obsticle counts 
def axis_correlation(points):

    return NotImplemented