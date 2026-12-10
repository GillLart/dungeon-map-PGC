# metrics for the expressive range analysis (used for both generators)
#  room and obsticle counts ,coverage, eveness
import tileset as T
from validity import label_rooms, real_rooms
import math
from collections import Counter
import numpy as np
from scipy import stats

# settings for bins per room count and obsticle counts groupings/ for pilot is 1 and to but obsticles may need more bins
ROOM_BIN_WIDTH = 1    
OBSTACLE_BIN_WIDTH = 2  

# rooms must be a minimum of 2x2
# 2x2 block of walkable tiles, so one-tile-wide hallways are not rooms.
# If False, every walkable area separated by walls or doors is a room.
ROOMS_NEED_2X2 = True

# a region is a room if it contains atleast one 2x2 block of walkable tiles
#num of seprate floor regions bounded by walls and doors (find using flood fill on the grid)
def count_rooms(grid):
    #Number of rooms: walkable areas split by walls and doors
    grid = np.asarray(grid)
    labels, n_regions = label_rooms(grid)
    if not ROOMS_NEED_2X2:
        return n_regions

    # same definition of a room as validity.py uses
    return len(real_rooms(labels))

# total obsticles, and a count for each type 
def count_obsticles(grid):
    grid = np.asarray(grid)
    enemies = int(np.count_nonzero(grid == T.ENEMY))
    traps = int(np.count_nonzero(grid == T.TRAP))
    locked = int(np.count_nonzero(np.isin(grid, list(T.LOCKED_DOORS))))
    return {"obstacles": enemies + traps + locked,
            "enemies": enemies, "traps": traps, "locked_doors": locked}

def map_metrics(grid):
    #Everything recorded for one map, as a dict (one CSV row)
    return {"rooms": count_rooms(grid), **count_obsticles(grid)}

#which histogram bin a map falls in
def to_bin(rooms, obsticles):

    return (rooms // ROOM_BIN_WIDTH, obsticles // OBSTACLE_BIN_WIDTH)

#count of maps in each bin,  points: list of (rooms, obstacles) pairs 
def histogram(points):

    return Counter(to_bin(r,o) for r, o in points)

# bins that eitehr genrator reached
def feasible_bins(hist_wfc, hist_ga):

    return set(hist_wfc) | set(hist_ga)

# share of feasable bins that are occupied
def coverage(hist, feasible):
    if not feasible:
        return 0.0
    occupied = sum(1 for b in feasible if hist.get(b, 0) > 0)
    return occupied / len(feasible)

# shannon entropy devided by logN
def evenness(hist, feasible):
    """Shannon entropy of maps across the feasible bins, divided by log N.

    0 means every map is in one bin; 1 means maps are spread equally across
    all N feasible bins.
    """

    n_bins = len(feasible)
    total = sum(hist.get(b, 0) for b in feasible)
    if n_bins < 2 or total == 0:
        return 0.0
    entropy = 0.0
    for b in feasible:
        count = hist.get(b, 0)
        if count:
            p = count / total
            entropy -= p * math.log(p)
    return entropy / math.log(n_bins)

# coverage and evenness on the first n maps, for growing n
def saturation(points_wfc, points_ga, steps):
    """For each n in steps, coverage and evenness of each generator's first
    n maps. Feasible bins come from ALL maps of both generators, so every n
    is measured against the same set of bins."""
    feasible = feasible_bins(histogram(points_wfc), histogram(points_ga))
    rows = []
    for n in steps:
        for name, points in (("WFC", points_wfc), ("GA", points_ga)):
            hist = histogram(points[:n])
            rows.append({"n": n, "generator": name,
                         "coverage": coverage(hist, feasible),
                         "evenness": evenness(hist, feasible)})
    return rows

# H1: permutation test of the coverage and evenness differences
def diversity_permutation_test(points_wfc, points_ga, n_perm=999, seed=0):
    """Is the GA's coverage / evenness higher than WFC's by more than chance?

    Shuffles which maps belong to which generator n_perm times and counts how
    often the shuffled difference (GA - WFC) is at least as large as the real
    one. One-sided, as H1 predicts the GA is higher. The feasible bins are
    the same for every shuffle (all bins reached by the pooled maps).
    Returns {"coverage_diff", "coverage_p", "evenness_diff", "evenness_p"}.
    """
    pooled = list(points_wfc) + list(points_ga)
    n_wfc = len(points_wfc)
    feasible = set(histogram(pooled))

    def diffs(wfc_pts, ga_pts):
        h_w, h_g = histogram(wfc_pts), histogram(ga_pts)
        return (coverage(h_g, feasible) - coverage(h_w, feasible),
                evenness(h_g, feasible) - evenness(h_w, feasible))

    observed = diffs(points_wfc, points_ga)
    rng = np.random.default_rng(seed)
    at_least = [0, 0]
    for _ in range(n_perm):
        order = rng.permutation(len(pooled))
        shuffled = [pooled[i] for i in order]
        d = diffs(shuffled[:n_wfc], shuffled[n_wfc:])
        for k in (0, 1):
            at_least[k] += d[k] >= observed[k]
    return {"coverage_diff": observed[0], "coverage_p": (at_least[0] + 1) / (n_perm + 1),
            "evenness_diff": observed[1], "evenness_p": (at_least[1] + 1) / (n_perm + 1)}
# H2: do WFC's rejected maps have more rooms / obstacles than its valid ones?
def failure_trend_test(valid_points, rejected_points, n_perm=999, seed=0):
    """One-sided permutation tests: is the mean room count, and separately the
    mean obstacle count, higher in rejected finished maps than in valid ones?
    (If so, WFC fails more often as rooms and obstacles increase.)

    Shuffles the valid/rejected labels n_perm times and counts how often the
    shuffled difference (rejected mean - valid mean) is at least as large as
    the real one. Makes no assumption about the shape of the distributions.
    Also returns the failure rate per obstacle bin, for a table or plot.
    """
    out = {}
    rng = np.random.default_rng(seed)
    for i, axis in enumerate(("rooms", "obstacles")):
        v = np.array([p[i] for p in valid_points], dtype=float)
        r = np.array([p[i] for p in rejected_points], dtype=float)
        if len(v) and len(r):
            observed = r.mean() - v.mean()
            pooled = np.concatenate([r, v])
            at_least = 0
            for _ in range(n_perm):
                shuffled = rng.permutation(pooled)
                at_least += shuffled[:len(r)].mean() - shuffled[len(r):].mean() >= observed
            out[f"{axis}_mean_valid"] = float(v.mean())
            out[f"{axis}_mean_rejected"] = float(r.mean())
            out[f"{axis}_diff"] = float(observed)
            out[f"{axis}_p"] = (at_least + 1) / (n_perm + 1)
    rate = {}
    for points, failed in ((valid_points, 0), (rejected_points, 1)):
        for _, o in points:
            b = o // OBSTACLE_BIN_WIDTH * OBSTACLE_BIN_WIDTH
            n, f = rate.get(b, (0, 0))
            rate[b] = (n + 1, f + failed)
    out["failure_rate_by_obstacles"] = {b: (f / n, n) for b, (n, f) in sorted(rate.items())}
    return out

# e-distance between the two sets of (rooms, obsticles) points, (with a permutation p-value)
def e_distance_test(points_a, points_b, n_perm=999, seed=0, standardise=True):
    """Energy distance between two sets of (rooms, obstacles) points,
    with a permutation-test p-value.

    e = 2 E|A - B| - E|A - A'| - E|B - B'|, which is 0 when the two
    distributions are identical and grows as they differ.

    The axes are on different scales, so by default both are standardised
    with the pooled mean and standard deviation before measuring distances.

    Points are whole numbers with many repeats, so distances are computed
    between unique points only and weighted by how often each occurs; this
    keeps the test fast even for thousands of maps.
    Returns (e_distance, p_value).
    """
    a = np.asarray(points_a, dtype=float)
    b = np.asarray(points_b, dtype=float)
    pooled = np.vstack([a, b])
    n_a = len(a)

    unique, index = np.unique(pooled, axis=0, return_inverse=True)
    index = index.ravel()
    coords = unique.copy()
    if standardise:
        sd = pooled.std(axis=0)
        sd[sd == 0] = 1.0
        coords = (coords - pooled.mean(axis=0)) / sd
    dist = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))

    def energy(is_a):
        w_a = np.bincount(index[is_a], minlength=len(unique)).astype(float)
        w_b = np.bincount(index[~is_a], minlength=len(unique)).astype(float)
        n1, n2 = w_a.sum(), w_b.sum()
        between = w_a @ dist @ w_b / (n1 * n2)
        within_a = w_a @ dist @ w_a / (n1 * n1)
        within_b = w_b @ dist @ w_b / (n2 * n2)
        return 2 * between - within_a - within_b

    labels = np.zeros(len(pooled), dtype=bool)
    labels[:n_a] = True
    observed = energy(labels)

    rng = np.random.default_rng(seed)
    at_least_as_large = 0
    for _ in range(n_perm):
        if energy(rng.permutation(labels)) >= observed:
            at_least_as_large += 1
    p_value = (at_least_as_large + 1) / (n_perm + 1)
    return float(observed), float(p_value)

# correlation between room and obsticle counts 
def axis_correlation(points):
    """Spearman correlation between room count and obstacle count.

    If it is high, the two axes carry overlapping information, and
    obstacles per room should be used instead.
    """
    pts = np.asarray(points)
    rho, p_value = stats.spearmanr(pts[:, 0], pts[:, 1])
    return float(rho), float(p_value)