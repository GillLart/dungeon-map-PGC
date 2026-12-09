#Checks for measure.py. Run from the project folder:
#python tests\test_measure.py

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure as M
from test_validity import parse

failed = 0
def check(name, ok, detail=""):
    global failed
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")

# Two rooms joined by a hallway between two doors, plus one enemy and a locked door.
grid = parse("""
    ###############
    #S.e#.......#.#
    #...|.......|.#
    #...#.......#X#
    #####L#########
    #k..........#.#
    ###############""")
m = M.map_metrics(grid)
check("rooms (2x2 rule): two rooms, hallways excluded", m["rooms"] == 2, m)
M.ROOMS_NEED_2X2 = False
check("rooms (no 2x2 rule, hallways count)", M.count_rooms(grid) == 5, M.count_rooms(grid))
M.ROOMS_NEED_2X2 = True
check("obstacles", m["obstacles"] == 2 and m["enemies"] == 1 and m["locked_doors"] == 1, m)

# Coverage and evenness.
pts_even = [(r, 2 * o) for r in range(4) for o in range(4)]          # 16 bins, 1 map each
pts_clumped = [(0, 0)] * 15 + [(3, 6)]                                 # 2 bins
h_even, h_clump = M.histogram(pts_even), M.histogram(pts_clumped)
feas = M.feasible_bins(h_even, h_clump)
check("coverage even = 1", abs(M.coverage(h_even, feas) - 1) < 1e-9)
check("coverage clumped = 2/16", abs(M.coverage(h_clump, feas) - 2 / 16) < 1e-9)
check("evenness even = 1", abs(M.evenness(h_even, feas) - 1) < 1e-9)
check("evenness clumped is low", M.evenness(h_clump, feas) < 0.15, round(M.evenness(h_clump, feas), 3))

# e-distance: same distribution vs shifted distribution.
rng = np.random.default_rng(1)
same_a = np.column_stack([rng.integers(3, 15, 1000), rng.integers(0, 20, 1000)])
same_b = np.column_stack([rng.integers(3, 15, 1000), rng.integers(0, 20, 1000)])
shift_b = np.column_stack([rng.integers(6, 18, 1000), rng.integers(0, 20, 1000)])
e1, p1 = M.e_distance_test(same_a, same_b, n_perm=499)
e2, p2 = M.e_distance_test(same_a, shift_b, n_perm=499)
check("e-distance: same distributions not significant", p1 > 0.05, f"(e={e1:.4f}, p={p1:.3f})")
check("e-distance: shifted distributions significant", p2 < 0.01, f"(e={e2:.4f}, p={p2:.3f})")

rho, _ = M.axis_correlation(same_a)
check("correlation of independent axes is near 0", abs(rho) < 0.1, round(rho, 3))

print(f"\n{'all passed' if not failed else f'{failed} failed'}")
sys.exit(1 if failed else 0)