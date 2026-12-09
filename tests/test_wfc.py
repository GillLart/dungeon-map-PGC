#Sanity checks for wfc_generator.py. Run from the project folder:
#python tests\test_wfc.py
#Uses a small grid so it finishes in a few seconds.

import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import tileset as T
# small grid just for the test
T.GRID_SIZE = (15, 15)          
import wfc_generator as W
from validity import is_adjacent

rng = np.random.default_rng(0)
finished, contradictions, broken, t0 = [], 0, 0, time.perf_counter()
for _ in range(10):
    grid = W.wfc_attempt(rng)
    if grid is None:
        contradictions += 1
        continue
    finished.append(grid)
    broken += bool(is_adjacent(grid))
print(f"10 attempts on 15x15: {len(finished)} finished, {contradictions} contradictions, "
      f"{(time.perf_counter() - t0) / 10 * 1000:.0f} ms each")

ok = True
if broken:
    ok = False; print(f"FAIL  {broken} finished maps break the adjacency rules")
else:
    print("PASS  every finished map obeys the adjacency rules")
walls = all((g[0] == T.WALL).all() and (g[-1] == T.WALL).all() and
            (g[:, 0] == T.WALL).all() and (g[:, -1] == T.WALL).all() for g in finished)
print(("PASS" if walls else "FAIL") + "  every finished map has a wall border")
ok &= walls

again = W.wfc_attempt(np.random.default_rng(0))
same = again is not None and finished and np.array_equal(again, W.wfc_attempt(np.random.default_rng(0)))
print(("PASS" if same else "FAIL") + "  same seed gives the same map")
ok &= bool(same)

if finished:
    print("\nExample map:"); T.print_map(finished[0])
sys.exit(0 if ok else 1)