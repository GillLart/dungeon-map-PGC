"""Sanity checks for ga_generator.py. Run from the project folder:
    python tests\test_ga.py
"""
import random
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import tileset as T
import ga_generator as G
from validity import is_valid

def border_ok(g):
    """Border is all wall except one START and one EXIT on opposite sides."""
    border = np.zeros(g.shape, dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    values = g[border]
    if (values == T.START).sum() != 1 or (values == T.EXIT).sum() != 1:
        return False
    if not np.isin(values, [T.WALL, T.START, T.EXIT]).all():
        return False
    (sy, sx), (ey, ex) = np.argwhere(g == T.START)[0], np.argwhere(g == T.EXIT)[0]
    return T.OPPOSITE_SIDE.get(T.side_of(sx, sy)) == T.side_of(ex, ey)

ok = True
def check(name, passed):
    global ok
    ok &= bool(passed)
    print(f"{'PASS' if passed else 'FAIL'}  {name}")

random.seed(0)
grids = [G.decode(G.random_individual()) for _ in range(200)]
w, h = T.GRID_SIZE
check("decoded maps have the grid size", all(g.shape == (h, w) for g in grids))
check("wall border with START and EXIT on opposite sides",
      all(border_ok(g) for g in grids))
check("every decoded map has exactly one start and one exit",
      all((g == T.START).sum() == 1 and (g == T.EXIT).sum() == 1 for g in grids))

def rooms_separate(rooms):
    for i, (x, y, w, h, _) in enumerate(rooms):
        for kx, ky, kw, kh, _ in rooms[:i]:
            if x < kx + kw + 1 and kx < x + w + 1 and y < ky + kh + 1 and ky < y + h + 1:
                return False
    return True

random.seed(1)
check("kept rooms never overlap each other or each other's walls",
      all(rooms_separate(G.separate_rooms(G.random_individual()["rooms"])) for _ in range(500)))

ind = G.random_individual()
copy = G.toolbox.clone(ind)
copy["rooms"].append([1, 1, 2, 2, 0])
check("clones are independent copies", len(copy["rooms"]) == len(ind["rooms"]) + 1)

r1 = G.gen_valid_map(np.random.default_rng(3), budget=2000)
r2 = G.gen_valid_map(np.random.default_rng(3), budget=2000)
check("a GA run finds a valid map within 2000 evaluations",
      r1["grid"] is not None and is_valid(r1["grid"]))
check("same seed gives the same map",
      r1["grid"] is not None and np.array_equal(r1["grid"], r2["grid"]))
print(f"\nthat run used {r1['attempts']} evaluations over {r1['generations']} generations")
if r1["grid"] is not None:
    T.print_map(r1["grid"])
sys.exit(0 if ok else 1)