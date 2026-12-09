#test for src/validity.py

"""
Characters: # wall  . floor  - | doors  e enemy  ^ trap  S start  X exit
            r b g keys   R B G locked doors (orientation worked out from walls)
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tileset as T
from validity import find_violations

SIMPLE = {"#": T.WALL, ".": T.FLOOR, "-": T.DOOR_HZ, "|": T.DOOR_VER,
          "e": T.ENEMY, "^": T.TRAP, "S": T.START, "X": T.EXIT}
for c in T.COLOURS:
    SIMPLE[c[0].lower()] = T.KEY[c]


def parse(text):
    rows = [r.strip() for r in text.strip().splitlines()]
    h, w = len(rows), len(rows[0])
    grid = np.full((h, w), T.WALL)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in SIMPLE:
                grid[y, x] = SIMPLE[ch]
            # locked door: H if walls left and right, else V    
            else:  
                colour = next(c for c in T.COLOURS if c[0] == ch)
                left = row[x - 1] if x > 0 else "#"
                right = row[x + 1] if x < w - 1 else "#"
                horizontal = left == "#" and right == "#"
                grid[y, x] = (T.LOCKED_DOOR_HZ if horizontal else T.LOCKED_DOOR_VER)[colour]
    return grid


CASES = [
    ("valid: key opens door to exit", True, """
        #########
        #S..#...#
        #.r.R.X.#
        #...#...#
        #########"""),
    ("valid: unlocked door, enemy, trap", True, """
        #########
        #S.e|.^X#
        #...#...#
        #########"""),
    ("key behind its own door", False, """
        #########
        #S..#...#
        #...R.r.#
        #...#.X.#
        #########"""),
    ("no exit", False, """
        #######
        #S...e#
        #######"""),
    ("room sealed off", False, """
        ##########
        #S.X#....#
        ##########"""),
    ("door with floor above and below it", False, """
        #######
        #S.|.X#
        #.....#
        #######"""),
    ("key with no door", False, """
        #######
        #S.r.X#
        #######"""),
    ("chain: red key, then blue key", True, """
        #############
        #S.r#..b#...#
        #...R...B.X.#
        #...#...#...#
        #############"""),
    ("six-colour chain", True, """
        ########################
        #S.r#.b#.g#.y#.p#.o#...#
        #...R..B..G..Y..P..O.X.#
        #...#..#..#..#..#..#...#
        ########################"""),
    ("yellow key behind yellow door", False, """
        ########################
        #S.r#.b#.g#.p#.y#.o#...#
        #...R..B..G..Y..P..O.X.#
        #...#..#..#..#..#..#...#
        ########################"""),
    ("two yellow keys", False, """
        #########
        #S..#.y.#
        #...Y.X.#
        #.y.#...#
        #########"""),        
]

if __name__ == "__main__":
    failed = 0
    for name, expected, text in CASES:
        violations = find_violations(parse(text))
        ok = (len(violations) == 0) == expected
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: "
            f"{'valid' if not violations else violations}")
    print(f"\n{len(CASES) - failed}/{len(CASES)} tests passed")
    sys.exit(1 if failed else 0)
