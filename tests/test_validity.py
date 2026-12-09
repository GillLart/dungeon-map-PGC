#test for src/validity.py

"""
Characters: # wall  . floor  - | doors  e enemy  ^ trap  S start  X exit
            k key   L locked door (orientation worked out from walls)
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
SIMPLE["k"] = T.KEY


def parse(text):
    rows = [r.strip() for r in text.strip().splitlines()]
    h, w = len(rows), len(rows[0])
    grid = np.full((h, w), T.WALL)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in SIMPLE:
                grid[y, x] = SIMPLE[ch]
            # locked door: H if walls left and right, else V    
            elif ch == "L":  
                left = row[x - 1] if x > 0 else "#"
                right = row[x + 1] if x < w - 1 else "#"
                horizontal = left == "#" and right == "#"
                grid[y, x] = T.LOCKED_DOOR_HZ if horizontal else T.LOCKED_DOOR_VER
            else:
                raise ValueError(f"unknown map character {ch!r}")
    return grid


CASES = [
    ("valid: key opens door to exit", True, """
        #########
        S...#...#
        #.k.L...X
        #...#...#
        #########"""),
    ("valid: unlocked door, enemy, trap", True, """
        #########
        S.e|.^..X
        #..#....#
        #########"""),
    ("key behind its own door", False, """
        #########
        S...#...#
        #...L.k.X
        #...#...#
        #########"""),
    ("no exit", False, """
        #######
        S....e#
        #######"""),
    ("room sealed off", False, """
        ##########
        S...#....#
        #...#....X
        ##########"""),
    ("door with floor above and below it", False, """
        #######
        S..|..X
        #.....#
        #######"""),
    ("key with no locked door", False, """
        #######
        S..k..X
        #######"""),
    ("chain: key, then a second key behind the first door", True, """
        #############
        S..k#..k#...#
        #...L...L...X
        #...#...#...#
        #############"""),
    ("start inside the map", False, """
        #########
        #S..#...#
        #.k.L...X
        #...#...#
        #########"""),
    ("start in a corner", False, """
        S########
        #...#...#
        #.k.L...X
        #...#...#
        #########"""),
    ("start and exit on adjacent sides", False, """
        #####X###
        S...#...#
        #.k.L...#
        #...#...#
        #########"""),
    ("start and exit on the same side", False, """
        #########
        S.......#
        #.......#
        X.......#
        #########"""),
    ("start not between walls", False, """
        #########
        S.......X
        ........#
        #.......#
        #########"""),
    ("order matters: the right order exists", True, """
        ###########
        S.k.L.k...#
        #...#######
        #...L.....X
        ###########"""),
    ("both keys locked behind doors", False, """
        ###########
        S...L.k...#
        #...#######
        #...L.k...X
        ###########"""),
    ("two keys for one locked door", False, """
        #########
        S.k.L.k.X
        #...#...#
        #########"""),

    ("tiny sealed pocket with nothing in it is allowed", True, """
        ##########
        S........#
        #........X
        ##########
        #.########
        ##########"""),
    ("enemy in a sealed pocket", False, """
        ##########
        S........#
        #........X
        ##########
        #e########
        ##########"""),
    ("sealed hallway with a trap", False, """
        ##########
        S........#
        #........X
        ##########
        #...^....#
        ##########"""),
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