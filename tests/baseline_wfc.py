"""Baseline run of WFC as it is: record every attempt, not just the first valid map.

Run from the project folder, saving the output as evidence:
    python tests\baseline_wfc.py > results\baseline_wfc.txt
"""
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import tileset as T
import wfc_generator as W
from validity import find_violations

SEED = 1
N_ATTEMPTS = 100
N_EXAMPLES = 2          # finished maps to print at the end

def category(kind, description):
    """Group similar violations by replacing numbers with N
    (e.g. "3 keys for 2 locked doors" -> "N keys for N locked doors")."""
    text = re.sub(r"\(\d+,\d+\)", "(x,y)", description)
    text = re.sub(r"\d+", "N", text)
    return f"{kind}: {text}"


START_EXIT = {"count: N start tiles (need exactly N)", "count: N exit tiles (need exactly N)",
              "placement: start not on the outer wall", "placement: exit not on the outer wall",
              "placement: start in a corner", "placement: exit in a corner",
              "placement: start not between walls", "placement: exit not between walls",
              "placement: start and exit not on opposite sides"}

rng = np.random.default_rng(SEED)
contradictions = valid = only_start_exit = 0
maps_with = Counter()      # how many maps broke each rule (counted once per map)
kinds = Counter()          # how many maps had at least one violation of each kind
examples = []
t0 = time.perf_counter()

for _ in range(N_ATTEMPTS):
    grid = W.wfc_attempt(rng)
    if grid is None:
        contradictions += 1
        continue
    violations = find_violations(grid)
    if not violations:
        valid += 1
    cats = {category(k, d) for k, d in violations}
    maps_with.update(cats)
    kinds.update({k for k, _ in violations})
    if cats and cats <= START_EXIT:
        only_start_exit += 1
    if len(examples) < N_EXAMPLES:
        examples.append(grid)

seconds = time.perf_counter() - t0
finished = N_ATTEMPTS - contradictions

print("=== Settings ===")
print(f"Grid size: {T.GRID_SIZE}   Seed: {SEED}   Attempts: {N_ATTEMPTS}")
print(f"Max locked doors: {T.MAX_LOCKED_DOORS}")
print("Weights:", {T.TILE_CHARS[t]: w for t, w in T.WEIGHTS.items()})
print(f"Time: {seconds:.1f} s ({seconds / N_ATTEMPTS * 1000:.0f} ms per attempt)")

print("\n=== Results ===")
print(f"Contradictions:          {contradictions}")
print(f"Finished maps:           {finished}")
print(f"Valid maps:              {valid}")
print(f"Failed only start/exit:  {only_start_exit}")

print("\nMaps with each kind of violation:")
for kind in ("adjacency", "count", "placement", "reachability"):
    print(f"  {kind:13s} {kinds[kind]}")

print("\nMaps breaking each rule (out of finished maps):")
for cat, n in maps_with.most_common():
    print(f"  {n:4d}  {cat}")

for i, grid in enumerate(examples, 1):
    print(f"\n=== Example map {i} ===")
    T.print_map(grid)