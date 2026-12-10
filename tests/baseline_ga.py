"""Baseline run of the GA as it is: make N_MAPS maps and describe them.

Run from the project folder, saving the output as evidence:
    python tests\baseline_ga.py | Out-File -Encoding utf8 results\baseline_ga.txt
"""
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from render import save_map_png
import tileset as T
import ga_generator as G
from measure import map_metrics

SEED = 1
N_MAPS = 100
BUDGET = 5000           # fitness evaluations allowed per map
N_EXAMPLES = 2          # maps to print at the end

rng = np.random.default_rng(SEED)
rows = []               # metrics of each valid map
failed = 0              # runs where the budget ran out
gen0 = 0                # valid before any evolution (found in the first population)
generations = []
attempts = []
examples = []
t0 = time.perf_counter()

for _ in range(N_MAPS):
    result = G.gen_valid_map(rng, BUDGET)
    attempts.append(result["attempts"])
    if result["grid"] is None:
        failed += 1
        continue
    generations.append(result["generations"])
    if result["generations"] == 0:
        gen0 += 1
    rows.append(map_metrics(result["grid"]))
    if len(examples) < N_EXAMPLES:
        examples.append(result["grid"])

seconds = time.perf_counter() - t0
rooms = Counter(r["rooms"] for r in rows)
obstacles = [r["obstacles"] for r in rows]

print("=== Settings ===")
print(f"Grid size: {T.GRID_SIZE}   Seed: {SEED}   Maps: {N_MAPS}   Budget: {BUDGET}")
print(f"Max locked doors: {T.MAX_LOCKED_DOORS}")
print(f"Population: {G.POP_SIZE}   Crossover: {G.CX_PROB}   Mutation: {G.MUT_PROB}"
      f"   Tournament: {G.TOURNAMENT_SIZE}")
print(f"Initial rooms: {G.INITIAL_ROOMS}   Room side: {G.ROOM_SIDE}"
      f"   Initial objects: {G.INITIAL_OBJECTS}   Initial locks: {G.INITIAL_LOCKS}")
print(f"Time: {seconds:.1f} s ({seconds / N_MAPS * 1000:.0f} ms per map)")

print("\n=== Results ===")
print(f"Valid maps:                       {len(rows)}")
print(f"Budget ran out (no valid map):    {failed}")
print(f"Valid before any evolution:       {gen0}")
print(f"Generations (valid maps):         mean {np.mean(generations):.2f}, max {max(generations)}")
print(f"Evaluations per map:              mean {np.mean(attempts):.1f}, max {max(attempts)}")

print("\nRooms:")
print(f"  1-room maps:                    {rooms[1]}")
print(f"  Maps with 4 or more rooms:      {sum(n for k, n in rooms.items() if k >= 4)}")
print(f"  Range:                          {min(rooms)}-{max(rooms)}")
print("  Maps per room count:")
for k in sorted(rooms):
    print(f"    {k:3d} rooms: {rooms[k]}")

print("\nObstacles:")
print(f"  Maps with at least 1 locked door: {sum(1 for r in rows if r['locked_doors'] > 0)}")
print(f"  Obstacles per map:              mean {np.mean(obstacles):.2f},"
      f" range {min(obstacles)}-{max(obstacles)}")
print(f"  Total enemies {sum(r['enemies'] for r in rows)},"
      f" traps {sum(r['traps'] for r in rows)},"
      f" locked doors {sum(r['locked_doors'] for r in rows)}")

for i, grid in enumerate(examples, 1):
    print(f"\n=== Example map {i} ===")
    T.print_map(grid)
    save_map_png(grid, f"results/ga_example_{i}.png")