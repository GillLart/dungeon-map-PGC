r"""Main experiment: both generators make N_MAPS maps per seed, then analysis.

Run from the project folder:
    python src\run_experiment.py

Writes to results\experiment\:
    maps.csv          one row per run (valid or not), with failures by type
    summary.csv       coverage, evenness, e-distance, H1 tests, correlation per seed and pooled
    saturation.csv    coverage and evenness after the first n maps
    wfc_rejected.csv  rooms and obstacles of every rejected finished WFC map
    h2.csv            H2 test per seed and pooled
    grids_<gen>_seed<s>.npz   every valid map, to render or check later
    era_seed<s>.png, era_pooled.png, saturation_seed<s>.png,
    h2_failure_rate.png, examples_WFC.png, examples_GA.png
    """
import csv
import hashlib
import time
from pathlib import Path

import matplotlib
# save figures without opening windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import random

from render import map_image
from validity import find_violations

import wfc_generator
import ga_generator
import measure

# EXPERIMENT SETTINGS (frozen after the pilot)
# example maps drawn per generator: this many valid and this many rejected
N_EXAMPLES = 4
# runs per generator, per seed
N_MAPS = 30
# candidates each generator may check per map (same for both);
# 500 = 10 GA generations of 50, so the GA can actually evolve
BUDGET = 500
# seed 1 was used in the pilot
SEEDS = [2, 3, 4]
SATURATION_STEPS = (50, 100, 150, 200, 250, 500, 750, 1000, 2000, 5000, 10000)

# kinds of validity violation, as reported by validity.find_violations
FAILURE_KINDS = ("adjacency", "count", "placement", "reachability")

RESULTS = Path(__file__).resolve().parent.parent / "results" / "experiment"
GENERATORS = {"WFC": wfc_generator.gen_valid_map, "GA": ga_generator.gen_valid_map}


# makes n_maps runs, each allowed BUDGET candidates; a run that uses up its
# budget without a valid map is logged as a failure, not retried
def run_generator(name, genrate_fn, n_maps, seed):
    """Returns (rows, grids, rejected): one row per run, the valid maps in
    order, and the (rooms, obstacles) of every rejected finished WFC map."""
    # own generator per (generator, seed)
    rng = np.random.default_rng(seed)
    rows, grids, rejected = [], [], []
    t_start = time.perf_counter()
    for run in range(n_maps):
        t0 = time.perf_counter()
        result = genrate_fn(rng, BUDGET)
        grid = result["grid"]
        row = {"seed": seed, "generator": name, "run": run,
               "valid": grid is not None,
               "attempts": result["attempts"],
               "seconds": round(time.perf_counter() - t0, 4),
               # WFC only (the GA's decoder always produces a map)
               "contradictions": result.get("contradictions", 0),
               "failed_checks": result["failed_checks"],
               # GA only
               "generations": result.get("generations", "")}
        # rejected candidates in this run that broke each kind of rule
        # (a candidate can break several kinds, so these can add up to more than failed_checks)
        for kind in FAILURE_KINDS:
            row[f"fail_{kind}"] = result["failure_kinds"].get(kind, 0)
        if grid is not None:
            grid = np.asarray(grid, dtype=np.uint8)
            row.update(measure.map_metrics(grid))
            row["map_hash"] = hashlib.sha1(grid.tobytes()).hexdigest()[:16]
            grids.append(grid)
        rows.append(row)
        # WFC only: rejected finished maps, for the H2 test
        for rooms, obstacles in result.get("rejected", []):
            rejected.append({"seed": seed, "run": run, "rooms": rooms, "obstacles": obstacles})
        if (run + 1) % 50 == 0 or run + 1 == n_maps:
            print(f"  {name} seed {seed}: {run + 1}/{n_maps} runs, "
                  f"{len(grids)} valid, {time.perf_counter() - t_start:.0f} s")
    return rows, grids, rejected


# saves rows (list of dicts) to a csv file
def save_results(rows, path):
    fields = []
    # keep column order, include every key
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _points(rows, name, seed=None):
    """(rooms, obstacles) of the valid maps, in the order they were made."""
    return [(r["rooms"], r["obstacles"]) for r in rows
            if r["generator"] == name and r["valid"]
            and (seed is None or r["seed"] == seed)]


# computes coverage, evenness, e-distance and correlation for each seed, and pooled
def analyse(retults):
    summary = []
    for seed in SEEDS + ["pooled"]:
        s = None if seed == "pooled" else seed
        pts = {name: _points(retults, name, s) for name in GENERATORS}
        hists = {name: measure.histogram(p) for name, p in pts.items()}
        feasible = measure.feasible_bins(hists["WFC"], hists["GA"])
        if all(pts.values()):
            e_dist, e_p = measure.e_distance_test(pts["WFC"], pts["GA"])
            h1 = measure.diversity_permutation_test(pts["WFC"], pts["GA"])
        else:
            e_dist, e_p = float("nan"), float("nan")
            h1 = dict.fromkeys(("coverage_diff", "coverage_p", "evenness_diff", "evenness_p"),
                               float("nan"))
        for name in GENERATORS:
            runs = [r for r in retults if r["generator"] == name
                    and (s is None or r["seed"] == s)]
            valid = [r for r in runs if r["valid"]]
            rho, rho_p = (measure.axis_correlation(pts[name]) if len(pts[name]) > 2
                          else (float("nan"), float("nan")))
            summary.append({
                "seed": seed, "generator": name,
                "runs": len(runs), "valid_maps": len(valid),
                "budget_failures": len(runs) - len(valid),
                "distinct_maps": len({r["map_hash"] for r in valid}),
                "mean_attempts": round(float(np.mean([r["attempts"] for r in runs])), 2),
                # GA only: maps found in the random starting population, i.e. with no evolution
                "found_without_evolution": (sum(1 for r in valid if r["attempts"] <= ga_generator.POP_SIZE)
                                            if name == "GA" else ""),
                "total_candidates": sum(r["attempts"] for r in runs),
                "contradictions": sum(r["contradictions"] for r in runs),
                "failed_checks": sum(r["failed_checks"] for r in runs),
                **{f"fail_{k}": sum(r[f"fail_{k}"] for r in runs) for k in FAILURE_KINDS},
                "mean_seconds": round(float(np.mean([r["seconds"] for r in runs])), 4),
                "feasible_bins": len(feasible),
                "occupied_bins": len(hists[name]),
                "coverage": round(measure.coverage(hists[name], feasible), 4),
                "evenness": round(measure.evenness(hists[name], feasible), 4),
                "e_distance": round(e_dist, 4), "e_distance_p": round(e_p, 4),
                # H1: GA minus WFC, one-sided permutation p-values
                "h1_coverage_diff": round(h1["coverage_diff"], 4), "h1_coverage_p": round(h1["coverage_p"], 4),
                "h1_evenness_diff": round(h1["evenness_diff"], 4), "h1_evenness_p": round(h1["evenness_p"], 4),
                "spearman_rho": round(rho, 4), "spearman_p": round(rho_p, 4),
                                # contents of the valid maps
                "maps_with_locked_door": sum(1 for r in valid if r["locked_doors"] > 0),
                "mean_locked_doors": round(float(np.mean([r["locked_doors"] for r in valid])), 2) if valid else float("nan"),
                "mean_enemies": round(float(np.mean([r["enemies"] for r in valid])), 2) if valid else float("nan"),
                "mean_traps": round(float(np.mean([r["traps"] for r in valid])), 2) if valid else float("nan"),
            })
    return summary


# draws the two expressive range plots side by side, on the same axes and colour scale
def plot_histograms(points_wfc, points_ga, path, title=""):
    hists = {"WFC": measure.histogram(points_wfc), "GA": measure.histogram(points_ga)}
    bins = set(hists["WFC"]) | set(hists["GA"])
    if not bins:
        return
    max_r = max(b[0] for b in bins)
    max_o = max(b[1] for b in bins)
    vmax = max(max(h.values()) for h in hists.values() if h)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (name, hist) in zip(axes, hists.items()):
        img = np.zeros((max_o + 1, max_r + 1))
        for (r, o), count in hist.items():
            img[o, r] = count
        # empty bins left blank
        img[img == 0] = np.nan
        im = ax.imshow(img, origin="lower", aspect="auto", cmap="viridis",
                       vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(f"{name} ({sum(hist.values())} maps)")
        ax.set_xticks(range(max_r + 1),
                      [str(r * measure.ROOM_BIN_WIDTH) for r in range(max_r + 1)])
        ax.set_xlabel("Room count")
        step = max(1, (max_o + 1) // 10)
        ax.set_yticks(range(0, max_o + 1, step),
                      [str(o * measure.OBSTACLE_BIN_WIDTH) for o in range(0, max_o + 1, step)])
    axes[0].set_ylabel(f"Obstacle count (bins of {measure.OBSTACLE_BIN_WIDTH})")
    fig.colorbar(im, ax=axes, label="Maps in bin")
    if title:
        fig.suptitle(title)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# coverage and evenness against number of maps, one line per generator
def plot_saturation(rows, path, title=""):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, value in zip(axes, ("coverage", "evenness")):
        for name in GENERATORS:
            pts = [(r["n"], r[value]) for r in rows if r["generator"] == name]
            if pts:
                ax.plot(*zip(*pts), marker="o", label=name)
        ax.set_xlabel("Number of valid maps")
        ax.set_ylabel(value.capitalize())
        ax.set_ylim(0, 1)
    if axes[0].lines:
        axes[0].legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)



# H2: do WFC's rejected maps have more rooms / obstacles than its valid ones?
def analyse_h2(rows, rejected):
    out, rates = [], {}
    for seed in SEEDS + ["pooled"]:
        s = None if seed == "pooled" else seed
        valid = _points(rows, "WFC", s)
        rej = [(r["rooms"], r["obstacles"]) for r in rejected if s is None or r["seed"] == s]
        res = measure.failure_trend_test(valid, rej)
        rates[seed] = res.pop("failure_rate_by_obstacles")
        out.append({"seed": seed, "valid_maps": len(valid), "rejected_maps": len(rej),
                    **{k: round(v, 4) for k, v in res.items()}})
    return out, rates


# WFC failure rate per obstacle bin (pooled), with the number of maps in each bin
def plot_failure_rate(rate, path):
    if not rate:
        return
    bins = sorted(rate)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(bins, [rate[b][0] for b in bins], width=measure.OBSTACLE_BIN_WIDTH * 0.85,
           align="edge", color="#4c72b0")
    for b in bins:
        ax.text(b + measure.OBSTACLE_BIN_WIDTH * 0.42, rate[b][0] + 0.02, str(rate[b][1]),
                ha="center", fontsize=7)
    ax.set_xlabel("Obstacle count")
    ax.set_ylabel("Share of finished WFC maps rejected")
    ax.set_ylim(0, 1.1)
    ax.set_title("WFC failure rate by obstacle count (numbers: maps in bin)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# rejected candidates for the example figure, made with their own seed
def collect_rejected(name, n, seed):
    """The first n candidates that fail validity.py, as (grid, violation kinds).
    WFC: finished attempts that fail the checks (contradictions give no map).
    GA: random genomes, i.e. the candidates the GA starts each run from."""
    rng = np.random.default_rng(seed)
    random.seed(seed)
    rejected = []
    while len(rejected) < n:
        if name == "WFC":
            grid = wfc_generator.wfc_attempt(rng)
            if grid is None:
                continue
        else:
            grid = ga_generator.decode(ga_generator.toolbox.individual())
        kinds = sorted({kind for kind, _ in find_violations(grid)})
        if kinds:
            rejected.append((np.asarray(grid), kinds))
    return rejected


# one png per generator: top row valid maps, bottom row rejected candidates
def plot_examples(name, valid_grids, rejected, path):
    n = max(len(valid_grids), len(rejected))
    if n == 0:
        return
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 7.2), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, grid in zip(axes[0], valid_grids):
        m = measure.map_metrics(grid)
        ax.imshow(map_image(grid))
        ax.set_title(f"Valid: {m['rooms']} rooms, {m['obstacles']} obstacles", fontsize=9)
    for ax, (grid, kinds) in zip(axes[1], rejected):
        ax.imshow(map_image(grid))
        ax.set_title("Rejected: " + ", ".join(kinds), fontsize=9)
    fig.suptitle(f"{name}: first {len(valid_grids)} valid maps (top) "
                 f"and first {len(rejected)} rejected candidates (bottom)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

# loops over seeds and both generators, then analyses and saves everything
def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"{N_MAPS} runs per generator per seed, budget {BUDGET}, seeds {SEEDS}")
    all_rows, all_rejected = [], []
    for seed in SEEDS:
        for name, fn in GENERATORS.items():
            rows, grids, rejected = run_generator(name, fn, N_MAPS, seed)
            all_rows += rows
            all_rejected += rejected
            # example figure from the first seed only
            if seed == SEEDS[0]:
                plot_examples(name, grids[:N_EXAMPLES],
                              collect_rejected(name, N_EXAMPLES, seed),
                              RESULTS / f"examples_{name}.png")
            np.savez_compressed(RESULTS / f"grids_{name}_seed{seed}.npz",
                                grids=np.array(grids, dtype=np.uint8))
        # saved after every seed
        save_results(all_rows, RESULTS / "maps.csv")
        save_results(all_rejected, RESULTS / "wfc_rejected.csv")

    summary = analyse(all_rows)
    save_results(summary, RESULTS / "summary.csv")
    h2, rates = analyse_h2(all_rows, all_rejected)
    save_results(h2, RESULTS / "h2.csv")
    plot_failure_rate(rates["pooled"], RESULTS / "h2_failure_rate.png")

    saturation_rows = []
    for seed in SEEDS:
        wfc_pts, ga_pts = _points(all_rows, "WFC", seed), _points(all_rows, "GA", seed)
        steps = [n for n in SATURATION_STEPS if n <= max(len(wfc_pts), len(ga_pts))]
        rows = measure.saturation(wfc_pts, ga_pts, steps)
        for r in rows:
            r["seed"] = seed
        saturation_rows += rows
        plot_saturation(rows, RESULTS / f"saturation_seed{seed}.png", f"Seed {seed}")
        plot_histograms(wfc_pts, ga_pts, RESULTS / f"era_seed{seed}.png", f"Seed {seed}")
    save_results(saturation_rows, RESULTS / "saturation.csv")
    plot_histograms(_points(all_rows, "WFC"), _points(all_rows, "GA"),
                    RESULTS / "era_pooled.png", "All seeds")

    print("\nseed    gen  valid distinct coverage evenness  e-dist (p)")
    for r in summary:
        print(f"{str(r['seed']):7s} {r['generator']:4s} {r['valid_maps']:5d} {r['distinct_maps']:8d}"
              f" {r['coverage']:8.3f} {r['evenness']:8.3f}  {r['e_distance']:.3f} ({r['e_distance_p']:.3f})")
    print("\nH1 (GA - WFC, one-sided permutation test)")
    for r in summary:
        if r["generator"] == "GA":
            print(f"{str(r['seed']):7s} coverage {r['h1_coverage_diff']:+.3f} (p={r['h1_coverage_p']:.3f})"
                  f"  evenness {r['h1_evenness_diff']:+.3f} (p={r['h1_evenness_p']:.3f})")
     
    print("\nGA maps found in the starting population (no evolution)")
    for r in summary:
        if r["generator"] == "GA":
            print(f"{str(r['seed']):7s} GA maps found without evolution: "
                  f"{r['found_without_evolution']}/{r['valid_maps']}")
                        
    print("\nH2 (one-sided permutation test on means)")
    for r in h2:
        print(f"{str(r['seed']):7s} {r['rejected_maps']} rejected, {r['valid_maps']} valid;"
              f" rooms p={r.get('rooms_p', float('nan')):.4f},"
              f" obstacles p={r.get('obstacles_p', float('nan')):.4f}")
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()