import wfc_generator
import ga_generator
import measure
import csv
import hashlib
import time
from pathlib import Path
import matplotlib
# save figures 
matplotlib.use("Agg")                  
import matplotlib.pyplot as plt
import numpy as np

# EXPERIMENT SETTINGS (frozen after the pilot)
# runs per generator, per seed
N_MAPS = 20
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

# collects n_maps valid maps , logging every failure
def run_generator(name, genrate_fn, n_maps, seed):
    """Returns (rows, grids): one row per run, and the valid maps in order."""
    # own generator per (generator, seed)
    rng = np.random.default_rng(seed)
    rows, grids = [], []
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
        if (run + 1) % 50 == 0 or run + 1 == n_maps:
            print(f"  {name} seed {seed}: {run + 1}/{n_maps} runs, "
                  f"{len(grids)} valid, {time.perf_counter() - t_start:.0f} s")
    return rows, grids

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

# computes coverage, eveness, e-distance and correlation for each seed
def analyse(retults):
    summary = []
    for seed in SEEDS + ["pooled"]:
        s = None if seed == "pooled" else seed
        pts = {name: _points(retults, name, s) for name in GENERATORS}
        hists = {name: measure.histogram(p) for name, p in pts.items()}
        feasible = measure.feasible_bins(hists["WFC"], hists["GA"])
        if all(pts.values()):
            e_dist, e_p = measure.e_distance_test(pts["WFC"], pts["GA"])
        else:
            e_dist, e_p = float("nan"), float("nan")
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
                "spearman_rho": round(rho, 4), "spearman_p": round(rho_p, 4),
            })
    return summary

# draws the two expressive range plots side by side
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

#loops over seeds abd both generators, then analyses and saves everything 
def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"{N_MAPS} runs per generator per seed, budget {BUDGET}, seeds {SEEDS}")
    all_rows = []
    for seed in SEEDS:
        for name, fn in GENERATORS.items():
            rows, grids = run_generator(name, fn, N_MAPS, seed)
            all_rows += rows
            np.savez_compressed(RESULTS / f"grids_{name}_seed{seed}.npz",
                                grids=np.array(grids, dtype=np.uint8))
        # saved after every seed
        save_results(all_rows, RESULTS / "maps.csv")

    summary = analyse(all_rows)
    save_results(summary, RESULTS / "summary.csv")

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
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()

