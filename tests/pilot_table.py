r"""Read the WFC and GA baseline/pilot outputs in results\ and make one table
row per run.

Run from the project folder:
    python tests\pilot_table.py

Prints the table and saves results\pilot_table.csv, .tex and .png.
WFC settings are described by the weights that differ from the initial
placeholder weights below; GA settings by its parameters. Both are read
from the files themselves.
"""
import ast
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"

# the placeholder weights the pilot started from (as printed in the Weights line)
INITIAL = {"#": 6.0, ".": 10.0, "-": 0.3, "|": 0.3, "e": 0.3, "^": 0.2, "k": 0.1, "L": 0.05}
NAMES = {"#": "wall", ".": "floor", "-": "door", "|": "door", "e": "enemy",
         "^": "trap", "k": "key", "L": "locked"}


def read_text(path):
    """Handles UTF-8 (with or without BOM) and PowerShell's UTF-16 output."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig", errors="replace")


def number(pattern, text):
    m = re.search(pattern, text, re.MULTILINE)
    return int(m.group(1)) if m else None


def label(weights):
    """e.g. "Wall 2, key 0.02, locked 0.01"; doors counted once."""
    parts, seen = [], set()
    for char, initial in INITIAL.items():
        value = weights.get(char)
        name = NAMES[char]
        if value is None or value == initial or name in seen:
            continue
        seen.add(name)
        parts.append(f"{name} {value:g}")
    if "wall" not in seen:
        parts.insert(0, f"wall {weights.get('#', INITIAL['#']):g}")
    text = ", ".join(parts)
    return text[0].upper() + text[1:]


def parse(path):
    text = read_text(path)
    if "Max locked doors" not in text:
        return None                     # old colour-key version, or not a baseline file
    row = {"file": path.name, "modified": path.stat().st_mtime}

    if "Population:" in text:           # GA baseline
        params = {k.lower(): v for k, v in
                  re.findall(r"(Population|Crossover|Mutation|Tournament):\s*([\d.]+)", text)}
        row.update({
            "generator": "GA",
            "setting": (f"Population {params.get('population')}, crossover {params.get('crossover')}, "
                        f"mutation {params.get('mutation')}, tournament {params.get('tournament')}"),
            "runs": number(r"Maps:\s*(\d+)", text),
            "valid": number(r"^Valid maps:\s+(\d+)", text),
            # every map the GA returns is valid; its failed candidates are not logged by type
            "reachability": "-", "count": "-",
            "before_evolution": number(r"^Valid before any evolution:\s+(\d+)", text),
        })
        return row

    m = re.search(r"^Weights:\s*(\{.*\})", text, re.MULTILINE)
    if not m:
        return None
    row.update({
        "generator": "WFC",
        "setting": label(ast.literal_eval(m.group(1))),
        "runs": number(r"Attempts:\s*(\d+)", text),
        "valid": number(r"^Valid maps:\s+(\d+)", text),
        "reachability": number(r"^\s+reachability\s+(\d+)", text),
        "count": number(r"^\s+count\s+(\d+)", text),
        "before_evolution": "-",
    })
    return row


def save_png(headers, table, path):
    """The table as an image, using matplotlib's table (no extra package needed)."""
    fig_h = 0.45 * (len(table) + 1) + 0.3
    fig, ax = plt.subplots(figsize=(13, fig_h))
    ax.axis("off")
    t = ax.table(cellText=[[str(x) for x in row] for row in table], colLabels=headers,
                 loc="center", cellLoc="center", colLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.auto_set_column_width(range(len(headers)))
    t.scale(1, 1.4)
    for (r, c), cell in t.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e6e6e6")
        if c == 1 and r > 0:
            cell.set_text_props(ha="left")
            cell.PAD = 0.02
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    rows = [r for p in sorted(RESULTS.glob("*.txt")) if (r := parse(p))]
    rows.sort(key=lambda r: (r["generator"] != "WFC", r["modified"]))   # WFC first, in run order
    if not rows:
        print(f"No baseline result files found in {RESULTS}")
        return

    headers = ["Generator", "Setting", "Maps / attempts", "Valid", "Reachability failures",
               "Key/door count failures", "Valid before evolution", "File"]
    table = [[r["generator"], r["setting"], r["runs"], r["valid"], r["reachability"],
              r["count"], r["before_evolution"], r["file"]] for r in rows]

    widths = [max(len(str(x)) for x in col) for col in zip(headers, *table)]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    for row in table:
        print("  ".join(str(x).ljust(w) for x, w in zip(row, widths)))

    with open(RESULTS / "pilot_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(table)

    tex = ["\\begin{tabular}{llrrrrr}", "\\hline",
           "Generator & Setting & Runs & Valid & Reachability & Key/door count & Before evolution \\\\",
           "\\hline"]
    tex += [" & ".join(str(x) for x in row[:-1]) + " \\\\" for row in table]   # no file column
    tex += ["\\hline", "\\end{tabular}"]
    (RESULTS / "pilot_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    save_png(headers[:-1], [row[:-1] for row in table], RESULTS / "pilot_table.png")
    print(f"\nSaved pilot_table.csv, pilot_table.tex and pilot_table.png in {RESULTS}")


if __name__ == "__main__":
    main()