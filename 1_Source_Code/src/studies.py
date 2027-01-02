"""Chunk-size and weak-scaling studies. Each setting is repeated and the median is used.

Every run uses a temporary folder, so results/ and the main scaling study are not changed.
"""
import argparse
import csv
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from analyze import COLORS, MARKERS, plt, read_csv
from benchmark import STRATEGIES, find_mpiexec

SRC = Path(__file__).resolve().parent
FIELDS = ["run", "strategy", "chunk", "p", "width", "height", "max_iter",
          "total", "scatter", "gather", "imbalance"]

FULL = {
    "width": 1200, "max_iter": 500, "repeats": 3,
    "chunk_height": 800, "chunk_p": 4, "chunks": [1, 2, 4, 8, 16, 32],
    "rows_per_process": 200, "weak_p": [1, 2, 4, 8],
}
# Small and at most 2 processes: only checks that the script works.
TINY = {
    "width": 90, "max_iter": 100, "repeats": 2,
    "chunk_height": 60, "chunk_p": 2, "chunks": [1, 4, 16],
    "rows_per_process": 30, "weak_p": [1, 2],
}


# ---------- Running ----------

def run_once(strategy, p, width, height, max_iter, chunk=None):
    """Run one renderer in a temporary folder. Return its timings and its image."""
    command = [find_mpiexec(), "-n", str(p), sys.executable,
               str(SRC / f"parallel_{strategy}.py"), "--width", str(width),
               "--height", str(height), "--max-iter", str(max_iter)]
    if chunk:
        command += ["--chunk", str(chunk)]

    with tempfile.TemporaryDirectory() as folder:
        done = subprocess.run(command, cwd=folder, capture_output=True, text=True)
        if done.returncode != 0:
            sys.exit(f"Command failed: {' '.join(command)}\n{done.stdout}\n{done.stderr}")
        results = Path(folder) / "results"
        timings = read_csv(results / "timings.csv")[0]
        image = np.load(results / f"{strategy}.npy")
    return timings, image


def run_study(settings, max_iter, repeats, path):
    """Run every (strategy, p, width, height, chunk) setting and save the raw timings.

    The settings are repeated in rounds, so that a slow moment on the laptop does not
    hit all repeats of one setting. Every second round runs in reverse order, so that a
    laptop that slowly gets faster or slower does not always favour the same settings.
    Images of the same size must always be identical.
    """
    rows = []
    images = {}
    for i in range(1, repeats + 1):
        print(f"Round {i}/{repeats}")
        order = settings if i % 2 == 1 else settings[::-1]
        for strategy, p, width, height, chunk in order:
            timings, image = run_once(strategy, p, width, height, max_iter, chunk)
            if not np.array_equal(image, images.setdefault((width, height), image)):
                sys.exit(f"FAIL: {strategy} at p={p}, chunk={chunk} gave a different image")
            rows.append({**{field: timings.get(field) for field in FIELDS},
                         "run": i, "chunk": chunk})
            label = f"chunk={chunk}" if chunk else f"height={height}"
            print(f"  {strategy} p={p} {label}: {float(timings['total']):.3f} s", flush=True)

    # Written only at the end, so an interrupted study does not damage older data.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path.as_posix()}")


def run_chunk_study(config, path):
    """Same image and process count, different chunk sizes."""
    settings = [("dynamic", config["chunk_p"], config["width"], config["chunk_height"], chunk)
                for chunk in config["chunks"]]
    run_study(settings, config["max_iter"], config["repeats"], path)


def run_weak_study(config, path):
    """The image height grows with p, so the pixels per process stay constant."""
    settings = [(strategy, p, config["width"], config["rows_per_process"] * p, None)
                for strategy in STRATEGIES for p in config["weak_p"]]
    run_study(settings, config["max_iter"], config["repeats"], path)


# ---------- Tables and charts ----------

def group_totals(rows, *keys):
    """Return {key: [total times]}, in the order of the file."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(float(row["total"]))
    return groups


def new_chart(x_values, xlabel, ylabel, title):
    """Create a chart in the same style as the other charts of the project."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.set_xscale("log", base=2)
    ax.set_xticks(x_values, [str(x) for x in x_values])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def save_chart(fig, ax, path):
    ax.set_ylim(bottom=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path.as_posix()}\n")


def report_chunk_study(csv_path, chart_path):
    rows = read_csv(csv_path)
    totals = {int(chunk): times for (chunk,), times in group_totals(rows, "chunk").items()}
    chunks = sorted(totals)
    medians = [median(totals[c]) for c in chunks]

    print("\n| Chunk | T_p median (s) | Fastest (s) | Slowest (s) | Imbalance |")
    print("|---|---|---|---|---|")
    for chunk, t in zip(chunks, medians):
        imbalance = median(float(r["imbalance"]) for r in rows if int(r["chunk"]) == chunk)
        print(f"| {chunk} | {t:.3f} | {min(totals[chunk]):.3f} | {max(totals[chunk]):.3f} "
              f"| {imbalance:.2f} |")

    fig, ax = new_chart(chunks, "Chunk size (rows per task)", "Time T_p (s)",
                        f"Dynamic: time vs chunk size (p = {rows[0]['p']})")
    # The bars show the fastest and slowest run, so noise can be compared with the effect.
    spread = [[t - min(totals[c]) for c, t in zip(chunks, medians)],
              [max(totals[c]) - t for c, t in zip(chunks, medians)]]
    ax.errorbar(chunks, medians, yerr=spread, color=COLORS["dynamic"],
                marker=MARKERS["dynamic"], markersize=8, linewidth=2, capsize=4,
                label="median (bars: fastest to slowest run)")
    for chunk, t in zip(chunks, medians):
        ax.annotate(f"{t:.2f}", (chunk, min(totals[chunk])), xytext=(0, -10),
                    textcoords="offset points", ha="center", va="top", fontsize=9)
    ax.legend(frameon=False, loc="lower right")
    save_chart(fig, ax, chart_path)


def report_weak_study(csv_path, chart_path):
    totals = {(strategy, int(p)): times for (strategy, p), times
              in group_totals(read_csv(csv_path), "strategy", "p").items()}
    counts = sorted({p for _, p in totals})
    fig, ax = new_chart(counts, "Processes (p)", "Weak efficiency T_1 / T_p",
                        "Weak scaling: constant pixels per process")

    ax.plot(counts, [1] * len(counts), "--", color="#8a8984", linewidth=1.5, label="ideal")
    # In dynamic, rank 0 does not render, so p-1 workers do the work of p processes.
    limit = [(p - 1) / p if p > 1 else 1 for p in counts]
    ax.plot(counts, limit, ":", color="#8a8984", linewidth=2,
            label="dynamic limit (p-1)/p")

    print("\n| Strategy | p | T_p median (s) | Fastest (s) | Slowest (s) | Weak efficiency |")
    print("|---|---|---|---|---|---|")
    for strategy in STRATEGIES:
        t1 = median(totals[(strategy, 1)])
        efficiency = []
        for p in counts:
            times = totals[(strategy, p)]
            efficiency.append(t1 / median(times))
            print(f"| {strategy} | {p} | {median(times):.3f} | {min(times):.3f} "
                  f"| {max(times):.3f} | {efficiency[-1]:.2f} |")
        ax.plot(counts, efficiency, color=COLORS[strategy], marker=MARKERS[strategy],
                markersize=8, linewidth=2, label=strategy)
    print("Dynamic: rank 0 only hands out rows, so each worker renders p/(p-1) times the\n"
          "pixels of a static or cyclic rank. Its efficiency is limited to about (p-1)/p.")

    if max(counts) > 4:
        ax.axvline(4, color="#c3c2b7", linewidth=1, zorder=0)
        ax.annotate("4 physical cores", xy=(4, 0.02), xycoords=("data", "axes fraction"),
                    xytext=(5, 0), textcoords="offset points", fontsize=9)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    save_chart(fig, ax, chart_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=["chunk", "weak", "both"], default="both")
    parser.add_argument("--plot-only", action="store_true",
                        help="redraw the charts from the CSV files without running anything")
    parser.add_argument("--tiny", action="store_true",
                        help="quick test of this script, saved in results/studies_tiny")
    args = parser.parse_args()

    config = TINY if args.tiny else FULL
    base = Path("results/studies_tiny") if args.tiny else Path("docs")
    data, charts = base / "data", base / "charts"

    if args.study in ("chunk", "both"):
        if not args.plot_only:
            run_chunk_study(config, data / "chunk_study.csv")
        report_chunk_study(data / "chunk_study.csv", charts / "chunk_size.png")
    if args.study in ("weak", "both"):
        if not args.plot_only:
            run_weak_study(config, data / "weak_scaling.csv")
        report_weak_study(data / "weak_scaling.csv", charts / "weak_scaling.png")


if __name__ == "__main__":
    main()
