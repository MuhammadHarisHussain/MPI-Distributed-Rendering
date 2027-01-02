"""Scalability analysis: T_p, speedup, efficiency, Karp-Flatt metric and charts."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("docs/data")
CHARTS = Path("docs/charts")
STRATEGIES = ["static", "cyclic", "dynamic"]
COLORS = {"static": "#2a78d6", "cyclic": "#1baf7a", "dynamic": "#eda100"}
MARKERS = {"static": "o", "cyclic": "s", "dynamic": "^"}


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compute_metrics():
    serial = median(float(r["total"]) for r in read_csv(DATA / "serial_timings.csv"))

    runs = defaultdict(list)
    for r in read_csv(DATA / "timings.csv"):
        runs[(r["strategy"], int(r["p"]))].append(r)

    results = []
    for strategy in STRATEGIES:
        for p in sorted(p for s, p in runs if s == strategy):
            group = runs[(strategy, p)]
            t = median(float(r["total"]) for r in group)
            speedup = serial / t
            karp_flatt = (1 / speedup - 1 / p) / (1 - 1 / p) if p > 1 else None
            results.append({
                "strategy": strategy,
                "p": p,
                "T_p": t,
                "speedup": speedup,
                "efficiency": speedup / p,
                "karp_flatt": karp_flatt,
                "scatter": median(float(r["scatter"]) for r in group),
                "gather": median(float(r["gather"]) for r in group),
                "imbalance": median(float(r["imbalance"]) for r in group),
            })
    return serial, results


def write_table(serial, results):
    lines = [
        f"Serial baseline T_s (median of 3 runs): {serial:.3f} s",
        "",
        "| Strategy | p | T_p (s) | Speedup S | Efficiency E | Karp-Flatt e "
        "| Scatter (s) | Gather (s) | Imbalance |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        e = "-" if r["karp_flatt"] is None else f"{r['karp_flatt']:.3f}"
        lines.append(
            f"| {r['strategy']} | {r['p']} | {r['T_p']:.3f} | {r['speedup']:.2f} "
            f"| {r['efficiency']:.2f} | {e} | {r['scatter']:.4f} | {r['gather']:.4f} "
            f"| {r['imbalance']:.2f} |"
        )
    text = "\n".join(lines) + "\n"
    Path("docs/results.md").write_text(text, encoding="utf-8")
    print(text)


def plot(results, key, ylabel, title, filename, ideal):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    counts = sorted({r["p"] for r in results})

    ax.plot(counts, [ideal(p) for p in counts], "--", color="#8a8984",
            linewidth=1.5, label="ideal (4 cores)")
    for strategy in STRATEGIES:
        rows = [r for r in results if r["strategy"] == strategy]
        ax.plot([r["p"] for r in rows], [r[key] for r in rows], color=COLORS[strategy],
                marker=MARKERS[strategy], markersize=8, linewidth=2, label=strategy)

    ax.axvline(4, color="#c3c2b7", linewidth=1, zorder=0)
    ax.annotate("4 physical cores", xy=(4, 0.97), xycoords=("data", "axes fraction"),
                xytext=(5, 0), textcoords="offset points", va="top", fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(counts, [str(p) for p in counts])
    ax.set_xlabel("Processes (p)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(CHARTS / filename, dpi=200)
    plt.close(fig)


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    serial, results = compute_metrics()
    write_table(serial, results)
    # Ideal is limited by the 4 physical cores of the test laptop.
    plot(results, "speedup", "Speedup S = T_s / T_p", "Speedup vs processes",
         "speedup.png", ideal=lambda p: min(p, 4))
    plot(results, "efficiency", "Efficiency E = S / p", "Efficiency vs processes",
         "efficiency.png", ideal=lambda p: min(1, 4 / p))
    print("Saved docs/results.md, docs/charts/speedup.png and docs/charts/efficiency.png")


if __name__ == "__main__":
    main()