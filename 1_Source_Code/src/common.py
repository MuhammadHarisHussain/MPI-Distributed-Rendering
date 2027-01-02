"""Code shared by the three parallel renderers: arguments, output and timing log."""
import argparse
import csv
from pathlib import Path

import numpy as np

from mandelbrot import VIEWS
from serial import save_image


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--view", choices=VIEWS, default="full", help="region to render")
    return parser


def report(name, image, args, size, compute_times, scatter, gather, total):
    """Save the image, print the timings and append one line to results/timings.csv."""
    out = Path("results")
    out.mkdir(exist_ok=True)
    np.save(out / f"{name}.npy", image)
    save_image(image, args.max_iter, out / f"{name}.png")

    mean = sum(compute_times) / len(compute_times)
    imbalance = max(compute_times) / mean - 1

    print(f"{name}, p={size}")
    for i, t in enumerate(compute_times):
        print(f"  worker {i}: compute {t:.3f} s")
    print(f"  scatter: {scatter:.6f} s")
    print(f"  gather:  {gather:.6f} s")
    print(f"  total:   {total:.3f} s")
    print(f"  load imbalance: {imbalance:.2f}")

    log = out / "timings.csv"
    is_new = not log.exists()
    with log.open("a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["strategy", "p", "width", "height", "max_iter",
                             "total", "max_compute", "scatter", "gather", "imbalance"])
        writer.writerow([name, size, args.width, args.height, args.max_iter,
                         f"{total:.6f}", f"{max(compute_times):.6f}",
                         f"{scatter:.6f}", f"{gather:.6f}", f"{imbalance:.4f}"])