"""Serial baseline: renders the whole image on one process."""
import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from mandelbrot import VIEWS, render_row
from palette import colorize


def save_image(data, max_iter, path):
    """Save iteration counts as a colour PNG (points inside the set are black)."""
    Image.fromarray(colorize(data, max_iter)).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--view", choices=VIEWS, default="full", help="region to render")
    args = parser.parse_args()

    start = time.perf_counter()
    data = np.array(
        [render_row(y, args.width, args.height, args.max_iter, args.view)
         for y in range(args.height)]
    )
    elapsed = time.perf_counter() - start

    out = Path("results")
    out.mkdir(exist_ok=True)
    np.save(out / "serial.npy", data)
    save_image(data, args.max_iter, out / "serial.png")

    print(f"Serial render {args.width}x{args.height}, max_iter={args.max_iter}, "
          f"view={args.view}: {elapsed:.3f} s")


if __name__ == "__main__":
    main()