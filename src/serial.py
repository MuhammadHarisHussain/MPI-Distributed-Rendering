"""Serial baseline: renders the whole image on one process."""
import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from mandelbrot import render_row


def save_image(data, max_iter, path):
    """Save iteration counts as a grayscale PNG (points inside the set are black)."""
    shade = (255 * np.sqrt(data / max_iter)).astype(np.uint8)
    shade[data == max_iter] = 0
    Image.fromarray(shade).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--max-iter", type=int, default=500)
    args = parser.parse_args()

    start = time.perf_counter()
    data = np.array(
        [render_row(y, args.width, args.height, args.max_iter) for y in range(args.height)]
    )
    elapsed = time.perf_counter() - start

    out = Path("results")
    out.mkdir(exist_ok=True)
    np.save(out / "serial.npy", data)
    save_image(data, args.max_iter, out / "serial.png")

    print(f"Serial render {args.width}x{args.height}, max_iter={args.max_iter}: {elapsed:.3f} s")


if __name__ == "__main__":
    main()