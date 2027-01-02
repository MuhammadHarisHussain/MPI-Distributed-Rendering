"""Serial baseline of the ray-traced scene."""
import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from raytracer import render_chunk, unpack


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=800)
    return parser


def save_result(name, image):
    """Save the packed pixels for check.py and the picture as PNG."""
    out = Path("results")
    out.mkdir(exist_ok=True)
    np.save(out / f"{name}.npy", image)
    Image.fromarray(unpack(image)).save(out / f"{name}.png")


def main():
    args = build_parser().parse_args()

    start = time.perf_counter()
    image = render_chunk(0, args.height, args)
    elapsed = time.perf_counter() - start

    save_result("ray_serial", image)
    print(f"Serial render {args.width}x{args.height}, ray-traced scene: {elapsed:.3f} s")


if __name__ == "__main__":
    main()
