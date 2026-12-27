"""Correctness test: a parallel result must be identical to the serial baseline."""
import sys

import numpy as np


def size_text(image):
    """Return the image size as width x height, like the command-line arguments."""
    height, width = image.shape
    return f"{width}x{height}"


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python src/check.py results/<name>.npy")

    serial = np.load("results/serial.npy")
    parallel = np.load(sys.argv[1])

    if serial.shape != parallel.shape:
        print(f"FAIL: different sizes: serial is {size_text(serial)}, "
              f"{sys.argv[1]} is {size_text(parallel)}")
        print("Run src/serial.py again with the same arguments as the parallel run.")
        sys.exit(1)

    if np.array_equal(serial, parallel):
        print(f"PASS: {sys.argv[1]} is identical to the serial baseline")
    else:
        print(f"FAIL: {sys.argv[1]} differs from the serial baseline")
        print("Check that both runs used the same --view and --max-iter.")
        sys.exit(1)


if __name__ == "__main__":
    main()