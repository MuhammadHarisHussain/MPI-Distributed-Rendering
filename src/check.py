"""Correctness test: a parallel result must be identical to the serial baseline."""
import sys

import numpy as np


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python src/check.py results/<name>.npy")

    serial = np.load("results/serial.npy")
    parallel = np.load(sys.argv[1])

    if np.array_equal(serial, parallel):
        print(f"PASS: {sys.argv[1]} is identical to the serial baseline")
    else:
        print(f"FAIL: {sys.argv[1]} differs from the serial baseline")
        sys.exit(1)


if __name__ == "__main__":
    main()