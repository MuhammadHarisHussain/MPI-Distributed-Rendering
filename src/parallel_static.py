"""Static block renderer: each rank computes one continuous band of rows."""
import argparse
from pathlib import Path

import numpy as np
from mpi4py import MPI

from mandelbrot import render_row
from serial import save_image


def block_ranges(height, size):
    """Split the rows into `size` continuous bands whose sizes differ by at most one."""
    base, extra = divmod(height, size)
    ranges = []
    start = 0
    for rank in range(size):
        rows = base + (1 if rank < extra else 0)
        ranges.append((start, start + rows))
        start += rows
    return ranges


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--max-iter", type=int, default=500)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    comm.Barrier()
    start = MPI.Wtime()

    # Scatter: rank 0 tells every rank which rows to render.
    ranges = block_ranges(args.height, size) if rank == 0 else None
    first, last = comm.scatter(ranges, root=0)
    scatter_time = MPI.Wtime() - start

    # Compute
    compute_start = MPI.Wtime()
    local = np.empty((last - first, args.width), dtype=np.int32)
    for i, y in enumerate(range(first, last)):
        local[i] = render_row(y, args.width, args.height, args.max_iter)
    compute_time = MPI.Wtime() - compute_start

    # Wait for the slowest rank, so that waiting is not counted as gather time.
    comm.Barrier()

    # Gather: rank 0 collects the bands into one image.
    gather_start = MPI.Wtime()
    image = None
    recv = None
    if rank == 0:
        image = np.empty((args.height, args.width), dtype=np.int32)
        counts = [(b - a) * args.width for a, b in block_ranges(args.height, size)]
        displs = [a * args.width for a, _ in block_ranges(args.height, size)]
        recv = [image, counts, displs, MPI.INT32_T]
    comm.Gatherv(local, recv, root=0)
    end = MPI.Wtime()

    gather_time = end - gather_start
    total_time = end - start
    compute_times = comm.gather(compute_time, root=0)

    if rank == 0:
        out = Path("results")
        out.mkdir(exist_ok=True)
        np.save(out / "static.npy", image)
        save_image(image, args.max_iter, out / "static.png")

        mean = sum(compute_times) / size
        imbalance = max(compute_times) / mean - 1

        print(f"Static block, p={size}")
        for r, t in enumerate(compute_times):
            print(f"  rank {r}: compute {t:.3f} s")
        print(f"  scatter: {scatter_time:.6f} s")
        print(f"  gather:  {gather_time:.6f} s")
        print(f"  total:   {total_time:.3f} s")
        print(f"  load imbalance: {imbalance:.2f}")


if __name__ == "__main__":
    main()