"""Parallel ray-traced scene with the same three strategies as the Mandelbrot set.

Separate from the scalability study: nothing is written to results/timings.csv.
"""
import numpy as np
from mpi4py import MPI

from parallel_dynamic import master, worker_loop
from parallel_static import block_ranges
from ray_serial import build_parser, save_result
from raytracer import render_chunk, render_row


def render_fixed(comm, args):
    """Static and cyclic: every rank knows its rows from the start."""
    rank = comm.Get_rank()
    size = comm.Get_size()
    if args.strategy == "static":
        first, last = block_ranges(args.height, size)[rank]
        rows = slice(first, last)
    else:
        rows = slice(rank, None, size)

    start = MPI.Wtime()
    numbers = range(args.height)[rows]
    local = np.empty((len(numbers), args.width), dtype=np.int32)
    for i, y in enumerate(numbers):
        local[i] = render_row(y, args.width, args.height)
    compute_time = MPI.Wtime() - start

    parts = comm.gather((rows, local), root=0)
    image = None
    if rank == 0:
        image = np.empty((args.height, args.width), dtype=np.int32)
        for rows, pixels in parts:
            image[rows] = pixels
    return image, compute_time


def render_dynamic(comm, args):
    """Dynamic: the master-worker code of parallel_dynamic.py with another kernel."""
    if comm.Get_size() == 1:
        # No workers available, so rank 0 does all the work itself.
        start = MPI.Wtime()
        image = render_chunk(0, args.height, args)
        return image, MPI.Wtime() - start
    if comm.Get_rank() == 0:
        image, _, _ = master(comm, args)
        return image, None  # the master does not render
    return None, worker_loop(comm, args, render_chunk)


def main():
    parser = build_parser()
    parser.add_argument("--strategy", choices=["static", "cyclic", "dynamic"],
                        default="dynamic")
    parser.add_argument("--chunk", type=int, default=4, help="rows per task (dynamic only)")
    args = parser.parse_args()
    comm = MPI.COMM_WORLD

    comm.Barrier()
    start = MPI.Wtime()
    render = render_dynamic if args.strategy == "dynamic" else render_fixed
    image, compute_time = render(comm, args)
    total = MPI.Wtime() - start

    compute_times = comm.gather(compute_time, root=0)
    if comm.Get_rank() == 0:
        save_result(f"ray_{args.strategy}", image)
        print(f"ray-traced scene, {args.strategy}, p={comm.Get_size()}")
        for rank, seconds in enumerate(compute_times):
            if seconds is not None:
                print(f"  rank {rank}: compute {seconds:.3f} s")
        print(f"  total: {total:.3f} s")


if __name__ == "__main__":
    main()
