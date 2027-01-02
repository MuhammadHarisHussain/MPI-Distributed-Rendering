"""Static block renderer: each rank computes one continuous band of rows."""
import numpy as np
from mpi4py import MPI

from common import build_parser, report
from mandelbrot import render_row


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
    args = build_parser().parse_args()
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
        local[i] = render_row(y, args.width, args.height, args.max_iter, args.view)
    compute_time = MPI.Wtime() - compute_start

    # Wait for the slowest rank, so that waiting is not counted as gather time.
    comm.Barrier()

    # Gather: rank 0 collects the bands into one image.
    gather_start = MPI.Wtime()
    image = None
    recv = None
    if rank == 0:
        image = np.empty((args.height, args.width), dtype=np.int32)
        counts = [(b - a) * args.width for a, b in ranges]
        displs = [a * args.width for a, _ in ranges]
        recv = [image, counts, displs, MPI.INT32_T]
    comm.Gatherv(local, recv, root=0)
    end = MPI.Wtime()

    compute_times = comm.gather(compute_time, root=0)

    if rank == 0:
        report("static", image, args, size, compute_times,
               scatter_time, end - gather_start, end - start)


if __name__ == "__main__":
    main()