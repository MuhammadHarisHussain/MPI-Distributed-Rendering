"""Static cyclic renderer: rank r computes rows r, r+p, r+2p, ..."""
import numpy as np
from mpi4py import MPI

from common import build_parser, report
from mandelbrot import render_row


def main():
    args = build_parser().parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    comm.Barrier()
    start = MPI.Wtime()

    # Scatter: rank 0 tells every rank its first row and the step.
    tasks = [(r, size) for r in range(size)] if rank == 0 else None
    first, step = comm.scatter(tasks, root=0)
    scatter_time = MPI.Wtime() - start

    # Compute
    compute_start = MPI.Wtime()
    rows = range(first, args.height, step)
    local = np.empty((len(rows), args.width), dtype=np.int32)
    for i, y in enumerate(rows):
        local[i] = render_row(y, args.width, args.height, args.max_iter, args.view)
    compute_time = MPI.Wtime() - compute_start

    comm.Barrier()

    # Gather: collect all rows, then put them back in their correct positions.
    gather_start = MPI.Wtime()
    image = None
    recv = None
    if rank == 0:
        row_counts = [len(range(r, args.height, size)) for r in range(size)]
        counts = [n * args.width for n in row_counts]
        displs = [sum(counts[:r]) for r in range(size)]
        buffer = np.empty((args.height, args.width), dtype=np.int32)
        recv = [buffer, counts, displs, MPI.INT32_T]
    comm.Gatherv(local, recv, root=0)
    if rank == 0:
        image = np.empty_like(buffer)
        offset = 0
        for r, n in enumerate(row_counts):
            image[r::size] = buffer[offset:offset + n]
            offset += n
    end = MPI.Wtime()

    compute_times = comm.gather(compute_time, root=0)

    if rank == 0:
        report("cyclic", image, args, size, compute_times,
               scatter_time, end - gather_start, end - start)


if __name__ == "__main__":
    main()