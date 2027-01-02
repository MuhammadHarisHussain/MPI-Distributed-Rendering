"""Dynamic master-worker renderer: rank 0 hands out small chunks of rows on demand."""
import numpy as np
from mpi4py import MPI

from common import build_parser, report
from mandelbrot import render_row

TASK_TAG = 1
RESULT_TAG = 2


def render_chunk(first, last, args):
    return np.array(
        [render_row(y, args.width, args.height, args.max_iter, args.view)
         for y in range(first, last)],
        dtype=np.int32,
    )


def master(comm, args):
    size = comm.Get_size()
    image = np.empty((args.height, args.width), dtype=np.int32)
    status = MPI.Status()
    next_row = 0
    assigned = {}
    scatter_time = 0.0
    gather_time = 0.0

    def send_task(worker):
        """Send the next chunk to a worker, or None when no rows are left."""
        nonlocal next_row, scatter_time
        task = None
        if next_row < args.height:
            task = (next_row, min(next_row + args.chunk, args.height))
            next_row = task[1]
            assigned[worker] = task
        t = MPI.Wtime()
        comm.send(task, dest=worker, tag=TASK_TAG)
        scatter_time += MPI.Wtime() - t

    for worker in range(1, size):
        send_task(worker)

    while assigned:
        # Probe first, so that time spent waiting is not counted as gather time.
        comm.Probe(source=MPI.ANY_SOURCE, tag=RESULT_TAG, status=status)
        worker = status.Get_source()
        first, last = assigned.pop(worker)

        t = MPI.Wtime()
        comm.Recv(image[first:last], source=worker, tag=RESULT_TAG)
        gather_time += MPI.Wtime() - t

        send_task(worker)

    return image, scatter_time, gather_time


def worker_loop(comm, args, render=render_chunk):
    """Render chunks until rank 0 sends None. The ray tracer passes its own function."""
    compute_time = 0.0
    while True:
        task = comm.recv(source=0, tag=TASK_TAG)
        if task is None:
            return compute_time
        t = MPI.Wtime()
        rows = render(task[0], task[1], args)
        compute_time += MPI.Wtime() - t
        comm.Send(rows, dest=0, tag=RESULT_TAG)


def main():
    parser = build_parser()
    parser.add_argument("--chunk", type=int, default=4, help="rows per task")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    comm.Barrier()
    start = MPI.Wtime()

    image = None
    scatter_time = gather_time = compute_time = 0.0

    if size == 1:
        # No workers available, so rank 0 does all the work itself.
        image = render_chunk(0, args.height, args)
        compute_time = MPI.Wtime() - start
    elif rank == 0:
        image, scatter_time, gather_time = master(comm, args)
    else:
        compute_time = worker_loop(comm, args)

    total_time = MPI.Wtime() - start
    compute_times = comm.gather(compute_time, root=0)

    if rank == 0:
        workers = compute_times if size == 1 else compute_times[1:]
        report("dynamic", image, args, size, workers,
               scatter_time, gather_time, total_time)


if __name__ == "__main__":
    main()