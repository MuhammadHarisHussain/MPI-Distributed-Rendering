"""Live window: rank 0 shows the image while the other ranks render it.

For demonstration only. Its times include drawing, so they are not used in the study.
"""
import time
import tkinter as tk
from pathlib import Path

import numpy as np
from mpi4py import MPI
from PIL import Image, ImageTk

import raytracer
from common import build_parser
from palette import colorize
from parallel_dynamic import render_chunk
from parallel_static import block_ranges

TASK_TAG = 1
RESULT_TAG = 2
STOP_TAG = 3

POLL_MS = 5       # how often rank 0 looks for new results
REDRAW_MS = 50    # how often the picture is redrawn
MAX_RESULTS = 20  # results handled per poll, so that the window stays responsive

BACKGROUND = 40   # dark grey for rows that are not rendered yet
RANK_COLOURS = [(230, 60, 60), (60, 180, 75), (70, 110, 255), (255, 200, 0),
                (200, 70, 220), (0, 200, 200), (255, 130, 40), (170, 170, 170)]


def rank_colour(rank):
    """Return the tint of a rendering rank (colours repeat after 8 ranks)."""
    return RANK_COLOURS[(rank - 1) % len(RANK_COLOURS)]


# ---------- Rendering ranks (1 to p-1) ----------

def pieces(comm, args):
    """Yield the (first, last) row ranges that this rank must render."""
    worker = comm.Get_rank() - 1
    workers = comm.Get_size() - 1

    if args.strategy == "static":
        first, last = block_ranges(args.height, workers)[worker]
        for y in range(first, last):
            yield y, y + 1
    elif args.strategy == "cyclic":
        for y in range(worker, args.height, workers):
            yield y, y + 1
    else:
        # Dynamic: rank 0 sends the next chunk, or None when no rows are left.
        while (task := comm.recv(source=0, tag=TASK_TAG)) is not None:
            yield task


def render(comm, args):
    """Render this rank's rows and send each finished piece to rank 0."""
    kernel = raytracer.render_chunk if args.scene == "spheres" else render_chunk
    for first, last in pieces(comm, args):
        if comm.iprobe(source=0, tag=STOP_TAG):
            break
        comm.send((first, kernel(first, last, args)), dest=0, tag=RESULT_TAG)
    comm.send(None, dest=0, tag=RESULT_TAG)  # this rank has finished

    # Sleep until the window is closed. A plain recv would keep a CPU core busy.
    while not comm.iprobe(source=0, tag=STOP_TAG):
        time.sleep(0.05)
    comm.recv(source=0, tag=STOP_TAG)


# ---------- Rank 0: receives rows and shows them ----------

class LiveWindow:
    def __init__(self, comm, args):
        self.comm = comm
        self.args = args
        self.workers = range(1, comm.Get_size())
        self.active = len(self.workers)  # ranks that have not finished yet
        self.next_row = 0                # next row to hand out (dynamic only)
        self.rows_done = {rank: 0 for rank in self.workers}

        # Raw result (iteration counts or packed colours), plus the picture
        # in normal and tinted colours.
        self.image = np.zeros((args.height, args.width), dtype=np.int32)
        self.plain = np.full((args.height, args.width, 3), BACKGROUND, dtype=np.uint8)
        self.tinted = self.plain.copy()

        self.build_widgets()

    def build_widgets(self):
        self.root = tk.Tk()
        scene = "ray-traced scene" if self.args.scene == "spheres" else f"{self.args.view} view"
        self.root.title(f"Live render: {self.args.strategy}, {scene}")
        self.root.geometry("+10+10")  # top left, so that the whole window fits

        # Scale the picture to fit the screen, leaving space for the side panel.
        scale = min((self.root.winfo_screenwidth() - 320) / self.args.width,
                    (self.root.winfo_screenheight() - 160) / self.args.height)
        self.shown_size = (max(1, int(self.args.width * scale)),
                           max(1, int(self.args.height * scale)))
        self.filter = Image.Resampling.BILINEAR if scale < 1 else Image.Resampling.NEAREST

        self.picture = tk.Label(self.root, borderwidth=0)
        self.picture.pack(side="left")
        panel = tk.Frame(self.root, padx=16, pady=16)
        panel.pack(side="left", fill="y")

        tk.Label(panel, text=f"Strategy: {self.args.strategy}",
                 font=("Segoe UI", 14, "bold")).pack(anchor="w")
        self.time_label = tk.Label(panel, font=("Segoe UI", 12))
        self.time_label.pack(anchor="w", pady=(8, 0))
        self.status_label = tk.Label(panel, font=("Segoe UI", 12), text="Rendering...")
        self.status_label.pack(anchor="w")

        self.tint = tk.BooleanVar(self.root, value=True)
        tk.Checkbutton(panel, text="Tint rows by rank", variable=self.tint,
                       command=self.redraw, font=("Segoe UI", 11)).pack(anchor="w", pady=12)

        # Legend: one colour and row counter per rendering rank.
        self.row_labels = {}
        for rank in self.workers:
            line = tk.Frame(panel)
            line.pack(anchor="w", pady=2)
            tk.Label(line, width=3, bg="#%02x%02x%02x" % rank_colour(rank)).pack(side="left")
            self.row_labels[rank] = tk.Label(line, font=("Segoe UI", 11))
            self.row_labels[rank].pack(side="left", padx=8)

    def run(self):
        """Show the window until the user closes it, then stop the other ranks."""
        self.redraw()
        self.root.update()

        self.comm.Barrier()
        self.start = MPI.Wtime()
        if self.args.strategy == "dynamic":
            for rank in self.workers:
                self.send_task(rank)
        self.poll()
        self.refresh()
        self.root.mainloop()
        self.stop_workers()

    def send_task(self, rank):
        """Send the next chunk of rows to a rank, or None when no rows are left."""
        task = None
        if self.next_row < self.args.height:
            task = (self.next_row, min(self.next_row + self.args.chunk, self.args.height))
            self.next_row = task[1]
        self.comm.send(task, dest=rank, tag=TASK_TAG)

    def receive(self):
        """Receive one message from any rank and store its rows."""
        status = MPI.Status()
        result = self.comm.recv(source=MPI.ANY_SOURCE, tag=RESULT_TAG, status=status)
        rank = status.Get_source()
        if result is None:
            self.active -= 1
            return

        first, rows = result
        last = first + len(rows)
        if self.args.scene == "spheres":
            colours = raytracer.unpack(rows)
        else:
            colours = colorize(rows, self.args.max_iter)
        self.image[first:last] = rows
        self.plain[first:last] = colours
        # Tint: half the normal colour plus half the rank's colour.
        self.tinted[first:last] = colours // 2 + np.array(rank_colour(rank), np.uint8) // 2
        self.rows_done[rank] += len(rows)

        if self.args.strategy == "dynamic":
            self.send_task(rank)

    def poll(self):
        """Take the results that have arrived, then let tkinter handle the window."""
        for _ in range(MAX_RESULTS):
            if not self.comm.iprobe(source=MPI.ANY_SOURCE, tag=RESULT_TAG):
                break
            self.receive()

        if self.active > 0:
            self.root.after(POLL_MS, self.poll)
        else:
            self.finish()

    def refresh(self):
        """Redraw at a fixed rate while the ranks are still rendering."""
        if self.active > 0:
            self.update_time()
            self.redraw()
            self.root.after(REDRAW_MS, self.refresh)

    def update_time(self):
        self.time_label.config(text=f"Elapsed: {MPI.Wtime() - self.start:.1f} s")

    def redraw(self):
        pixels = self.tinted if self.tint.get() else self.plain
        picture = Image.fromarray(pixels).resize(self.shown_size, self.filter)
        # Keep a reference, otherwise Python deletes the picture while it is shown.
        self.photo = ImageTk.PhotoImage(picture)
        self.picture.config(image=self.photo)
        for rank, label in self.row_labels.items():
            label.config(text=f"Rank {rank}: {self.rows_done[rank]} rows")

    def finish(self):
        """Show the final state and save the result for check.py."""
        self.update_time()
        self.redraw()
        out = Path("results")
        out.mkdir(exist_ok=True)
        name = "ray_live" if self.args.scene == "spheres" else "live"
        np.save(out / f"{name}.npy", self.image)
        Image.fromarray(self.plain).save(out / f"{name}.png")
        self.status_label.config(text="Finished")
        print(f"Saved results/{name}.npy and results/{name}.png")

    def stop_workers(self):
        """Tell every rank to stop, and receive what is still on its way."""
        self.next_row = self.args.height  # hand out no more rows
        for rank in self.workers:
            self.comm.send(None, dest=rank, tag=STOP_TAG)
        while self.active > 0:
            self.receive()


def main():
    parser = build_parser()
    parser.add_argument("--scene", choices=["mandelbrot", "spheres"], default="mandelbrot",
                        help="spheres is the ray-traced scene (ignores --view and --max-iter)")
    parser.add_argument("--strategy", choices=["static", "cyclic", "dynamic"],
                        default="dynamic")
    parser.add_argument("--chunk", type=int, default=4, help="rows per task (dynamic only)")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    if comm.Get_size() < 2:
        raise SystemExit("live.py needs at least 2 processes: rank 0 only displays")

    if rank == 0:
        LiveWindow(comm, args).run()
    else:
        comm.Barrier()
        render(comm, args)


if __name__ == "__main__":
    main()
