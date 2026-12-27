# MPI Distributed Rendering

Parallel Mandelbrot renderer using MPI (mpi4py). CSC 4106 Parallel and Distributed Computing semester project, SZABIST Karachi.

**Group:** Muhammad Ahmed Rayyan, Muhammad Haris Hussain

![Rendered Mandelbrot set](docs/mandelbrot.png)

## Strategies

| Script | How rows are assigned |
|---|---|
| `src/serial.py` | One process (baseline) |
| `src/parallel_static.py` | One continuous band per rank |
| `src/parallel_cyclic.py` | Rank r takes rows r, r+p, r+2p, ... |
| `src/parallel_dynamic.py` | Rank 0 hands out chunks of rows on demand |

## Requirements

- Windows 10 or 11
- Python 3
- Git
- [Microsoft MPI](https://www.microsoft.com/download/details.aspx?id=105289) (`msmpisetup.exe`). Reopen the terminal after installing.

## Setup

```powershell
git clone https://github.com/MuhammadHarisHussain/MPI-Distributed-Rendering.git
```

```powershell
cd MPI-Distributed-Rendering
```

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

## Demo menu

The easiest way to try everything. It starts MPI itself, so run it with plain Python:

```powershell
python demo.py
```

The menu can run the serial version or one strategy, compare all three in a table, check correctness and open the live window. "Change settings" selects the view, the number of processes and the preset:

| Preset | Size | Iterations |
|---|---|---|
| `quick` (default) | 600x400 | 200 |
| `full` | 1200x800 | 500 |

Its times are single runs for demonstration, not results of the scalability study.

## Run

Run the serial version first, because the correctness test compares against its output.

```powershell
python src\serial.py
```

```powershell
& "$env:MSMPI_BIN\mpiexec.exe" -n 4 python src\parallel_static.py
```

```powershell
& "$env:MSMPI_BIN\mpiexec.exe" -n 4 python src\parallel_cyclic.py
```

```powershell
& "$env:MSMPI_BIN\mpiexec.exe" -n 4 python src\parallel_dynamic.py
```

All renderers accept `--width`, `--height`, `--max-iter` and `--view`. The dynamic renderer also accepts `--chunk` (rows per task, default 4).

Each run saves two files in `results\`: a colour `.png` image, and a `.npy` file with the raw iteration counts. Points inside the set are black.

### Views

`--view` selects the region to render:

| View | Region |
|---|---|
| `full` | The whole set (default) |
| `seahorse` | Valley between the main body and the large circle on its left |
| `elephant` | Valley on the right side of the main body |
| `spiral` | Close-up of one spiral in the seahorse valley |

```powershell
python src\serial.py --view seahorse
```

```powershell
& "$env:MSMPI_BIN\mpiexec.exe" -n 4 python src\parallel_dynamic.py --view seahorse
```

The scalability study uses the `full` view only.

## Live window

Shows the image while it is being rendered. `--strategy` is `static`, `cyclic` or `dynamic` (default).

```powershell
& "$env:MSMPI_BIN\mpiexec.exe" -n 4 python src\live.py --strategy static
```

Rank 0 only displays, so `-n 4` gives 3 rendering ranks with every strategy. At least 2 processes are needed. The window shows the elapsed time and the rows completed by each rank. "Tint rows by rank" colours each row by the rank that rendered it. Close the window to end the program.

**For demonstration only.** The elapsed time includes drawing and display delays, so it is never used in the scalability study.

A finished render is saved as `results\live.npy`. To check it, run `src\serial.py` with the same arguments first:

```powershell
python src\check.py results\live.npy
```

## Correctness test

Run `src\serial.py` first with the same `--width`, `--height`, `--max-iter` and `--view` as the parallel run. The check compares against the last serial result, so different arguments give `FAIL`. Different image sizes are reported separately.

Each check must print `PASS`: the parallel iteration counts are identical to the serial ones.

```powershell
python src\check.py results\static.npy
```

```powershell
python src\check.py results\cyclic.npy
```

```powershell
python src\check.py results\dynamic.npy
```

### Automated tests

The `pytest` tests render a small image with every strategy at p = 1, 2 and 4, and compare it with the serial result. They use a temporary folder, so `results\` is not changed.

```powershell
python -m pytest
```

## Scalability study

Runs p = 1, 2, 4, 8 and 16, three times each, and writes the timings to `results\`:

```powershell
python src\benchmark.py
```

The analysis script reads the recorded timings in `docs\data\` and regenerates the table and charts:

```powershell
python src\analyze.py
```

## Results

Test laptop: 4 physical cores. Image: 1200x800, 500 iterations. Serial baseline: 22.515 s.

| Strategy | Speedup at p = 4 | Best speedup |
|---|---|---|
| Static block | 1.45 | 1.98 (p = 16) |
| Cyclic | 2.04 | 2.18 (p = 8) |
| Dynamic | 2.17 | 2.24 (p = 8) |

Full table: [docs/results.md](docs/results.md)

![Speedup](docs/charts/speedup.png)

![Efficiency](docs/charts/efficiency.png)