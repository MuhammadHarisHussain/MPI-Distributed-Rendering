# MPI Distributed Rendering

CSC 4106 Parallel and Distributed Computing, SZABIST Karachi.

**Group:** Muhammad Ahmed Rayyan, Muhammad Haris Hussain

| Folder | Contents |
|---|---|
| [1_Source_Code](1_Source_Code) | Code, tests, data, charts and run instructions |
| [2_Report](2_Report) | Project report |
| [3_Demo_Video](3_Demo_Video) | Demo video |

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

The menu can run the serial version or one strategy, compare all three in a table, check correctness and open the live window. "Change settings" selects the scene (Mandelbrot or ray-traced spheres), the view, the number of processes and the preset:

| Preset | Size | Iterations |
|---|---|---|
| `quick` (default) | 600x400 | 200 |
| `full` | 1200x800 | 500 |

The ray-traced scene uses only the size of the preset.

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

## Ray-traced scene

A second scene for the same three strategies: five spheres on a checkered floor with one light and shadows. The ray tracer is in `src\raytracer.py` and uses no rendering library.

```powershell
python src\ray_serial.py
```

```powershell
& "$env:MSMPI_BIN\mpiexec.exe" -n 4 python src\ray_parallel.py --strategy dynamic
```

`--strategy` is `static`, `cyclic` or `dynamic` (default). Both scripts accept `--width` and `--height` (default 1200x800), and `ray_parallel.py` also accepts `--chunk`.

The results are saved as `results\ray_serial`, `results\ray_static` and so on (`.png` and `.npy`). The check compares `ray_` files with `ray_serial.npy`, so run `ray_serial.py` with the same size first:

```powershell
python src\check.py results\ray_dynamic.npy
```

To watch it in the live window (saved as `results\ray_live`):

```powershell
& "$env:MSMPI_BIN\mpiexec.exe" -n 4 python src\live.py --scene spheres
```

This scene is separate from the scalability study. Its times are only printed, not written to `results\timings.csv`.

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

The `pytest` tests render a small image of both scenes with every strategy at p = 1, 2 and 4, and compare it with the serial result. They use a temporary folder, so `results\` is not changed.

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

## Chunk-size and weak-scaling studies

Each setting runs three times and the median is used. Run it on an idle, plugged-in computer. It takes about 11 minutes on the test laptop.

```powershell
python src\studies.py
```

| Study | What changes | What stays constant |
|---|---|---|
| Chunk size | Chunk size 1, 2, 4, 8, 16, 32 | Dynamic, p = 4, 1200x800, 500 iterations |
| Weak scaling | p = 1, 2, 4, 8 and height 200 x p | 1200x200 pixels per process, 500 iterations |

Weak efficiency is T_1 / T_p, and the ideal value is 1. In the dynamic strategy, rank 0 only hands out rows, so each worker renders p / (p - 1) times the pixels of a static or cyclic rank. This limits its weak efficiency to about (p - 1) / p for p > 1.

The raw timings are saved in `docs\data\` and the charts in `docs\charts\`. `--study chunk` or `--study weak` runs only one study. To redraw the charts from the saved timings without running anything:

```powershell
python src\studies.py --plot-only
```

To test the script in a few seconds, with output in `results\studies_tiny\` only:

```powershell
python src\studies.py --tiny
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

### Chunk size

The median times are all between 9.80 s and 10.26 s, and most of the ranges overlap. The chunk size had no clear effect between 1 and 32 rows. The bars show the fastest and slowest of the three runs.

![Chunk size](docs/charts/chunk_size.png)

### Weak scaling

| Strategy | p = 1 | p = 2 | p = 4 | p = 8 |
|---|---|---|---|---|
| Static block | 1.00 | 0.85 | 0.45 | 0.28 |
| Cyclic | 1.00 | 0.89 | 0.59 | 0.34 |
| Dynamic | 1.00 | 0.51 | 0.67 | 0.36 |

At p = 2, dynamic has only one worker, so its efficiency is about 0.5. At p = 8, eight processes share 4 physical cores. The times of cyclic and dynamic overlap there, so neither is clearly better.

![Weak scaling](docs/charts/weak_scaling.png)