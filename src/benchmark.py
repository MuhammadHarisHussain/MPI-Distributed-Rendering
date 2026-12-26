"""Scaling study: run the serial and parallel renderers repeatedly and log the timings."""
import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

STRATEGIES = ["static", "cyclic", "dynamic"]
PROCESS_COUNTS = [1, 2, 4, 8, 16]


def find_mpiexec():
    """Use MS-MPI's install folder if set, otherwise whatever mpiexec is on PATH."""
    folder = os.environ.get("MSMPI_BIN")
    if folder:
        return str(Path(folder) / "mpiexec.exe")
    found = shutil.which("mpiexec")
    if not found:
        sys.exit("mpiexec not found: install MPI or add it to PATH")
    return found


def run(command):
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"Command failed: {' '.join(command)}\n{done.stdout}\n{done.stderr}")
    return done.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--max-iter", type=int, default=500)
    args = parser.parse_args()

    mpiexec = find_mpiexec()
    size_args = ["--width", str(args.width), "--height", str(args.height),
                 "--max-iter", str(args.max_iter)]

    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "timings.csv").unlink(missing_ok=True)

    serial_times = []
    for i in range(1, args.repeats + 1):
        print(f"Round {i}/{args.repeats}")

        output = run([sys.executable, "src/serial.py", *size_args])
        seconds = float(output.strip().split(": ")[-1].split()[0])
        serial_times.append(seconds)
        print(f"  serial: {seconds:.3f} s")
        baseline = np.load(out / "serial.npy")

        for strategy in STRATEGIES:
            for p in PROCESS_COUNTS:
                run([mpiexec, "-n", str(p), sys.executable,
                     f"src/parallel_{strategy}.py", *size_args])
                if not np.array_equal(baseline, np.load(out / f"{strategy}.npy")):
                    sys.exit(f"FAIL: {strategy} at p={p} differs from serial")
                print(f"  {strategy} p={p}: PASS")

    with (out / "serial_timings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "total"])
        for i, seconds in enumerate(serial_times, 1):
            writer.writerow([i, f"{seconds:.6f}"])

    print("Done. Timings are in results/timings.csv and results/serial_timings.csv")


if __name__ == "__main__":
    main()