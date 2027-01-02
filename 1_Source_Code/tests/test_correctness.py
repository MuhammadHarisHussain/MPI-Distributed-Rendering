"""Correctness tests: every strategy must give exactly the serial result.

Each test runs the real scripts in a temporary folder, so results/ is not changed.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from benchmark import STRATEGIES, find_mpiexec
from raytracer import hit_sphere, in_shadow, unpack

# 61 rows cannot be divided evenly by 2 or 4, so the ranks get different row counts.
SIZE = ["--width", "90", "--height", "61", "--max-iter", "100"]


def run(folder, script, *arguments, processes=None):
    """Run a script from src inside the folder. Use MPI if processes is given."""
    command = [sys.executable, str(SRC / script), *arguments]
    if processes:
        command = [find_mpiexec(), "-n", str(processes), *command]
    return subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=60)


def render(folder, name, *arguments, processes=None):
    """Render with one script and return the iteration counts that it saved."""
    script = "serial.py" if name == "serial" else f"parallel_{name}.py"
    done = run(folder, script, *arguments, processes=processes)
    assert done.returncode == 0, done.stdout + done.stderr
    return np.load(folder / "results" / f"{name}.npy")


@pytest.mark.parametrize("processes", [1, 2, 4], ids=["p1", "p2", "p4"])
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategy_equals_serial(tmp_path, strategy, processes):
    serial = render(tmp_path, "serial", *SIZE)
    parallel = render(tmp_path, strategy, *SIZE, processes=processes)
    assert np.array_equal(serial, parallel)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_zoomed_view_equals_serial(tmp_path, strategy):
    arguments = [*SIZE, "--view", "seahorse"]
    serial = render(tmp_path, "serial", *arguments)
    parallel = render(tmp_path, strategy, *arguments, processes=2)
    assert np.array_equal(serial, parallel)


@pytest.mark.parametrize("processes", [1, 2, 4], ids=["p1", "p2", "p4"])
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_ray_traced_scene_equals_serial(tmp_path, strategy, processes):
    size = SIZE[:4]  # the ray tracer has no --max-iter
    done = run(tmp_path, "ray_serial.py", *size)
    assert done.returncode == 0, done.stdout + done.stderr
    done = run(tmp_path, "ray_parallel.py", *size, "--strategy", strategy, processes=processes)
    assert done.returncode == 0, done.stdout + done.stderr

    results = tmp_path / "results"
    serial = np.load(results / "ray_serial.npy")
    assert np.array_equal(serial, np.load(results / f"ray_{strategy}.npy"))
    assert len(np.unique(serial)) > 100  # a real picture, not one flat colour

    done = run(tmp_path, "check.py", f"results/ray_{strategy}.npy")
    assert done.returncode == 0
    assert "PASS" in done.stdout


def test_ray_hits_sphere_at_known_distance():
    # A sphere of radius 1 whose centre is 5 away is first hit at distance 4.
    assert hit_sphere((0, 0, 0), (0, 0, 1), (0, 0, 5), 1) == 4
    assert hit_sphere((0, 0, 0), (0, 1, 0), (0, 0, 5), 1) is None


def test_shadow_and_open_floor():
    assert in_shadow((0.6, 0.0, 6.5))       # behind the red sphere, away from the light
    assert not in_shadow((0.0, 0.0, 2.0))   # open floor in front of the spheres


def test_unpack_splits_colours():
    assert unpack(np.array([[0x0A141E]])).tolist() == [[[10, 20, 30]]]


def save_results(folder, serial, parallel):
    (folder / "results").mkdir()
    np.save(folder / "results" / "serial.npy", serial)
    np.save(folder / "results" / "static.npy", parallel)


def test_check_accepts_equal_results(tmp_path):
    save_results(tmp_path, np.zeros((4, 6)), np.zeros((4, 6)))
    done = run(tmp_path, "check.py", "results/static.npy")
    assert done.returncode == 0
    assert "PASS" in done.stdout


def test_check_reports_one_wrong_pixel(tmp_path):
    wrong = np.zeros((4, 6))
    wrong[2, 3] = 1
    save_results(tmp_path, np.zeros((4, 6)), wrong)
    done = run(tmp_path, "check.py", "results/static.npy")
    assert done.returncode == 1
    assert "FAIL" in done.stdout


def test_check_reports_different_sizes(tmp_path):
    save_results(tmp_path, np.zeros((4, 6)), np.zeros((2, 3)))
    done = run(tmp_path, "check.py", "results/static.npy")
    assert done.returncode == 1
    assert "different sizes" in done.stdout
