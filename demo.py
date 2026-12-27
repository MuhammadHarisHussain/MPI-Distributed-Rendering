"""Demo menu: starts the renderers, the correctness check and the live window.

Run it with plain Python. It starts MPI itself.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from benchmark import STRATEGIES, find_mpiexec
from mandelbrot import VIEWS

# Name: (width, height, max_iter)
PRESETS = {
    "quick": (600, 400, 200),
    "full": (1200, 800, 500),
}

MENU = """
MPI Distributed Rendering
Settings: {settings}

  1  Run the serial version
  2  Run one parallel strategy
  3  Compare all three strategies
  4  Correctness check
  5  Live window
  6  Change settings
  0  Exit"""


def choose(question, options, default):
    """Ask until the user types one of the options. Enter selects the default."""
    while True:
        answer = input(f"{question} ({' / '.join(options)}) [{default}]: ").strip().lower()
        if not answer:
            return default
        if answer in options:
            return answer
        print("Please type one of the options.")


def read_seconds(output):
    """Find the total time in the text printed by a renderer."""
    for line in output.splitlines():
        if line.startswith("Serial render") or line.strip().startswith("total:"):
            return float(line.split(": ")[-1].split()[0])
    raise ValueError("no time found in the output")


class Demo:
    def __init__(self):
        self.mpiexec = find_mpiexec()
        self.scene = "mandelbrot"
        self.preset = "quick"
        self.view = "full"
        self.processes = 4
        self.rendered = set()  # results made with the current settings

    def run(self, script, *arguments, mpi=False):
        """Run a script from src and return its output, or None if it failed."""
        command = [sys.executable, str(ROOT / "src" / script), *arguments]
        if mpi:
            command = [self.mpiexec, "-n", str(self.processes), *command]
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if done.returncode != 0:
            print(done.stdout + done.stderr)
            return None
        return done.stdout

    def size_arguments(self):
        width, height, max_iter = PRESETS[self.preset]
        size = ["--width", str(width), "--height", str(height)]
        if self.scene == "spheres":
            return size
        return [*size, "--max-iter", str(max_iter), "--view", self.view]

    def settings_text(self):
        width, height, max_iter = PRESETS[self.preset]
        if self.scene == "spheres":
            scene = f"ray-traced spheres, {self.preset} preset ({width}x{height})"
        else:
            scene = (f"Mandelbrot {self.view} view, {self.preset} preset "
                     f"({width}x{height}, {max_iter} iterations)")
        return f"{scene}, p = {self.processes}"

    def result_file(self, name):
        """Results of the ray-traced scene are saved under their own names."""
        prefix = "ray_" if self.scene == "spheres" else ""
        return f"results/{prefix}{name}.npy"

    def render(self, name):
        """Run "serial" or one strategy, and return its output."""
        print(f"Rendering: {name}...", flush=True)
        arguments = self.size_arguments()
        if self.scene == "spheres":
            script = "ray_serial.py" if name == "serial" else "ray_parallel.py"
            if name != "serial":
                arguments += ["--strategy", name]
        else:
            script = "serial.py" if name == "serial" else f"parallel_{name}.py"
        output = self.run(script, *arguments, mpi=name != "serial")
        if output is not None:
            self.rendered.add(name)
        return output

    def is_correct(self, name):
        """Use check.py to compare one result with the serial result."""
        return self.run("check.py", self.result_file(name)) is not None

    def show_serial(self):
        print(self.render("serial") or "The run failed.")

    def show_strategy(self):
        print(self.render(choose("Strategy", STRATEGIES, "dynamic")) or "The run failed.")

    def compare(self):
        """Run serial and all strategies, then print one small table."""
        times = {}
        for name in ["serial", *STRATEGIES]:
            output = self.render(name)
            if output is None:
                return
            times[name] = read_seconds(output)

        print(f"\n{'Version':<10}{'Time (s)':>10}{'Speedup':>10}{'Check':>8}")
        print(f"{'serial':<10}{times['serial']:>10.3f}{'-':>10}{'-':>8}")
        for name in STRATEGIES:
            result = "PASS" if self.is_correct(name) else "FAIL"
            speedup = times["serial"] / times[name]
            print(f"{name:<10}{times[name]:>10.3f}{speedup:>10.2f}{result:>8}")
        print("\nOne run each, for demonstration. The study uses the median of 3 runs.")

    def check(self):
        """Check every result that was made with the current settings."""
        names = [name for name in [*STRATEGIES, "live"] if name in self.rendered]
        if not names:
            print("Nothing to check yet. Run a strategy or the live window first.")
            return
        if "serial" not in self.rendered and self.render("serial") is None:
            return
        for name in names:
            output = self.run("check.py", self.result_file(name))
            if output:
                print(output.strip())

    def live(self):
        if self.processes < 2:
            print("The live window needs at least 2 processes.")
            return
        strategy = choose("Strategy", STRATEGIES, "dynamic")
        print("Close the window to return to the menu.", flush=True)
        output = self.run("live.py", *self.size_arguments(), "--scene", self.scene,
                          "--strategy", strategy, mpi=True)
        # Nothing is saved if the window was closed before the render finished.
        if output and "Saved" in output:
            self.rendered.add("live")

    def change_settings(self):
        self.scene = choose("Scene", ["mandelbrot", "spheres"], self.scene)
        self.preset = choose("Preset", list(PRESETS), self.preset)
        if self.scene == "mandelbrot":
            self.view = choose("View", list(VIEWS), self.view)
        self.processes = int(choose("Processes", ["1", "2", "4", "8"],
                                    str(self.processes)))
        self.rendered.clear()  # older results do not match the new settings

    def menu(self):
        actions = {"1": self.show_serial, "2": self.show_strategy, "3": self.compare,
                   "4": self.check, "5": self.live, "6": self.change_settings}
        while True:
            print(MENU.format(settings=self.settings_text()))
            choice = input("Choice: ").strip()
            if choice == "0":
                return
            if choice in actions:
                actions[choice]()
            else:
                print("Please type a number from the menu.")


if __name__ == "__main__":
    try:
        Demo().menu()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
