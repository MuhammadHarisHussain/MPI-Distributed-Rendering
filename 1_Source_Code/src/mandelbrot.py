"""Mandelbrot kernel shared by the serial and parallel renderers."""
import numpy as np

# Named regions of the complex plane: (x_min, x_max, y_min, y_max).
# All have a 3:2 shape, so they look right at sizes like 1200x800 or 300x200.
VIEWS = {
    "full": (-2.0, 1.0, -1.0, 1.0),
    "seahorse": (-0.79, -0.73, 0.12, 0.16),
    "elephant": (0.28, 0.34, 0.01, 0.05),
    "spiral": (-0.7486, -0.7420, 0.1105, 0.1149),
}


def render_row(y, width, height, max_iter, view="full"):
    """Return the escape iteration count of every pixel in row y of the view."""
    x_min, x_max, y_min, y_max = VIEWS[view]
    row = np.zeros(width, dtype=np.int32)
    imag = y_min + (y_max - y_min) * y / (height - 1)

    for x in range(width):
        real = x_min + (x_max - x_min) * x / (width - 1)
        c = complex(real, imag)
        z = 0j
        n = 0
        while n < max_iter and z.real * z.real + z.imag * z.imag <= 4.0:
            z = z * z + c
            n += 1
        row[x] = n

    return row