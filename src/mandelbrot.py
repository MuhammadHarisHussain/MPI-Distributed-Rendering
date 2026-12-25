"""Mandelbrot kernel shared by the serial and parallel renderers."""
import numpy as np

X_MIN, X_MAX = -2.0, 1.0
Y_MIN, Y_MAX = -1.0, 1.0


def render_row(y, width, height, max_iter):
    """Return the escape iteration count of every pixel in row y."""
    row = np.zeros(width, dtype=np.int32)
    imag = Y_MIN + (Y_MAX - Y_MIN) * y / (height - 1)

    for x in range(width):
        real = X_MIN + (X_MAX - X_MIN) * x / (width - 1)
        c = complex(real, imag)
        z = 0j
        n = 0
        while n < max_iter and z.real * z.real + z.imag * z.imag <= 4.0:
            z = z * z + c
            n += 1
        row[x] = n

    return row