"""Colour palette: turns iteration counts into an RGB image."""
import numpy as np

# Colour stops, from points that escape at once to points that almost stay inside.
STOPS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
COLOURS = np.array([
    (0, 7, 60),        # dark blue
    (25, 85, 170),     # blue
    (110, 195, 235),   # light blue
    (250, 250, 220),   # cream
    (255, 165, 20),    # orange
    (140, 30, 10),     # dark red
])


def colorize(data, max_iter):
    """Return an RGB array for the iteration counts. Points inside the set are black."""
    # The log scale spreads out the low counts, where most of the pixels are.
    position = np.log(np.maximum(data, 1)) / np.log(max(max_iter, 2))

    # Blend red, green and blue separately between the two nearest colour stops.
    channels = [np.interp(position, STOPS, COLOURS[:, i]) for i in range(3)]
    rgb = np.stack(channels, axis=-1).astype(np.uint8)

    rgb[data == max_iter] = 0
    return rgb
