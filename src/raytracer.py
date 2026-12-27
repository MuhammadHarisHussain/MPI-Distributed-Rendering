"""Small ray tracer: spheres on a checkered floor, one light, shadows.

Points, directions and colours are (x, y, z) or (r, g, b) tuples. y points up.
Each pixel is stored as one integer 0xRRGGBB, so an image has the same shape and
type as the Mandelbrot iteration counts, and the same MPI code can send it.
"""
import math

import numpy as np

# Each sphere: (centre, radius, colour). The floor is the plane y = 0.
SPHERES = [
    ((0.0, 1.0, 6.0), 1.0, (220, 60, 50)),
    ((-2.1, 0.7, 5.2), 0.7, (60, 110, 230)),
    ((1.9, 0.6, 4.6), 0.6, (240, 180, 40)),
    ((1.7, 1.3, 8.5), 1.3, (60, 170, 90)),
    ((-0.8, 0.3, 4.0), 0.3, (180, 80, 200)),
]
CAMERA = (0.0, 1.6, 0.0)
FLOOR_COLOURS = [(230, 230, 230), (90, 90, 100)]
SKY = (150, 195, 240)
AMBIENT = 0.25         # brightness of points that the light does not reach
FOG_DISTANCE = 40.0    # the floor fades into the sky up to this distance
EPSILON = 1e-6         # ignore hits at the start of a ray (rounding errors)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def normalize(v):
    """Return v with length 1."""
    length = math.sqrt(dot(v, v))
    return (v[0] / length, v[1] / length, v[2] / length)


def move(origin, direction, t):
    """Return the point at distance t along a ray."""
    return (origin[0] + t * direction[0],
            origin[1] + t * direction[1],
            origin[2] + t * direction[2])


# Direction from every point towards the light, which is very far away like the sun.
LIGHT = normalize((-0.6, 1.0, -0.5))


def hit_sphere(origin, direction, centre, radius):
    """Return the distance to the sphere along the ray, or None if it misses.

    Solves |origin + t * direction - centre| = radius, a quadratic equation in t.
    """
    offset = (origin[0] - centre[0], origin[1] - centre[1], origin[2] - centre[2])
    b = dot(offset, direction)
    c = dot(offset, offset) - radius * radius
    discriminant = b * b - c
    if discriminant < 0:
        return None
    t = -b - math.sqrt(discriminant)
    return t if t > EPSILON else None


def in_shadow(point):
    """Return True if a sphere blocks the way from the point to the light."""
    return any(hit_sphere(point, LIGHT, centre, radius) is not None
               for centre, radius, _ in SPHERES)


def trace(origin, direction):
    """Return the colour seen along one ray."""
    nearest = math.inf
    sphere = None
    for candidate in SPHERES:
        t = hit_sphere(origin, direction, candidate[0], candidate[1])
        if t is not None and t < nearest:
            nearest = t
            sphere = candidate

    fog = 0.0
    if sphere is not None:
        centre, radius, colour = sphere
        point = move(origin, direction, nearest)
        normal = ((point[0] - centre[0]) / radius,
                  (point[1] - centre[1]) / radius,
                  (point[2] - centre[2]) / radius)
    elif direction[1] < 0:
        # The ray goes down without hitting a sphere, so it reaches the floor.
        t = -origin[1] / direction[1]
        if t >= FOG_DISTANCE:
            return SKY
        point = move(origin, direction, t)
        normal = (0.0, 1.0, 0.0)
        colour = FLOOR_COLOURS[(math.floor(point[0]) + math.floor(point[2])) % 2]
        fog = t / FOG_DISTANCE
    else:
        return SKY

    # A surface is brighter when it faces the light.
    brightness = AMBIENT
    facing = dot(normal, LIGHT)
    if facing > 0 and not in_shadow(point):
        brightness += (1 - AMBIENT) * facing

    return tuple(int((1 - fog) * brightness * c + fog * s) for c, s in zip(colour, SKY))


def render_row(y, width, height):
    """Return the packed colour of every pixel in row y."""
    row = np.zeros(width, dtype=np.int32)
    up = 0.45 - 1.2 * y / (height - 1)
    for x in range(width):
        right = -0.9 + 1.8 * x / (width - 1)
        r, g, b = trace(CAMERA, normalize((right, up, 1.5)))
        row[x] = r << 16 | g << 8 | b
    return row


def render_chunk(first, last, args):
    """Return rows first to last - 1. Same arguments as in parallel_dynamic.py."""
    return np.array([render_row(y, args.width, args.height) for y in range(first, last)],
                    dtype=np.int32)


def unpack(pixels):
    """Turn packed 0xRRGGBB integers into an RGB image."""
    return np.stack([pixels >> 16, pixels >> 8 & 255, pixels & 255],
                    axis=-1).astype(np.uint8)
