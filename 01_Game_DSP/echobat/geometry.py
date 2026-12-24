"""Physical obstacles and their projection onto the logical sonar map."""

from math import gcd

from .config import MAP_RESOLUTION


def obstacles(maze):
    """Return the exact physical raster and its samples per logical cell."""
    solid = getattr(maze, "solid", None)
    if solid is None:
        return getattr(maze, "walls", maze), 1
    rows, cols = maze.walls.shape
    scale = solid.shape[0] // rows
    if scale < 1 or solid.shape != (rows * scale, cols * scale):
        raise ValueError("The physical maze must evenly subdivide logical cells.")
    return solid, scale


def occupancy(maze, resolution=MAP_RESOLUTION):
    """Mark every map pixel with positive area of overlap with a barrier.

    Nearest-neighbour sampling could discard a complete thin wall. Rasterize
    onto the least common grid first, then pool each map pixel exactly.
    """
    solid, scale = obstacles(maze)
    common = gcd(scale, resolution)
    expand, pool = resolution // common, scale // common
    if expand > 1:
        solid = solid.repeat(expand, axis=0).repeat(expand, axis=1)
    if pool == 1:
        return solid
    rows, cols = solid.shape
    return solid.reshape(rows // pool, pool, cols // pool, pool).any(axis=(1, 3))

