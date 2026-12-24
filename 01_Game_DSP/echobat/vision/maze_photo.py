"""Kruskal connectivity repair on photo-weighted candidate walls."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from scipy import ndimage

from ..maze import Maze, generate as old_generate, routes
from .evidence import photo_evidence
from .material import wall_materials

# Chosen by the development-only search in experiments/alignment.py.
WEIGHTS = (.8, .14, .08)
LEGACY_WEIGHTS = (1., .14, .32)


@dataclass(frozen=True)
class PhotoMaze(Maze):
    regions: np.ndarray
    reflectivity: np.ndarray
    pole: np.ndarray
    crystals: tuple
    quality: tuple
    paths: np.ndarray | None = None
    solid: np.ndarray | None = None


def candidate_edges(size):
    for y in range(1, size-1):
        for x in range(1, size-1):
            if y%2 != x%2:
                dy, dx = (0, 1) if y % 2 else (1, 0)
                yield (y, x), (y-dy, x-dx), (y+dy, x+dx)


def kruskal(probability, seed=711, loops=None):
    size = len(probability)
    if size < 5 or size % 2 != 1 or probability.shape != (size, size):
        raise ValueError("Maze size must be a square odd grid.")
    rng = np.random.default_rng(seed)
    rooms = [(y, x) for y in range(1, size-1, 2) for x in range(1, size-1, 2)]
    parents = {room: room for room in rooms}
    walls = np.ones((size, size), bool)
    walls[1:-1:2, 1:-1:2] = False

    def find(p):
        while p != parents[p]:
            parents[p] = parents[parents[p]]
            p = parents[p]
        return p

    ranked = sorted((probability[mid]+rng.uniform(0, .02), mid, a, b)
                    for mid, a, b in candidate_edges(size))
    leftovers = []
    for _, mid, a, b in ranked:
        root_a, root_b = find(a), find(b)
        if root_a == root_b:
            leftovers.append(mid)
        else:
            parents[root_b] = root_a
            walls[mid] = False
    loops = round(.06*len(rooms)) if loops is None else loops
    for mid in sorted(leftovers, key=lambda m: (probability[m], m))[:loops]:
        walls[mid] = False
    return walls


def picture_maze(image, size=21, seed=711, *, use_corners=True, weights=WEIGHTS,
                 fields=None):
    start_time = perf_counter()
    fields = photo_evidence(image, size) if fields is None else fields
    structure = fields.structure
    disabled = not use_corners or len(image.corners) < 4
    def prior(coefficients, edge, region, corner):
        return np.clip(coefficients[0]*edge + coefficients[1]*region +
                       (0 if disabled else coefficients[2]*corner), 0, 1)

    p = prior(weights, fields.edge, fields.region, fields.corner)
    weak = "Low structure" in fields.flags
    fallback = weak and not structure.metrics["structure_recovered"]
    paths = solid = None
    comparison = dict(geometry_source="fallback", legacy_cd=None, adaptive_cd=None)
    if fallback:
        walls = old_generate(image, size, seed).walls
    else:
        from .alignment import alignment, coverage_maze, distance_maps, edge_rasters, wall_rasters
        from .ribbons import fit, physical, project

        original = edge_rasters(image, size)
        reference = image
        contours = original
        if not original.any() and structure.metrics["structure_recovered"]:
            # No canonical CD exists. These edges are only for generation.
            reference = replace(image, edges=structure.edges, ix=structure.vertical.astype(float),
                                iy=(~structure.vertical).astype(float))
            contours = edge_rasters(reference, size)
        loops = round(.06*((size-1)//2)**2)
        dt = distance_maps(edge_rasters(reference, size, strong_only=False))

        def candidate(probability, junctions):
            base = kruskal(probability, seed, loops)
            if not contours.any():
                return base, None
            proposed = coverage_maze(probability, contours, dt, loops, seed)
            base = min((base, proposed), key=lambda grid: alignment(
                wall_rasters(grid), contours, dt)[0])
            return fit(base, probability, contours, dt, junctions=junctions)

        walls, paths = candidate(p, None if disabled else fields.corner)
        comparison["geometry_source"] = "adaptive"
        if original.any():
            # Compare both completed, playable geometries on the same unmodified
            # reference. Neither Random controls nor test thresholds enter here.
            legacy_p = prior(LEGACY_WEIGHTS, *fields.legacy)
            legacy = ((old_generate(image, size, seed).walls, None) if weak
                      else candidate(legacy_p, None))

            def cd(grid, route):
                mask = wall_rasters(grid) if route is None else project(grid, route)
                return alignment(mask, original, dt)[0]

            comparison.update(legacy_cd=cd(*legacy), adaptive_cd=cd(walls, paths))
            if comparison["legacy_cd"] < comparison["adaptive_cd"]:
                walls, paths = legacy
                p = legacy_p
                fallback = weak
                comparison["geometry_source"] = "legacy"
        if paths is not None:
            solid = physical(walls, paths)
    start = (1, 1)
    distances, _ = routes(walls, start)
    end = max((cell for cell in distances if cell[0] % 2 and cell[1] % 2),
              key=lambda cell: (distances[cell], cell))
    if len(distances) != (~walls).sum():
        raise RuntimeError("The maze contains an unreachable passage.")
    h, w = image.gray.shape
    crystals = []
    if not disabled and not fallback:
        for x, y in image.corners[:36]:
            row, col = y*size/h, x*size/w
            cell = min(distances, key=lambda point: (point[0]-row)**2+(point[1]-col)**2)
            if distances[cell] < 6 or cell == end:
                continue
            if all(abs(cell[0]-a)+abs(cell[1]-b) > 4 for a, b in crystals):
                crystals.append(cell)
            if len(crystals) == 4:
                break
    degree = ndimage.correlate((~walls).astype(np.int8),
                              np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]), mode="constant")
    rho, pole = wall_materials(image.gray, fields.labels, fields.regions)
    metrics = {"corners": len(image.corners), "wall_density": float(walls.mean()),
               "dead_ends": int(((degree == 1) & ~walls).sum()), "shortest_path": distances[end],
               "connectivity": 1., "loops": len(distances)-2*((size-1)//2)**2+1,
               "edge_pixels": int(image.edges.sum()), "edge_coverage": float(image.edges.mean()),
               "regions": int(np.unique(fields.labels).size), **structure.metrics, **comparison,
               "generation_ms": (perf_counter()-start_time)*1000}
    walls.flags.writeable = False
    return PhotoMaze(walls, start, end, fields.density, p, metrics, fallback,
                     fields.labels, rho, pole, tuple(crystals), fields.flags, paths, solid)
