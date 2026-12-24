"""Corner/gradient-weighted grid carving and connectivity validation."""

import heapq
from collections import deque
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .imaging import HarrisImage

Cell = tuple[int, int]  # row, column
STEPS = ((0, 1), (1, 0), (0, -1), (-1, 0))


@dataclass(frozen=True)
class Maze:
    walls: np.ndarray
    start: Cell
    exit: Cell
    density: np.ndarray
    influence: np.ndarray
    metrics: dict
    fallback: bool

    @property
    def size(self):
        return self.walls.shape[0]


def routes(walls, start):
    """BFS distances and parent links over all reachable open cells."""
    size_y, size_x = walls.shape
    queue = deque([start])
    distance = {start: 0}
    parent = {start: None}
    while queue:
        y, x = point = queue.popleft()
        for dy, dx in STEPS:
            row, col = candidate = y + dy, x + dx
            if (0 <= row < size_y and 0 <= col < size_x
                    and not walls[row, col] and candidate not in distance):
                queue.append(candidate)
                parent[candidate] = point
                distance[candidate] = distance[point] + 1
    return distance, parent


def shortest_route(maze):
    _, parent = routes(maze.walls, maze.start)
    path = [maze.exit]
    while path[-1] != maze.start:
        path.append(parent[path[-1]])
    return path[::-1]


def corner_fields(image, size):
    h, w = image.gray.shape
    xy = image.corners * ((size - 3) / max(1, w - 1), (size - 3) / max(1, h - 1)) + 1
    xs, ys = np.rint(xy).astype(int).T
    count = np.zeros((size, size))
    strength = np.zeros_like(count)
    np.add.at(count, (ys, xs), 1)
    np.add.at(strength, (ys, xs), image.strengths)
    density = ndimage.gaussian_filter(count, size / 22)
    strength = ndimage.gaussian_filter(strength, .75)
    # Vertical intensity changes support horizontal walls and vice versa.
    density_hint = 1 - np.exp(-density * 6)
    strength_hint = 1 - np.exp(-strength * 10)
    axes = (np.linspace(0, h-1, size + 1), np.linspace(0, w-1, size + 1))
    gradients = []
    for gradient in (image.iy, image.ix):
        # Pool edge energy per maze cell rather than sampling narrow edges.
        integral = np.pad(np.abs(gradient), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        rows, cols = (a.astype(int) for a in axes)
        rows[-1], cols[-1] = h, w
        pooled = (integral[rows[1:, None], cols[None, 1:]]
                  - integral[rows[:-1, None], cols[None, 1:]]
                  - integral[rows[1:, None], cols[None, :-1]]
                  + integral[rows[:-1, None], cols[None, :-1]])
        area = np.maximum(1, np.diff(rows)[:, None] * np.diff(cols)[None, :])
        pooled = np.maximum(pooled / area, 0)
        gradients.append(np.clip(pooled / max(1e-6, pooled.max()), 0, 1))

    alignments = np.zeros((2, size, size))
    if len(xy) >= 2:
        labels, _ = ndimage.label(image.edges, np.ones((3, 3), dtype=bool))
        edge_distance, nearest = ndimage.distance_transform_edt(
            ~image.edges, return_indices=True)
        source_x, source_y = image.corners.T
        component = labels[nearest[0, source_y, source_x], nearest[1, source_y, source_x]]
        component = np.where(edge_distance[source_y, source_x] <= 4.5, component, 0)
        for first, second in sorted(cKDTree(xy).query_pairs(4.5)):
            if component[first] == 0 or component[first] != component[second]:
                continue
            a, b = xy[first], xy[second]
            dx, dy = np.abs(b - a)
            orientation = int(dy > dx)
            if max(dx, dy) < 1 or min(dx, dy) > 0.4 * max(dx, dy):
                continue
            cells = np.rint(np.linspace(a, b, int(max(dx, dy)*3)+2)).astype(int)
            x, y = cells.T
            evidence = gradients[orientation][y, x]
            if evidence.mean() >= .11:
                weight = np.sqrt(image.strengths[first] * image.strengths[second])
                np.maximum.at(alignments[orientation], (y, x), weight * evidence)
    # Pool thin contours into the binary grid as well. Direction comes from the gradient.
    edge_y, edge_x = np.nonzero(image.edges)
    edge_cols = np.minimum(size-1, edge_x * size // w)
    edge_rows = np.minimum(size-1, edge_y * size // h)
    contour = np.zeros_like(count)
    np.add.at(contour, (edge_rows, edge_cols), 1)
    contour = 1 - np.exp(-contour / max(1, min(h, w) / size))
    return density, density_hint, strength_hint, gradients, alignments, contour


def generate(image: HarrisImage, size=21, seed=711, *, use_corners=True) -> Maze:
    if not 11 <= size <= 51 or size % 2 != 1:
        raise ValueError("Maze size must be odd and between 11 and 51.")
    started = perf_counter()
    density, concentration, strength, edges, pairs, contour = corner_fields(image, size)
    fallback = len(image.corners) < 4
    rng = np.random.default_rng(seed)
    walls = np.ones((size, size), dtype=bool)
    walls[1:-1:2, 1:-1:2] = False
    edge_cost = {}
    influence = np.zeros_like(density)
    for y in range(1, size - 1, 2):
        for x in range(1, size - 1, 2):
            for dy, dx in ((0, 2), (2, 0)):
                ny, nx = y + dy, x + dx
                if max(ny, nx) >= size - 1:
                    continue
                cy, cx = y + dy // 2, x + dx // 2
                # A horizontal passage removes a vertical wall.
                orientation = int(dx != 0)
                corner_weight = (1.7 * concentration[cy, cx] + .9 * strength[cy, cx]
                                 + 1.5 * pairs[orientation, cy, cx]) if use_corners else 0
                protection = (.9 * edges[orientation][cy, cx] + 1.05 * contour[cy, cx]
                              + corner_weight) if not fallback else 0
                influence[cy, cx] = protection
                edge_cost[cy, cx] = rng.uniform(0, 1.25) + protection

    start = (1, 1)
    visited = {start}
    frontier = []

    def push_frontier(y, x):
        for dy, dx in STEPS:
            cy, cx = y + dy, x + dx
            target = y + 2*dy, x + 2*dx
            if (cy, cx) in edge_cost and target not in visited:
                heapq.heappush(frontier, (edge_cost[cy, cx], (cy, cx), target))

    push_frontier(*start)
    while frontier:
        _, midpoint, target = heapq.heappop(frontier)
        if target in visited:
            continue
        visited.add(target)
        walls[midpoint] = False
        push_frontier(*target)

    # Sparse images permit more shortcuts in weakly protected areas.
    if not fallback:
        loop_fraction = np.clip(.105 - .48 * (concentration.mean() if use_corners else 0),
                                .015, .105)
        count = round(len(visited) * loop_fraction)
        closed = sorted((cell for cell in edge_cost if walls[cell]),
                        key=edge_cost.__getitem__)
        for cell in closed[:count]:
            walls[cell] = False

    distance, _ = routes(walls, start)
    goal = max(visited, key=lambda cell: (distance[cell], cell))
    accessible = int(np.count_nonzero(~walls))
    if len(distance) != accessible or start == goal:
        raise RuntimeError("Maze connectivity check failed.")
    degree = ndimage.correlate((~walls).astype(np.uint8),
                               np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]),
                               mode="constant", cval=0)
    metrics = {
        "corners": len(image.corners), "wall_density": float(walls.mean()),
        "dead_ends": int(np.count_nonzero((degree == 1) & ~walls)),
        "shortest_path": distance[goal], "connectivity": len(distance) / accessible,
        "loops": accessible - (2 * len(visited) - 1),
        "edge_pixels": int(image.edges.sum()),
        "edge_coverage": float(image.edges.mean()),
        "generation_ms": (perf_counter() - started) * 1000,
    }
    walls.flags.writeable = False
    return Maze(walls, start, goal, density, influence, metrics, fallback)
