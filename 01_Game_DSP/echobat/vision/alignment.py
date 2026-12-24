"""Direction-aware Chamfer and F-score with controlled maze baselines."""

import heapq

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

from ..maze import routes
from .maze_photo import candidate_edges

DETAIL = 6


def edge_rasters(image, size, *, strong_only=True):
    selected = image.edges
    if strong_only:
        labels, _ = ndimage.label(image.edges, np.ones((3, 3), bool))
        length = np.bincount(labels.ravel())
        length[0] = 0
        selected = length[labels] >= max(3., min(image.gray.shape)/size)
    vertical = abs(image.ix) > abs(image.iy)
    masks = np.zeros((2, size*DETAIL, size*DETAIL), bool)
    for index, orientation in enumerate((~vertical, vertical)):
        y, x = np.nonzero(selected & orientation)
        masks[index, y*size*DETAIL//image.gray.shape[0],
              x*size*DETAIL//image.gray.shape[1]] = True
    return masks


def wall_rasters(walls):
    masks = np.zeros((2, len(walls)*DETAIL, len(walls)*DETAIL), bool)
    for (y, x), _, _ in candidate_edges(len(walls)):
        if walls[y, x]:
            if y % 2:
                masks[1, y*DETAIL:(y+1)*DETAIL, x*DETAIL+DETAIL//2] = True
            else:
                masks[0, y*DETAIL+DETAIL//2, x*DETAIL:(x+1)*DETAIL] = True
    return masks


def distance_maps(mask, step=1/DETAIL):
    return np.array([ndimage.distance_transform_edt(~plane, sampling=step) if plane.any()
                     else np.full(plane.shape, max(plane.shape)*step) for plane in mask])


def alignment(walls, edges, edge_distance=None, *, step=1/DETAIL):
    wall_count, edge_count = walls.sum(), edges.sum()
    if not wall_count or not edge_count:
        return np.nan, np.nan, 0., 0.
    edge_distance = distance_maps(edges, step) if edge_distance is None else edge_distance
    w_to_e = edge_distance[walls]
    e_to_w = distance_maps(walls, step)[edges]
    precision, recall = float(np.mean(w_to_e <= .5)), float(np.mean(e_to_w <= .5))
    f1 = 2*precision*recall/max(1e-12, precision+recall)
    return float((w_to_e.mean()+e_to_w.mean())/2), f1, precision, recall


def lattice_lower_bound(edges, edge_distance, size, count):
    """Optimistic CD, letting recall use every possible wall centerline."""
    allowed = wall_rasters(np.ones((size, size), bool))
    costs = []
    for (y, x), _, _ in candidate_edges(size):
        y0, x0 = y*DETAIL, x*DETAIL
        line = (edge_distance[1, y0:y0+DETAIL, x0+DETAIL//2] if y % 2 else
                edge_distance[0, y0+DETAIL//2, x0:x0+DETAIL])
        costs.append(line.mean())
    wall_count = count//DETAIL
    wall_term = np.partition(costs, wall_count-1)[:wall_count].mean()
    edge_term = distance_maps(allowed)[edges].mean()
    return float((wall_term+edge_term)/2)


def coverage_maze(probability, edges, edge_distance, loops, seed):
    """Retain walls with new contour coverage while preserving open routes."""
    size = len(probability)
    cells = np.asarray([mid for mid, _, _ in candidate_edges(size)])
    axes = cells[:, 0] % 2
    walls = np.ones((size, size), bool)
    walls[1:-1:2, 1:-1:2] = False
    walls[tuple(cells.T)] = False
    rooms = ((size-1)//2)**2
    retain = len(cells)-(rooms-1+loops)
    open_count = rooms+len(cells)
    counts = edges.reshape(2, -1).sum(axis=1)
    cost = np.zeros(len(cells))
    fields = []
    for axis in range(2):
        ids = np.flatnonzero(axes == axis)
        y, x = (cells[ids]*DETAIL).T
        ey, ex = np.nonzero(edges[axis])
        if len(ey) > 1536:
            sample = np.linspace(0, len(ey)-1, 1536, dtype=int)
            ey, ex = ey[sample], ex[sample]
        if axis:
            across, along = x, y
            edge_across, edge_along = ex, ey
            center = edge_distance[axis, y[:, None]+np.arange(DETAIL), x[:, None]+DETAIL//2]
        else:
            across, along = y, x
            edge_across, edge_along = ey, ex
            center = edge_distance[axis, y[:, None]+DETAIL//2, x[:, None]+np.arange(DETAIL)]
        cost[ids] = center.mean(axis=1)
        lateral = (edge_across[None, :]-across[:, None]-DETAIL//2).astype(np.float32)
        longitudinal = edge_along[None, :]-along[:, None]
        longitudinal = np.maximum(0, np.maximum(-longitudinal, longitudinal-DETAIL+1)).astype(np.float32)
        dist = np.hypot(lateral, longitudinal)/DETAIL
        if len(ey):
            fields.append((ids, dist, np.full(len(ey), size, np.float32), counts[axis]/counts.sum()))
    available = np.ones(len(cells), bool)
    priors = probability[tuple(cells.T)]
    tie = np.random.default_rng(seed).uniform(0, .0001, len(cells))
    for _ in range(retain):
        score = (.70*priors-cost)/retain+tie
        for ids, dist, nearest, weight in fields:
            score[ids] += weight*np.maximum(nearest-dist, 0).mean(axis=1)
        for i in np.argsort(-score, kind="stable"):
            if not available[i]:
                continue
            available[i] = False
            point = tuple(cells[i])
            walls[point] = True
            if len(routes(walls, (1, 1))[0]) == open_count-1:
                open_count -= 1
                for ids, dist, nearest, _ in fields:
                    match = np.flatnonzero(ids == i)
                    if match.size:
                        np.minimum(nearest, dist[match[0]], out=nearest)
                break
            # A bridge remains a bridge as further connections are removed.
            walls[point] = False
        else:
            raise RuntimeError("Could not retain the requested wall count.")
    return walls


def random_prim(size, rng, loops):
    walls = np.ones((size, size), bool)
    walls[1:-1:2, 1:-1:2] = False
    cost = {mid: rng.random() for mid, _, _ in candidate_edges(size)}
    reached, queue = {(1, 1)}, []

    def enqueue(y, x):
        for dy, dx in ((0, 1), (1, 0), (-1, 0), (0, -1)):
            mid = y+dy, x+dx
            target = y+2*dy, x+2*dx
            if mid in cost and target not in reached:
                heapq.heappush(queue, (cost[mid], mid, target))

    enqueue(1, 1)
    while queue:
        _, mid, target = heapq.heappop(queue)
        if target not in reached:
            reached.add(target)
            walls[mid] = False
            enqueue(*target)
    for mid in sorted((m for m in cost if walls[m]), key=cost.get)[:loops]:
        walls[mid] = False
    return walls


def oracle(probability):
    walls = np.zeros(probability.shape, bool)
    cells = tuple(mid for mid, _, _ in candidate_edges(len(walls)))
    values = np.array([probability[mid] for mid in cells])
    threshold = threshold_otsu(values)
    for mid in cells:
        walls[mid] = probability[mid] > threshold
    return walls
