"""Continuous rectilinear barriers between solid posts, sampled at 1/6 cell."""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy import ndimage

from .alignment import DETAIL
from .maze_photo import candidate_edges

R = 10
W = 8 + R * 2


@lru_cache(None)
def library():
    # Canonical horizontal crossing. Both ends touch their respective posts.
    # Only the middle run can extend one sample into a room.
    paths = []
    for u, v, w in product(range(-3, 3), range(-4, 4), range(-3, 3)):
        for a, b in ((-2, 1), (-1, 2), (-1, 1), (-2, 2), (-2, 0), (0, 2)):
            points = []
            for x in range(-3, 3):
                y = u if x < a else v if x < b else w
                points.append((0, y, x))
            for x, p, q in [(a, u, v), (b, v, w)]:
                if p != q:
                    points.extend((1, k, x) for k in range(min(p, q), max(p, q) + 1))
            paths.append(tuple(sorted(set(points))))
    paths = list(dict.fromkeys(paths))
    masks = np.zeros((len(paths), 2, 8, 8), bool)
    for j, points in enumerate(paths):
        d, y, x = np.asarray(points).T
        masks[j, d, y + 4, x + 4] = True
    masks.flags.writeable = False
    return masks


@lru_cache(None)
def anchors(size):
    points = np.asarray([p for p, _, _ in candidate_edges(size)])
    points.flags.writeable = False
    return points


def project(walls, paths):
    n = len(walls) * DETAIL
    out = np.zeros((2, n, n), bool)
    for (y, x), idx in zip(anchors(len(walls)), paths):
        if idx < 0:
            continue
        patch = library()[idx]
        i, j = y * DETAIL - 1, x * DETAIL - 1
        out[:, i : i + 8, j : j + 8] |= patch[::-1].transpose(0, 2, 1) if y % 2 else patch
    return out


def shuffled(walls, paths, rng):
    ids = anchors(len(walls))
    order = np.full(len(ids), -1, int)
    chosen = paths[paths >= 0]
    if len(chosen) != np.count_nonzero(walls[tuple(ids.T)]):
        raise ValueError("Shape-matched Prim needs the same number of barriers.")
    order[walls[tuple(ids.T)]] = rng.permutation(chosen)
    return project(walls, order)


@lru_cache(None)
def local_distances():
    masks = library()
    dist = np.full((len(masks), 2, W, W), W, np.float32)
    for i, mask in enumerate(masks):
        for d in range(2):
            if mask[d].any():
                dist[i, d] = ndimage.distance_transform_edt(~np.pad(mask[d], R))
    return dist.reshape(len(masks), -1)


def patches(data, cells, radius):
    width = 8 + 2 * radius
    y, x = cells.T * DETAIL - 1
    a = np.pad(data, ((0, 0), (radius, radius), (radius, radius)))
    out = (
        a[:, y[:, None, None] + np.arange(width)[:, None], x[:, None, None] + np.arange(width)]
        .transpose(1, 0, 2, 3)
        .copy()
    )
    vertical = cells[:, 0] % 2 == 1
    out[vertical] = out[vertical, ::-1].transpose(0, 1, 3, 2)
    return out.reshape(len(cells), -1)


def fit(base, probability, edges, dt, penalty=0.18, *, junctions=None):
    """Jointly refine the occupied links and their connected profiles.

    Optimize a local approximation of the bidirectional Chamfer loss.
    A per-step penalty discourages winding paths across texture. Every
    topology change preserves passage count and is checked for connectivity.
    """
    cells = anchors(len(base))
    active = base[tuple(cells.T)].copy()
    priors = probability[tuple(cells.T)]
    # A bend near a coherent Harris junction has more visual support
    # than one across isolated texture. Keep the legacy penalty elsewhere.
    regularizer = np.full(len(cells), penalty, np.float32)
    if junctions is not None:
        support = junctions[tuple(cells.T)]
        regularizer *= 1 - .5 * support
        # Keep links at protected corners during topology swaps as well.
        priors = priors + support
    count = int(active.sum())
    if not count or not edges.any():
        return base, None
    samples = library().reshape(len(library()), -1).astype(np.float32)
    lengths = samples.sum(1)
    costs = patches(dt, cells, 0).astype(np.float32) @ samples.T
    dist = local_distances()
    ids = np.zeros(edges.shape, int)
    n = int(edges.sum())
    ids[edges] = np.arange(n) + 1
    windows = patches(ids, cells, R)
    benefit = (windows > 0).astype(np.float32) @ np.maximum(0, R - dist).T / (DETAIL * n)
    # Diverse shapes under different local tradeoffs, followed by joint search.
    shortlist = []
    for q in (0.0, 0.35, 1.0, 2.0, 4.0):
        loss = (costs + regularizer[:, None] * lengths) / (count * 14) - q * benefit
        shortlist.append(np.argpartition(loss, 8, axis=1)[:, :8])
    choices = np.hstack(shortlist)
    selected = [np.unique(row) for row in choices]
    paths = np.where(active, choices[:, 16], -1)
    locations = [np.flatnonzero(r) for r in windows]
    tables = [dist[pool[:, None], pos] for pool, pos in zip(selected, locations)]
    indices = [a[b] - 1 for a, b in zip(windows, locations)]
    rng = np.random.default_rng(12)
    grid = base.copy()

    # Each contour pixel needs only the nearby anchors, including the
    # runner-up when the best wall changes. Maintain a sparse distance table.
    cover = np.zeros(n, int)
    for loc in indices:
        cover[loc] += 1
    nearest = np.full((n, max(1, cover.max())), R + 2, np.float32)
    slots = []
    cover[:] = 0
    for i, loc in enumerate(indices):
        slots.append((loc, cover[loc]))
        cover[loc] += 1
        if active[i]:
            nearest[slots[i]] = dist[paths[i], locations[i]]
    total = lengths[paths[active]].sum()
    expense = costs[active, paths[active]].sum()

    def choice(i):
        ids = selected[i]
        gain = np.maximum(nearest[indices[i]].min(1) - tables[i], 0).sum(1) / (DETAIL * n)
        new_cost = (expense + costs[i, ids]) / (total + lengths[ids])
        values = gain - (new_cost - expense / total) - regularizer[i] * lengths[ids] / (14 * count)
        best = values.argmax()
        return ids[best], values[best] + 0.045 * priors[i] / count

    def install(i, k):
        nonlocal total, expense
        paths[i] = k
        active[i] = grid[tuple(cells[i])] = True
        nearest[slots[i]] = dist[k, locations[i]]
        total += lengths[k]
        expense += costs[i, k]

    def remove(i):
        nonlocal total, expense
        k = paths[i]
        paths[i] = -1
        active[i] = grid[tuple(cells[i])] = False
        nearest[slots[i]] = R + 2
        total -= lengths[k]
        expense -= costs[i, k]

    if count == 1:
        return base, paths
    # Refit all shapes, then allow swaps only in the first four sweeps.
    # Each candidate pair opens one old barrier before trying a new one.
    for epoch in range(6):
        losses = np.full(len(cells), np.inf)
        for i in rng.permutation(np.flatnonzero(active)):
            remove(i)
            k, losses[i] = choice(i)
            install(i, k)
        if epoch >= 4:
            continue
        gains = np.full(len(cells), -np.inf)
        for i in np.flatnonzero(~active):
            gains[i] = choice(i)[1]
        order = np.argsort(-gains)
        for i in np.argsort(losses)[: max(4, count // 3)]:
            if losses[i] >= np.max(gains):
                break
            remove(i)
            k, current = choice(i)
            dest = i
            for j in order:
                if gains[j] <= losses[i] and gains[j] != -np.inf:
                    break
                if gains[j] == -np.inf:
                    continue
                new, gain = choice(j)
                if gain <= current:
                    continue
                pt = tuple(cells[j])
                grid[pt] = True
                ok = ndimage.label(~grid)[1] == 1
                grid[pt] = False
                if ok:
                    dest, k = j, new
                    gains[j] = -np.inf
                    break
            install(dest, k)
    paths.flags.writeable = False
    return grid, paths


def physical(walls, paths):
    posts = walls.copy()
    posts[tuple(anchors(len(walls)).T)] = False
    solid = np.repeat(np.repeat(posts, DETAIL, 0), DETAIL, 1)
    solid |= project(walls, paths).any(axis=0)
    # A bent wall may enclose a sliver next to a post. Such a cavity
    # cannot admit the bat. Keep only the spawn-connected air volume.
    air, _ = ndimage.label(~solid)
    spawn = DETAIL + DETAIL // 2
    solid |= air != air[spawn, spawn]
    solid.flags.writeable = False
    return solid
