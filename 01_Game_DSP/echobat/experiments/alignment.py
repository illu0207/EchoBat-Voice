"""Develop weights on three graphics and evaluate the fixed photo benchmark."""

from io import BytesIO
from itertools import product

import numpy as np
from PIL import Image
from scipy.spatial import distance
from scipy.stats import wilcoxon
from skimage.transform import rotate

from ..imaging import SAMPLES, load_rgb, sample_image
from ..imaging import harris as old_harris
from ..maze import generate as old_maze
from ..vision.alignment import (
    alignment,
    distance_maps,
    edge_rasters,
    lattice_lower_bound,
    oracle,
    random_prim,
    wall_rasters,
)
from ..vision.evidence import photo_evidence
from ..vision.harris import harris
from ..vision.maze_photo import kruskal, picture_maze
from ..vision.ribbons import project, shuffled


def fit_weights(images, size=21):
    trained = []
    for _, rgb in images:
        features = harris(rgb)
        edges = edge_rasters(features, size)
        trained.append(
            (
                photo_evidence(features, size),
                edges,
                distance_maps(edge_rasters(features, size, strong_only=False)),
            )
        )
    rows = []
    options = sorted(set(product((0.45, 0.6, 0.8, 1.0), (0.14, 0.25, 0.4), (0.08, 0.2, 0.32))))
    for edge, region, corner in options:
        scores = []
        for features, pixels, transform in trained:
            p = np.clip(
                edge * features.edge + region * features.region + corner * features.corner, 0, 1
            )
            scores.append(alignment(wall_rasters(kruskal(p)), pixels, transform)[0])
        rows.append(
            {
                "edge": edge,
                "region": region,
                "corner": corner,
                "development_mean_cd": float(np.nanmean(scores)),
            }
        )
    best = min(rows, key=lambda row: row["development_mean_cd"])
    return (best["edge"], best["region"], best["corner"]), rows


def match_fraction(before, after):
    count = min(len(before), len(after))
    if count == 0:
        return np.nan
    matrix = distance.cdist(before, after)
    yy, xx = np.nonzero(matrix <= 3.0)
    used_y, used_x = set(), set()
    for i in np.argsort(matrix[yy, xx]):
        a, b = yy[i], xx[i]
        if a not in used_y and b not in used_x:
            used_y.add(a)
            used_x.add(b)
    return len(used_y) / count


def transforms(rgb, rng):
    h, w = rgb.shape[:2]
    yield "rotate 90", np.rot90(rgb), lambda p: np.column_stack((w - 1 - p[:, 1], p[:, 0]))
    theta = np.deg2rad(15)
    center = np.array([(w - 1) / 2, (h - 1) / 2])
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    turned = rotate(rgb, 15, preserve_range=True, mode="reflect").astype(np.uint8)
    yield "rotate 15", turned, lambda p: (p - center) @ rotation.T + center
    for factor in (0.5, 0.75):
        dimensions = (round(w * factor), round(h * factor))
        resized = np.asarray(Image.fromarray(rgb).resize(dimensions, Image.Resampling.BILINEAR))
        yield (
            f"scale {factor}",
            resized,
            lambda p, dims=dimensions: (p + 0.5) * np.array([w / dims[0], h / dims[1]]) - 0.5,
        )
    yield "half brightness", (rgb // 2), lambda p: p
    noise = np.clip(rgb + rng.normal(0, 8, rgb.shape), 0, 255).astype(np.uint8)
    yield "gaussian σ8", noise, lambda p: p
    j = BytesIO()
    Image.fromarray(rgb).save(j, "JPEG", quality=50)
    j.seek(0)
    yield "JPEG q50", np.asarray(Image.open(j).convert("RGB")), lambda p: p


def strokes(maze):
    return wall_rasters(maze.walls) if maze.paths is None else project(maze.walls, maze.paths)


def control(walls, maze, rng):
    if maze.paths is None:
        return wall_rasters(walls)
    return shuffled(walls, maze.paths, rng)


def run(cfg, rng):
    size = 21
    photos = [(p.stem, load_rgb(p)) for p in sorted((cfg.root / "assets/photos").glob("*.jpg"))]
    development = [(name, sample_image(name)) for name in SAMPLES]
    weights, grid = fit_weights(development, size)
    prepared = [(name, rgb, harris(rgb)) for name, rgb in photos]
    features = [
        (name, rgb, image, picture_maze(image, size, weights=weights), edge_rasters(image, size))
        for name, rgb, image in prepared
    ]
    rows, comparators, repetition, draws = [], [], [], []
    for i, (name, rgb, image, maze, edges) in enumerate(features):
        dt = distance_maps(edge_rasters(image, size, strong_only=False))
        ours = strokes(maze)
        foreign = features[(i + 1) % len(features)][3]
        # Leave the original seeded Prim stream and all subsequent transforms unchanged.
        shuffle_rng = np.random.default_rng([20261213, i])
        cd, f1, precision, recall = alignment(ours, edges, dt)
        raw = []
        for trial in range(12 if cfg.quick else 200):
            grid_random = random_prim(size, rng, maze.metrics["loops"])
            straight = alignment(wall_rasters(grid_random), edges, dt)
            same = alignment(control(grid_random, maze, shuffle_rng), edges, dt)
            other = alignment(control(grid_random, foreign, shuffle_rng), edges, dt)
            raw.append((*straight[:2], *same[:2], *other[:2]))
            draws.append(
                {
                    "image": name,
                    "trial": trial,
                    "random_cd": straight[0],
                    "random_f1": straight[1],
                    "matched_cd": same[0],
                    "matched_f1": same[1],
                    "foreign_matched_cd": other[0],
                }
            )
        null = np.asarray(raw)
        if not np.isfinite(cd):
            raise ValueError(f"No scoreable contours for {name}")
        old = alignment(wall_rasters(old_maze(old_harris(rgb), size).walls), edges, dt)
        previous = alignment(wall_rasters(kruskal(maze.influence)), edges, dt)
        wrong = alignment(strokes(foreign), edges, dt)
        maximum = alignment(wall_rasters(oracle(maze.influence)), edges, dt)
        median = float(np.nanmedian(null[:, 0]))
        shape_median = float(np.median(null[:, 2]))
        foreign_median = float(np.median(null[:, 4]))
        straight_points = int(wall_rasters(maze.walls).sum())
        lower = lattice_lower_bound(edges, dt, size, straight_points)
        rows.append(
            {
                "image": name,
                "cd": cd,
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "random_median_cd": median,
                "cd_ratio": cd / max(1e-12, median),
                "lattice_cd_lower_bound": lower,
                "lattice_ratio_lower_bound": lower / median,
                "previous_cd": previous[0],
                "previous_cd_ratio": previous[0] / median,
                "wrong_photo_cd": wrong[0],
                "wrong_source": features[(i + 1) % len(features)][0],
                "matched_median_cd": shape_median,
                "matched_cd_ratio": cd / shape_median,
                "matched_f1_p99": float(np.percentile(null[:, 3], 99)),
                "wrong_matched_median_cd": foreign_median,
                "straight_samples": straight_points,
                "directional_samples": int(ours.sum()),
                "barrier_pixels": int(ours.any(axis=0).sum()),
                "wall_count": int((maze.paths >= 0).sum()) if maze.paths is not None else None,
                "random_cd_pct": float(np.mean(null[:, 0] <= cd)),
                "effect_z": float((np.nanmean(null[:, 0]) - cd) / max(1e-12, np.nanstd(null[:, 0]))),
                "random_f1_p99": float(np.nanpercentile(null[:, 1], 99)),
                "quality": ", ".join(maze.quality),
                **maze.metrics,
            }
        )
        results = [("Photo", cd, f1), ("Random", median, float(np.nanmedian(null[:, 1])))]
        results.append(("Matched shapes", shape_median, float(np.median(null[:, 3]))))
        results += [
            (label, value[0], value[1])
            for label, value in (
                ("Previous Photo", previous),
                ("Old", old),
                ("Wrong-photo", wrong),
                ("Oracle", maximum),
            )
        ]
        comparators += [{"image": name, "baseline": label, "cd": d, "f1": s} for label, d, s in results]
        if not cfg.quick or i < 3:
            for transformed, changed, invert in transforms(rgb, rng):
                for method, detect in (("Multiscale", harris), ("Old", old_harris)):
                    reference = image if method == "Multiscale" else detect(rgb)
                    rate = match_fraction(reference.corners, invert(detect(changed).corners))
                    repetition.append(
                        {
                            "image": name,
                            "transform": transformed,
                            "method": method,
                            "repeatability": rate,
                        }
                    )
    stats = []
    if rows:
        statistic = wilcoxon(
            [x["cd"] for x in rows], [x["random_median_cd"] for x in rows], alternative="less"
        )
        stats = [
            {
                "test": "Wilcoxon paired Photo < Random",
                "n": len(rows),
                "statistic": float(statistic.statistic),
                "p": float(statistic.pvalue),
            }
        ]
        wrong_result = wilcoxon(
            [x["wrong_photo_cd"] for x in rows], [x["random_median_cd"] for x in rows]
        )
        stats.append(
            {
                "test": "Wilcoxon paired Wrong-photo vs Random",
                "n": len(rows),
                "statistic": float(wrong_result.statistic),
                "p": float(wrong_result.pvalue),
            }
        )
        for name, target, ref, alt in (
            ("Photo < matched Prim", "cd", "matched_median_cd", "less"),
            ("Wrong-photo vs matched Prim", "wrong_photo_cd", "wrong_matched_median_cd", "two-sided"),
            ("Photo < Wrong-photo", "cd", "wrong_photo_cd", "less"),
        ):
            result = wilcoxon([x[target] for x in rows], [x[ref] for x in rows], alternative=alt)
            stats.append(
                {
                    "test": name,
                    "n": len(rows),
                    "statistic": float(result.statistic),
                    "p": float(result.pvalue),
                }
            )
    return {
        "alignment_random_draws": draws,
        "alignment": rows,
        "alignment_baselines": comparators,
        "weights_devset": grid,
        "harris_repeatability": repetition,
        "alignment_stats": stats,
    }
