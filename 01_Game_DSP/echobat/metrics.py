"""Independent module for comparisons to simulator or maze ground truth."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import occupancy


def image_metrics(walls, labels, observed, elapsed_ms=0, *, evaluation_region=None):
    truth = occupancy(walls)
    wall = labels == 1
    region = observed if evaluation_region is None else evaluation_region
    tp = int(np.count_nonzero(region & truth & wall))
    fp = int(np.count_nonzero(region & ~truth & wall))
    fn = int(np.count_nonzero(region & truth & ~wall))
    return {
        "iou": tp/(tp+fp+fn) if tp+fp+fn else None,
        "precision": tp/(tp+fp) if tp+fp else None,
        "recall": tp/(tp+fn) if tp+fn else None,
        "f1": 2*tp/(2*tp+fp+fn) if tp+fp+fn else None,
        "false_positive_pixels": fp, "false_negative_pixels": fn,
        "false_free_pixels": int(np.count_nonzero(region & truth & (labels == 0))),
        "coverage": np.count_nonzero(observed) / truth.size,
        "evaluation_region_coverage": np.count_nonzero(region) / truth.size,
        "reconstruction_ms": elapsed_ms,
    }


def match_distances(actual, detections, tolerance=.12):
    """Assign at most one estimate per target and prefer valid small errors."""
    estimates = np.asarray([item.distance for item in detections])
    if not actual or not len(estimates):
        return {}
    differences = np.abs(np.asarray(actual)[:, None] - estimates[None, :])
    cost = np.where(differences <= tolerance, differences, 1000 + differences)
    rows, cols = linear_sum_assignment(cost)
    return {int(row): int(col) for row, col in zip(rows, cols)
            if differences[row, col] <= tolerance}


class AudioMetrics:
    def __init__(self):
        self.errors = []
        self.measurements = []
        self.timing = []
        self.targets = self.blanks = self.false_blanks = self.extra_detections = 0

    def add(self, capture, analysis):
        true = capture.distances
        hits = analysis.detections
        matched = match_distances(true, hits)
        self.errors.extend(abs(true[i] - hits[j].distance) for i, j in matched.items())
        self.targets += len(true)
        self.blanks += not true
        self.false_blanks += not true and bool(hits)
        self.extra_detections += len(hits) - len(matched)
        self.timing.append(analysis.processing_ms)
        if capture.snr_db is not None:
            self.measurements.append(capture.snr_db)

    def summary(self):
        errors = np.array(self.errors)
        return {
            "targets": self.targets, "blanks": self.blanks, "matched": len(errors),
            "mae_m": float(errors.mean()) if len(errors) else None,
            "rmse_m": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
            "max_error_m": float(errors.max()) if len(errors) else None,
            "detection_rate": len(errors)/self.targets if self.targets else None,
            "false_positive_rate": self.false_blanks/self.blanks if self.blanks else None,
            "unmatched_detections": self.extra_detections,
            "measured_snr_db": float(np.mean(self.measurements)) if self.measurements else None,
            "processing_ms": float(np.mean(self.timing)) if self.timing else None,
        }
