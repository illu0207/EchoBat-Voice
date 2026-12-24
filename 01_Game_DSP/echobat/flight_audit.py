"""Paired evaluation of the same simulated echoes, never used by control logic."""
from math import sqrt
import numpy as np
from .metrics import image_metrics

LAYERS = ((False,False),(True,False),(True,True))


class FlightAudit:
    def __init__(self):
        self.scans = self.targets = self.blanks = self.adaptive = 0
        self.sums = np.zeros((2,6),float)
        self.shared = 0
        self.times = np.zeros(3)
        self.timed = 0

    def record(self, scan, reference):
        assert len(scan.raw)==len(scan.filtered)==len(reference)
        self.scans += 1
        self.adaptive += int(scan.adaptive)
        if scan.pipeline_ms is not None:
            self.times += scan.pipeline_ms
            self.timed += 1
        for ref,a,b in zip(reference,scan.raw,scan.filtered):
            hits = (a.first,b.first)
            if ref.distance is None:
                self.blanks += 1
                for i,h in enumerate(hits):
                    self.sums[i,3] += h is not None
                continue
            self.targets += 1
            paired = all(h is not None for h in hits)
            self.shared += int(paired)
            for i,h in enumerate(hits):
                if h is None:
                    continue
                delta = abs(h.distance-ref.distance)*100
                self.sums[i] += (1,delta,delta**2,0,delta**2 if paired else 0,delta<=5)

    def summary(self,maze,maps):
        region = np.logical_or.reduce([maps[k].observed for k in LAYERS])
        rows=[]
        for i,key in enumerate(LAYERS):
            layer=maps[key]
            n,total,sq,phantom,common,hits5=self.sums[int(key[0])]
            metrics=image_metrics(maze,layer.labels,layer.observed,evaluation_region=region)
            rows.append(dict(name=('baseline','audio','audio_image')[i],
                             returned=int(n),missed=self.targets-int(n),false_echoes=int(phantom),
                             mae_cm=float(total/n) if n else None,
                             rmse_cm=float(sqrt(sq/n)) if n else None,
                             paired_rmse_cm=float(sqrt(common/self.shared)) if self.shared else None,
                             within_5cm=int(hits5),
                             iou=metrics['iou'],precision=metrics['precision'],recall=metrics['recall'],
                             false_wall_pixels=metrics['false_positive_pixels'],
                             coverage=float(metrics['coverage']),
                             pipeline_ms=float(self.times[i]/self.timed) if self.timed else None))
        return dict(reference='simulated nearest wall',scans=self.scans,
                    adaptive_scans=self.adaptive,targets=self.targets,blanks=self.blanks,
                    paired=self.shared,region_pixels=int(region.sum()),rows=rows)

