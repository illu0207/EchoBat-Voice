"""One command runs independent seeded jobs, writes evidence and rebuilds figures."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from dataclasses import dataclass
import csv
from hashlib import sha256
from importlib import import_module, metadata
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

from ..resources import ROOT, user_data

JOBS = {"detection": "detection", "alignment": "alignment", "acoustics": "validation",
        "latency": "benchmark"}
SEED = 20261205


@dataclass(frozen=True)
class Config:
    root: Path
    quick: bool


def run_job(name, cfg, seed):
    started = perf_counter()
    module = import_module(f"echobat.experiments.{JOBS[name]}")
    return name, module.run(cfg, np.random.default_rng(seed)), perf_counter()-started


def export(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        if rows:
            keys = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(stream, keys)
            writer.writeheader()
            writer.writerows(rows)


def summarize(results, manifest):
    descriptions = [
        "# EchoBat research run", "",
        f"Configuration: {'quick' if manifest['quick'] else 'full'} · seed {manifest['seed']}.",
        "The manifest records the runtime and completed stages. CSV files contain the measured rows.", "",
    ]
    if results.get("alignment"):
        rows = results["alignment"]
        tested = [row for row in rows if row["cd_ratio"] <= .5]
        stats = results["alignment_stats"][0]
        descriptions += ["## Photo alignment", "",
                         f"**{len(rows)} original benchmark photographs**. {len(tested)} met the individual "
                         f"CD ≤ 0.5× Random target. Paired one-sided Wilcoxon p = {stats['p']:.4g}.",
                         f"Median CD ratio on the same photos and scoring: "
                         f"{np.median([r['previous_cd_ratio'] for r in rows]):.1%} for the prior Kruskal maze "
                         f"and {np.median([r['cd_ratio'] for r in rows]):.1%} for the routed walls.",
                         f"F-score exceeds the Random 99th percentile on "
                         f"{sum(r['f1'] > r['random_f1_p99'] for r in rows)}/{len(rows)} photos. "
                         f"Wrong-photo vs Random Wilcoxon p = {results['alignment_stats'][1]['p']:.4g}.",
                         "Wall-to-edge distance uses all direction-matched Canny pixels. "
                         "Edge-to-wall distance uses the long contours only.",
                         "Weights were searched only on the three geometric development images.",
                         "The original ten photos were evaluated in prior versions. They are a regression "
                         "benchmark. Their 200 Prim draws have straight walls. The game now uses connected "
                         "rectilinear paths between posts. The following extra controls permute the actual "
                         "profiles on the same Prim draws, including the foreign profiles for Wrong-photo.",
                         f"Matched-shape CD target: {sum(r['matched_cd_ratio'] <= .5 for r in rows)}/{len(rows)}. "
                         f"Median ratio {np.median([r['matched_cd_ratio'] for r in rows]):.1%}. "
                         f"Matched-shape F1 above p99: {sum(r['f1']>r['matched_f1_p99'] for r in rows)}/{len(rows)}.",
                         f"Photo vs matched Prim p = {results['alignment_stats'][2]['p']:.4g}. "
                         f"Wrong-photo vs matched Prim p = {results['alignment_stats'][3]['p']:.4g}. "
                         f"Photo vs Wrong-photo p = {results['alignment_stats'][4]['p']:.4g}.",
                         "The Oracle and the bound refer to the original straight lattice only.", ""]
        blocked = [r for r in rows if r["lattice_ratio_lower_bound"] > .5]
        if blocked:
            bounds = ", ".join(f"{r['image']} ({r['lattice_ratio_lower_bound']:.1%})"
                               for r in blocked)
            descriptions += [f"Even an optimistic lower bound exceeds 50% on this 21×21 lattice "
                             f"for {bounds}. This bound drops connectivity and lets the two Chamfer "
                             "terms use different, independently optimal wall sets.", ""]
    if results.get("detection"):
        rows = results["pfa"]
        actual = [r for r in rows if r["model"] != "ideal iid cells"]
        descriptions += ["## Detection", "",
                         f"{len(results['detection'])} operating points. The fixed model "
                         f"used {results['detection'][0]['trials']} signal cases per condition.",
                         f"Empirical matched-filter false-alarm rates span "
                         f"{min(r['observed'] for r in actual):.2%}–"
                         f"{max(r['observed'] for r in actual):.2%} in the selected noise-only cases.",
                         "The nominal CA-CFAR target is reported separately from measured operating points.",
                         "The CRLB models known-waveform timing in the high-energy region.", ""]
    if results.get("real_rir"):
        useful = [r for r in results["real_rir"] if r["whitened"] and not r["control"]
                  and r["sound"] in ("Clap", "Tongue click")]
        matched = [r["error_m"] for r in useful if r["accepted"] and abs(r["error_m"]) <= .05]
        valid = [r["error_m"] for r in useful if r["accepted"]]
        rmse = np.sqrt(np.mean(np.square(valid))) if valid else np.nan
        controls = [r for r in results["real_rir"] if r["whitened"] and r["control"]]
        prior = [r["previous_error_m"] for r in useful if r["previous_error_m"] is not None]
        prior_rmse = np.sqrt(np.mean(np.square(prior))) if prior else np.nan
        descriptions += ["## Original acoustic benchmark (development data)", "",
                         f"Public dEchorate short-sound cases within 5 cm: "
                         f"{len(matched)}/{len(useful)}. RMSE across all accepted estimates: "
                         f"{rmse*100:.2f} cm.",
                         f"Unwhitened comparison on the same waveforms: "
                         f"{sum(abs(error) <= .05 for error in prior)}/{len(useful)} within 5 cm and "
                         f"{prior_rmse*100:.2f} cm RMSE.",
                         f"Returned a distance in {len(valid)}/{len(useful)} short-sound trials. "
                         "Targets are at least 90% detection and at most 5 cm RMSE.",
                         f"Direct-only false alarms: {sum(r['accepted'] for r in controls)}/{len(controls)}.",
                         f"Independent pyroomacoustics runs: {len(results['pyroom_validation'])}.",
                         "Measured channels use the direct-reference inverse filter and a local "
                         "adaptive threshold plus a sparse fit. The historical benchmark uses annotations "
                         "to align the direct path and scale the rain. Its 68-sample reference tail "
                         "is unchanged for comparability. See results/holdout/scores.csv for the "
                         "separate automatic holdout, which estimates its own time zero.",
                         "Distances from dEchorate are half-excess paths relative to the annotated direct path.",
                         "The first-echo amplitude fit is a calibration diagnostic.",
                         ""]
        if useful and controls:
            false = sum(r["accepted"] for r in controls)
            descriptions += ["| Acoustic benchmark | Result | Acceptance threshold |",
                             "| --- | ---: | ---: |",
                             f"| Valid first arrivals within ±5 cm | {len(matched)/len(useful):.1%} | ≥90% |",
                             f"| RMSE over returned distances | {rmse*100:.2f} cm | ≤5 cm |",
                             f"| Direct-only false alarms | {false/len(controls):.1%} | ≤5% |", ""]
            descriptions += ["| Source | Returned | Within ±5 cm | RMSE |",
                             "| --- | ---: | ---: | ---: |"]
            for sound in ("Clap", "Tongue click"):
                selected = [r for r in useful if r["sound"] == sound]
                errors = [r["error_m"] for r in selected if r["accepted"]]
                near = sum(abs(error) <= .05 for error in errors)
                rms = np.sqrt(np.mean(np.square(errors))) if errors else np.nan
                descriptions.append(f"| {sound} | {len(errors)}/{len(selected)} | "
                                    f"{near}/{len(selected)} | {100*rms:.2f} cm |")
            descriptions.append("")
    if results.get("latency"):
        rows = [r["ms"] for r in results["latency"] if r["stage"] == "Scan total"]
        full = [r["ms"] for r in results["latency"] if r["stage"] == "Compute incl. sound"]
        descriptions += ["## Software timing", "",
                         f"30-beam scan: median {np.median(rows):.1f} ms, p95 {np.percentile(rows,95):.1f} ms.",
                         f"With auralization: median {np.median(full):.1f} ms.",
                         "Software timings do not measure microphone-to-speaker latency, display refresh, "
                         "or listener performance.", ""]
    diagnostics = results.get("real_rir_diagnostics", [])
    if diagnostics:
        counts = Counter((row["outcome"], row["nearby_peak"]) for row in diagnostics)
        statuses = ("No local peak", "Below threshold", "Passed threshold")
        descriptions += ["## 首反射逐筆診斷", "",
                         "每張圖使用偵測器實際比較的分數。橘線是標註時間，橘色帶是 ±5 cm，"
                         "0 dB 虛線是自適應門檻。藍點代表超過分數門檻的局部峰，紫色空心點是選中的峰，"
                         "紫色虛線是微調後回傳的時間。圖表放大前段與回傳點，完整搜尋區間見 CSV。", "",
                         "| 回傳結果 | 標註附近無局部峰 | 有峰但低於門檻 | 有峰通過門檻 |",
                         "| --- | ---: | ---: | ---: |"]
        for outcome in ("Within 5 cm", "No return", "Returned early", "Returned late"):
            values = " | ".join(str(counts[outcome, status]) for status in statuses)
            descriptions.append(f"| {outcome} | {values} |")
        descriptions += ["", "以標註值的 ±5 cm 搜尋局部峰。此表顯示分數、門檻及選峰的結果，"
                         "其中的峰也可能來自其他反射、旁瓣或雜訊。", "",
                         "[逐次診斷 CSV](real_rir_diagnostics.csv) · "
                         "[完整分數與門檻 CSV](real_rir_peak_traces.csv)", ""]
        descriptions.extend(f"- [{file}](figures/fig_first_echo_{Path(file).stem}.png)"
                            for file in dict.fromkeys(row["file"] for row in diagnostics))
        descriptions.append("")
    descriptions += ["## Human evaluation", "",
                     "Run the listening test and collect real participant responses before computing "
                     "accuracy, comparative tests, SUS or playtest pass rates.", ""]
    return "\n".join(descriptions)


def human_data():
    from ..listening import summarize as listening_summary
    folder = user_data()
    listen, survey = [], []
    for path in sorted((folder/"listening").glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            session = list(csv.DictReader(f))
        if len(session) == 24:
            listen.extend(session)
    answers = folder/"surveys.jsonl"
    if answers.is_file():
        survey = [json.loads(line) for line in answers.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    result = {}
    if listen:
        result["listening_test"] = listening_summary(listen)
    if survey:
        rows = []
        for round_number in (1, 2):
            items = [item for item in survey if item["round"] == round_number]
            if items:
                rounds = []
                for item in items:
                    file = folder/"sessions"/f"{item['session']}.json"
                    if file.exists():
                        rounds.append(json.loads(file.read_text(encoding="utf-8")))
                complete = [item for item in rounds if not item["blind"] and not item["offline"]
                            and not item["assisted"]]
                rows.append({"round": round_number, "n": len(items),
                             "mean_sus": float(np.mean([item["sus"] for item in items])),
                             "normal_sessions": len(complete),
                             "completion_rate": np.mean([r["result"] == "victory" for r in complete])
                             if complete else None,
                             "multi_sound_rate": np.mean([
                                 len({e.get("shape_band") for e in r["emissions"]}) >= 2
                                 for r in complete]) if complete else None})
        result["playtest"] = rows
    return result


def run(output, *, quick=False, only=None):
    cfg = Config(ROOT, quick)
    selected = tuple(only or JOBS)
    unknown = set(selected)-JOBS.keys()
    if unknown:
        raise ValueError("Unknown experiment: "+", ".join(sorted(unknown)))
    output = Path(output).resolve()
    out = output/"figures"
    out.mkdir(parents=True, exist_ok=True)
    times, results, failures = {}, {}, {}
    seeds = dict(zip(JOBS, np.random.SeedSequence(SEED).spawn(len(JOBS))))
    with ProcessPoolExecutor(max_workers=min(3, len(selected))) as pool:
        tasks = {name: pool.submit(run_job, name, cfg, seeds[name]) for name in selected}
        for name, future in tasks.items():
            try:
                _, produced, secs = future.result()
            except Exception as error:
                failures[name] = f"{type(error).__name__}: {error}"
                continue
            times[name] = secs
            results.update(produced)
    for name, rows in results.items():
        export(output/f"{name}.csv", rows)
    collected = human_data()
    for name, rows in collected.items():
        export(output/f"{name}.csv", rows)
    from . import figures
    for name, condition, plot, plot_args in (
        ("detector figures", "detection", figures.detector, (results, out)),
        ("alignment figures", "alignment", figures.vision, (results, out, cfg.root)),
        ("validation figures", "real_rir", figures.validation, (results, out)),
        ("timing figure", "latency", figures.performance, (results.get("latency", []), out)),
    ):
        if condition in results:
            try:
                plot(*plot_args)
            except Exception as error:
                failures[name] = f"{type(error).__name__}: {error}"
    package_names = ("numpy", "scipy", "scikit-image", "pyroomacoustics", "matplotlib", "pygame")
    manifest = {"python": sys.version, "platform": platform.platform(), "seed": SEED,
                "quick": quick, "experiments": selected, "seconds": times,
                "versions": {key: metadata.version(key) for key in package_names},
                "config_sha256": sha256(json.dumps([quick, selected, SEED]).encode()).hexdigest(),
                "errors": failures}
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output/"README.md").write_text(summarize(results, manifest), encoding="utf-8")
    return manifest
