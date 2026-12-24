"""Rebuild PNG and SVG figures from the same rows written to CSV."""

from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out/f"fig_{name}.png", dpi=150)
    fig.savefig(out/f"fig_{name}.svg")
    plt.close(fig)


def lines(title, x, y):
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.set(title=title, xlabel=x, ylabel=y)
    ax.grid(alpha=.24)
    return fig, ax


def group(rows, key):
    out = defaultdict(list)
    for row in rows:
        out[key(row)].append(row)
    return out


def detector(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5))
    for ax, (sound, rows) in zip(axes.ravel(), group(data["template_waveforms"],
                                                  lambda r: r["sound"]).items()):
        x = np.array([r["time_ms"] for r in rows])
        y = np.array([r["sample"] for r in rows])
        retained = np.array([r["trimmed"] for r in rows], bool)
        ax.plot(x, y, lw=.8)
        ax.fill_between(x, -.01, .01, where=retained, color="#ef8036", label="retained")
        ax.set(title=sound, xlabel="Capture time (ms)", ylabel="Digital amplitude")
    save(fig, out, "template_trim")
    pfa = data["pfa"]
    fig, ax = lines("False alarms", "Nominal probability", "Observed probability")
    ideal = [r for r in pfa if r["model"] == "ideal iid cells"]
    beams = [r for r in pfa if r not in ideal]
    x = np.array([r["requested"] for r in ideal])
    ax.fill_between(x, [r["lower99"] for r in ideal], [r["upper99"] for r in ideal],
                    alpha=.22, label="99% ideal intervals")
    ax.plot(x, x, "--", label="Identity")
    ax.scatter(x, [r["observed"] for r in ideal], label="Independent control cells")
    ax.scatter([r["requested"] for r in beams], [r["observed"] for r in beams],
               marker="x", label="Measured waveform beams")
    ax.set_xscale("log")
    ax.legend()
    save(fig, out, "pfa_calibration")
    rows = data["detection"]
    white = group([r for r in rows if r["noise"] == "white" and r["whitened"]], lambda r: r["sound"])
    for kind, y, title, ylabel in (
        ("pd_vs_enr", "detect_rate", "Detection probability", "Recall"),
        ("rmse_crlb", "rmse_m", "Range error and theoretical bound", "Metres"),
        ("roc", "detect_rate", "Operating points as energy varies", "Recall"),
    ):
        xkey = "false_rate" if kind == "roc" else "enr_db"
        fig, ax = lines(title, "False alarms" if kind == "roc" else "E/N₀ (dB)", ylabel)
        for sound, sample in white.items():
            ax.plot([r[xkey] for r in sample], [r[y] for r in sample], ".-", label=sound)
            if kind != "roc":
                ax.plot([r[xkey] for r in sample],
                        [r["ideal_pd" if y == "detect_rate" else "crlb_m"] for r in sample],
                        "--", alpha=.45)
        if y == "rmse_m":
            ax.set_yscale("log")
        ax.legend()
        save(fig, out, kind)
    fig, ax = lines("Real-noise spectrum model", "E/N₀ (dB)", "Recall")
    for (sound, whitened), sample in group([r for r in rows if r["noise"] != "white"],
                                          lambda r: (r["sound"], r["whitened"])).items():
        ax.plot([r["enr_db"] for r in sample], [r["detect_rate"] for r in sample],
                "-" if whitened else ":", label=f"{sound} / {'white MF' if whitened else 'raw MF'}")
    if ax.lines:
        ax.legend(ncol=2, fontsize=8)
    save(fig, out, "whitening")


def vision(data, out, root):
    rows = data["alignment_baselines"]
    fig, ax = lines("Original photo benchmark", "Photograph", "Directional Chamfer (grid cells)")
    for label, series in group(rows, lambda r: r["baseline"]).items():
        ax.plot(range(len(series)), [r["cd"] for r in series], ".-", label=label)
    ax.plot([r["lattice_cd_lower_bound"] for r in data["alignment"]], ":", label="Straight-grid lower bound")
    ax.plot([.5*r["random_median_cd"] for r in data["alignment"]], "--", label="50% target")
    names = [r["image"] for r in rows if r["baseline"] == "Photo"]
    ax.set_xticks(range(len(names)), [x.split("-", 1)[0] for x in names])
    ax.legend()
    save(fig, out, "alignment_vs_random")
    fig, ax = lines("Harris repeatability", "Transform", "Mean matched fraction")
    for method, series in group(data["harris_repeatability"], lambda r: r["method"]).items():
        sets = group(series, lambda r: r["transform"])
        ax.plot(list(sets), [np.nanmean([r["repeatability"] for r in sample])
                             for sample in sets.values()], ".-", label=method)
    ax.tick_params(axis="x", labelrotation=26)
    ax.legend()
    save(fig, out, "harris_repeatability")
    fig, ax = lines("Synthetic-only weight search", "Rank", "Development Chamfer")
    ranking = sorted(data["weights_devset"], key=lambda r: r["development_mean_cd"])
    ax.plot([r["development_mean_cd"] for r in ranking], ".-")
    save(fig, out, "weights_devset")
    from ..imaging import load_rgb
    from ..vision.harris import harris
    from ..vision.maze_photo import picture_maze
    photos = sorted((root/"assets/photos").glob("*.jpg"))
    if not photos:
        return
    fig, axes = plt.subplots(len(photos), 4, figsize=(9, 1.75*len(photos)), squeeze=False)
    best = ranking[0]
    weights = best["edge"], best["region"], best["corner"]
    for image_file, row in zip(photos, axes):
        rgb = load_rgb(image_file)
        image = harris(rgb)
        maze = picture_maze(image, weights=weights)
        for item, ax in zip((rgb, image.edges, maze.regions, rgb), row):
            ax.imshow(item, cmap="gray" if item.dtype == bool else "nipy_spectral")
            ax.axis("off")
        from .alignment import strokes
        mask = strokes(maze).any(axis=0)
        overlay = np.zeros((*mask.shape, 4))
        overlay[mask] = (.08, .95, .87, .92)
        row[-1].imshow(overlay, interpolation="nearest",
                        extent=(-.5, rgb.shape[1]-.5, rgb.shape[0]-.5, -.5))
        row[0].set_title(image_file.stem, fontsize=8)
    save(fig, out, "maze_montage")


def validation(data, out):
    if data.get("real_rir"):
        fig, ax = lines("dEchorate measured RIRs", "Annotated equivalent range (m)", "Estimated (m)")
        fit = [r for r in data["real_rir"] if not r["control"] and r["whitened"] and r["accepted"]]
        for sound, rows in group(fit, lambda r: r["sound"]).items():
            ax.scatter([r["truth_m"] for r in rows], [r["estimated_m"] for r in rows], s=12,
                       label=sound)
        ax.plot([0, 2], [0, 2], "--", color="gray")
        if fit:
            ax.legend()
        save(fig, out, "real_scatter")
        fig, axes = plt.subplots(3, 1, figsize=(7.4, 7), sharex=True)
        curve = data["real_rir_curves"]
        for k, ax, label in zip(("wave", "cepstrum", "cfar_stat"), axes,
                                ("Received waveform", "Cepstrum", "Calibrated inverse score")):
            ax.plot([r["time_ms"] for r in curve], [r[k] for r in curve])
            if k == "cfar_stat":
                ax.plot([r["time_ms"] for r in curve], [r["cfar_limit"] for r in curve], "--",
                        label="Adaptive threshold")
                ax.legend()
            if curve:
                ax.axvline(float(curve[0]["first_echo_ms"]), color="#d26b25", linestyle=":")
            ax.set_ylabel(label)
        axes[-1].set_xlabel("Time from direct reference (ms)")
        save(fig, out, "real_cepstrum")
        fig, ax = lines("dEchorate first-echo amplitude fit", "Equivalent range (m)", "Peak / direct peak")
        rows = data["attenuation"]
        for partition, series in group(rows, lambda r: r["partition"]).items():
            x = np.array([r["distance_m"] for r in series])
            y = np.array([r["echo_amplitude"]/r["direct_amplitude"] for r in series])
            ax.scatter(x, y, label=partition)
            if partition == "calibration" and len(x) > 1:
                fit = np.polyfit(np.log(x), np.log(y), 1)
                line = np.linspace(x.min(), x.max(), 100)
                ax.plot(line, np.exp(fit[1])*line**fit[0], label=f"cal fit exponent {-fit[0]:.2f}")
        ax.set(xscale="log", yscale="log")
        ax.legend()
        save(fig, out, "attenuation_fit")
        first_echo_panels(data["real_rir_diagnostics"], data["real_rir_peak_traces"], out)
    rows = data.get("pyroom_validation", [])
    if rows:
        fig, ax = lines("Independent image-source engine", "Material", "MAE (m, accepted trials)")
        names, values = [], []
        for name, sample in group(rows, lambda r: r["material"]).items():
            error = [abs(r["error_m"]) for r in sample if r["error_m"] is not None]
            names.append(name)
            values.append(np.mean(error) if error else 0)
        ax.bar(names, values)
        save(fig, out, "pyroom_materials")


def first_echo_panels(cases, traces, out):
    from ..config import SPEED_OF_SOUND
    from .validation import RIR_TOLERANCE_M

    tolerance_ms = 2000*RIR_TOLERANCE_M/SPEED_OF_SOUND
    curves = group(traces, lambda row: row["case_id"])
    for file, rows in group(cases, lambda row: row["file"]).items():
        fig, axes = plt.subplots(len(rows)//2, 2, figsize=(11.6, 2.8*len(rows)//2+1.5),
                                 squeeze=False, layout="constrained")
        fig.suptitle(file.removesuffix(".wav"), fontweight="bold")
        for ax, case in zip(axes.flat, sorted(rows, key=lambda r: (r["noise_reference_db"], r["sound"]))):
            time, score, threshold, passed = np.array([tuple(row[key] for key in
                ("time_ms", "score", "cfar", "peak_passed")) for row in curves[case["case_id"]]]).T
            relative = 20*np.log10(np.maximum(score, 1e-30)/threshold)
            shown = np.maximum(relative, -32.)
            truth, estimate = case["truth_ms"], case["estimate_ms"]
            ax.plot(time, shown, color="#265e9c", lw=.9, label="Calibrated score / threshold")
            ax.axhline(0., color="#535d6a", lw=.9, ls="--", label="Adaptive threshold")
            ax.axvspan(truth-tolerance_ms, truth+tolerance_ms, color="#d97d16", alpha=.18)
            ax.axvline(truth, color="#c16a08", lw=1.35, label="Annotated first echo (±5 cm)")
            crossed = passed.astype(bool)
            ax.scatter(time[crossed], shown[crossed], color="#265e9c", s=10, zorder=4)
            if estimate is not None:
                chosen = case["selected_peak_ms"]
                ax.axvline(estimate, color="#863c92", ls=":", lw=1.35, label="Returned estimate")
                ax.scatter(chosen, np.interp(chosen, time, shown), s=29, facecolor="white",
                           edgecolor="#863c92", zorder=5, label="Selected peak")
            ax.set(xlim=(0, min(time[-1], max(5.5, truth+1.2, (estimate or 0)+1.2))),
                   xlabel="Onset delay from direct reference (ms)", ylabel="Margin (dB)",
                   title=f"{case['sound']} · {case['noise_reference_db']} dB ref. · {case['outcome']}")
            ax.grid(alpha=.19)
        handles = dict((label, handle) for ax in axes.flat
                       for handle, label in zip(*ax.get_legend_handles_labels()))
        fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=3, fontsize=8)
        name = f"fig_first_echo_{file.removesuffix('.wav')}"
        fig.savefig(out/f"{name}.png", dpi=150)
        fig.savefig(out/f"{name}.svg")
        plt.close(fig)


def performance(rows, out):
    groups = group(rows, lambda r: r["stage"])
    labels = list(groups)
    fig, ax = lines("Measured software timing", "Stage", "Time (ms)")
    x = np.arange(len(labels))
    ax.bar(x-.17, [np.median([r["ms"] for r in groups[a]]) for a in labels], .34, label="Median")
    ax.bar(x+.17, [np.percentile([r["ms"] for r in groups[a]], 95) for a in labels], .34, label="p95")
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.legend()
    save(fig, out, "latency_breakdown")
