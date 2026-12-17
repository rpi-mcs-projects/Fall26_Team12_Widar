from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
WORK = PROJECT / "report_figures"
MEASURED = PROJECT / "measured_results/pairs/A1_20MHz_1mo_m1"
SYNTHETIC = PROJECT / "results"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
})


def save(fig, name):
    fig.savefig(WORK / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


def plot_correlations():
    with np.load(MEASURED / "correlation_matrices.npz") as mats:
        fig = plt.figure(figsize=(3.5, 1.76), layout="constrained")
        grid = fig.add_gridspec(1, 3, width_ratios=(1, 1, 0.07))
        axes = [fig.add_subplot(grid[0, j]) for j in (0, 1)]
        for ax, activity in zip(axes, ("Walking", "Standing")):
            mesh = ax.imshow(mats[f"bandpass_{activity.lower()}"], vmin=-1, vmax=1, cmap="RdBu_r")
            ax.set_title(activity, fontsize=8)
            ax.set_xlabel("Subcarrier index")
            ax.set_xticks([0, 20, 40])
            ax.set_yticks([0, 20, 40])
        axes[0].set_ylabel("Subcarrier index")
        axes[1].tick_params(labelleft=False)
        bar = fig.colorbar(mesh, cax=fig.add_subplot(grid[0, 2]), ticks=[-1, 0, 1])
        bar.set_label("Pearson r")
        save(fig, "widar_heatmaps")


def plot_pairs():
    csv_path = PROJECT / "measured_results/matched_pair_correlations.csv"
    values = np.genfromtxt(csv_path, delimiter=",", names=True, encoding="utf-8", dtype=None)
    primary = values[values["variant"] == "bandpass"]
    fig, ax = plt.subplots(figsize=(3.5, 2.34), layout="constrained")
    groups = [(a, b) for a in ("A1", "A2", "A3") for b in (20, 80)]
    offsets = [-0.21, -0.07, 0.07, 0.21]
    for index, (environment, bw) in enumerate(groups):
        mask = (primary["environment"] == environment) & (primary["bandwidth_mhz"] == bw)
        data = primary[mask]
        if len(data) != len(offsets):
            raise ValueError(f"Expected four matched pairs for {environment} at {bw} MHz")
        for y, value in zip(offsets, data["walking_minus_standing"]):
            ax.hlines(index + y, 0, value, color="#416783", linewidth=1.0)
            ax.plot(value, index + y, "o", color="#234961", markersize=2.8)
    ax.axvline(0, color="#3a3a3a", linewidth=0.8, zorder=0)
    ax.set_xlim(-0.43, 0.14)
    ax.set_yticks(range(len(groups)), [f"{a}, {b} MHz" for a, b in groups])
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.23)
    ax.set_xlabel("Walking − standing mean correlation")
    save(fig, "widar_pairs")


def plot_tracking(spectrum, trajectory, carrier_hz, name, persistent=False):
    with np.load(spectrum) as source:
        times = source["time"]
        frequencies = source["frequency_hz" if persistent else "frequency"]
        power = source["spectral_power"]
    track = np.genfromtxt(trajectory, delimiter=",", names=True)
    wavelength = 299792458 / carrier_hz
    active = (times >= 3.99) & (times <= 12.99) if persistent else (times < 12)
    limits = (4, 13) if persistent else (0, 12)
    h = 3.0 if persistent else 3.25
    fig = plt.figure(figsize=(3.5, h), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 0.055))
    top = fig.add_subplot(grid[0, 0])
    bottom = fig.add_subplot(grid[1, 0], sharex=top)
    decibels = 10 * np.log10(np.maximum(power[:, active], np.finfo(float).tiny) / power[:, active].max())
    mesh = top.pcolormesh(times[active], wavelength * frequencies, decibels,
                          shading="auto", cmap="magma", vmin=-40, vmax=0, rasterized=True)
    bar = fig.colorbar(mesh, cax=fig.add_subplot(grid[0, 1]), ticks=[-40, -20, 0])
    bar.set_label("Relative power (dB)")
    bottom.plot(track["time_s"], track["peak_plcr_mps"], label="Frame peak", color="#787878", lw=1.35)
    bottom.plot(track["time_s"], track["dp_plcr_mps"], label="Constrained", color="#255e86", lw=1.0)
    if persistent:
        top.plot(track["time_s"], track["truth_plcr_mps"], "--", color="#76e6e9", lw=0.9)
        bottom.plot(track["time_s"], track["truth_plcr_mps"], "--", color="#177878", lw=1.1, label="Target PLCR")
        bottom.set_ylim(0.42, 1.98)
    for ax in (top, bottom):
        ax.set_ylabel("|PLCR| (m/s)")
        ax.set_xlim(limits)
    top.tick_params(labelbottom=False)
    bottom.set_xlabel("Time (s)")
    bottom.grid(alpha=0.22)
    bottom.legend(loc="upper center", ncols=3 if persistent else 2, frameon=False,
                  fontsize=6.8, columnspacing=1.1, handlelength=1.7)
    save(fig, name)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    plot_correlations()
    plot_pairs()
    plot_tracking(MEASURED / "spectrum_0p5.npz", MEASURED / "window_0p5_trajectory.csv",
                  5.180e9, "widar_measured_ridge")
    plot_tracking(SYNTHETIC / "synthetic_persistent_spectrogram.npz",
                  SYNTHETIC / "synthetic_persistent_trajectory.csv",
                  5.2e9, "widar_persistent_ridge", persistent=True)
