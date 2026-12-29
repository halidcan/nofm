"""Draws Figures 1 and 3 to 8 of the paper in results/figures. Figure 2 is a LaTeX drawing in the manuscript."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch, Rectangle

from _paths import DATA, FIGURES, NETWORKS, RESULTS
from nofm import mechanics, network
from nofm.tests_data import read_tests
from nofm.weld_zones import ZONES

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, GREY, DARK = "#2a78d6", "#d9622b", "#1b8a5a", "#5b5b5b", "#222222"


def read(*path):
    with open(os.path.join(DATA, *path), encoding="utf-8") as f:
        return json.load(f)


def save(figure, name, **options):
    figure.savefig(os.path.join(FIGURES, name + ".png"), dpi=300, **options)
    plt.close(figure)


def titles(axes):
    for ax, letter in zip(axes, "abc"):
        ax.set_title("(%s)" % letter, loc="left", fontsize=10)


def figure_1():
    """Weld zones and the assumed crack."""
    colours = dict(zip(ZONES, ["#3b6fa8", "#a63a1e", "#cc5f33", "#e58f5e", "#f3bf9c", "#8fb7a3", "#aecbbb", "#cbdfd4",
                               "#e4efe9", "#f1f1ef"]))
    width = 0.5
    figure, (a, b) = plt.subplots(2, 1, figsize=(8.4, 7.4), gridspec_kw=dict(height_ratios=[1, 1.12], hspace=0.42))

    def bands(ax, sides, height, limit):
        left = -limit if len(sides) > 1 else 0
        ax.add_patch(Rectangle((left, 0), limit * len(sides), height, fc=colours["PM"], ec="none"))
        for side in sides:
            for i, zone in enumerate(ZONES[:-1]):
                x = i * width if side > 0 else -(i + 1) * width
                ax.add_patch(Rectangle((x, 0), width, height, fc=colours[zone], ec="white", lw=1.1))

    def bracket(ax, x0, x1, y, text, offset):
        ax.annotate("", (x0, y), (x1, y), annotation_clip=False,
                    arrowprops=dict(arrowstyle="|-|,widthA=.28,widthB=.28", color=DARK, lw=1.1, shrinkA=0, shrinkB=0))
        ax.text((x0 + x1) / 2, y + offset, text, ha="center", va="bottom", fontsize=10.5, color=DARK)

    height = 4.0
    bands(a, (-1, 1), height, 8)
    a.add_patch(Rectangle((-width, 0), 2 * width, height, fc=colours["WM"], ec="none"))
    a.plot([0, 0], [0, height], color="white", lw=1, ls=(0, (5, 4)), zorder=4)
    a.plot([0, 0], [0, 1], color="black", lw=3.2, solid_capstyle="butt", zorder=5)
    a.annotate("", (0, 2.6), (0, 1.12), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4), zorder=6)
    for side in (-1, 1):
        bracket(a, side * 0.5, side * 2.5, -0.28, "HAZ", -0.12)
        bracket(a, side * 2.5, side * 4.5, -0.28, "TZ", -0.12)
        a.text(side * 6.25, 2.6 if side > 0 else 1.6, "Parent metal\n(PM)", ha="center", va="center", color=DARK,
               fontsize=11)
    bracket(a, -0.5, 0.5, -0.28, "WM", -0.12)
    note = dict(va="center", color=DARK, fontsize=9.5, arrowprops=dict(arrowstyle="-", color=DARK, lw=1),
                bbox=dict(fc=colours["PM"], ec="none", pad=1))
    a.annotate("Initial crack,\n$a_0$ = 1.0 mm", (0.04, 0.7), (4.75, 0.7), **note)
    a.annotate("Assumed crack path", (0.04, 2.3), (-4.75, 3.3), ha="right", **note)
    a.set(xlim=(-8, 8), ylim=(height, -0.95), xticks=range(-8, 9, 2), yticks=range(5))

    height = 1.8
    bands(b, (1,), height, 5.5)
    b.plot([0, 0], [0, 1], color="black", lw=7, solid_capstyle="butt", zorder=5)
    for i, zone in enumerate(ZONES):
        b.text(5 if zone == "PM" else (i + 0.5) * width, 0.95, zone, ha="center", va="center", fontsize=12,
               fontweight="bold", color="white" if zone in ("WM", "HAZ1", "HAZ2") else DARK)
    bracket(b, 0.5, 2.5, -0.12, "Heat-affected zone (HAZ)", -0.05)
    bracket(b, 2.5, 4.5, -0.12, "Transition zone (TZ)", -0.05)
    bracket(b, 0, 0.5, -0.12, "WM", -0.05)
    b.set(xlim=(0, 5.5), ylim=(height, -0.42), xticks=np.arange(0, 5.6, 0.5), yticks=[0, 0.5, 1, 1.5])
    for ax, letter in ((a, "(a)"), (b, "(b)")):
        ax.set_aspect("equal")
        ax.set_xlabel("Distance from the weld plane along the bar (mm)", fontsize=11)
        ax.set_ylabel("Depth from the\ninner face (mm)", fontsize=11)
        ax.spines["left"].set_bounds(0, ax.get_ylim()[0])
        ax.tick_params(colors=DARK, labelsize=11)
        ax.set_title(letter, loc="left", fontsize=12, pad=4)
    save(figure, "figure_1_weld_zones", bbox_inches="tight")


ZONE_COLOURS = ["#e63946", "#ff6b6b", "#f4a261", "#e9c46a", "#f1d6a8", "#a8dadc", "#6aa9dc", "#457b9d", "#2b6787", "#d9d9d9"]


def figure_3():
    """Mesh of the two-dimensional weld model."""
    with np.load(os.path.join(DATA, "weld_model", "mesh.npz")) as f:
        xy, connectivity, zone = f["xy"], f["connectivity"], f["zone"]
    corners = [xy[c[:4]] if c[6] >= 0 else xy[c[:3]] for c in connectivity]
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    for ax, line in zip(axes, (0.15, 0.3)):
        ax.add_collection(PolyCollection(corners, facecolors=[ZONE_COLOURS[i] for i in zone], edgecolors="black",
                                         linewidths=line))
        ax.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm), along the bar axis")
        ax.spines[["top", "right"]].set_visible(True)
    label = dict(ha="center", va="center", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=1.5))
    axes[0].text(14.5, 27.8, "uniform traction $\\sigma(t)$ on $y$ = 30 mm", **label)
    axes[0].text(1.2, 17, "axis, $u_x$ = 0", rotation=90, **label)
    axes[0].text(11, 1.4, "weld plane, $u_y$ = 0", **label)
    axes[0].set(xlim=(0, 30), ylim=(0, 30))
    axes[1].set(xlim=(22, 30.5), ylim=(0, 6))
    axes[1].legend(handles=[Patch(fc=c, label=z) for c, z in zip(ZONE_COLOURS, ZONES)], ncol=2, fontsize=7.5,
                   loc="upper left", framealpha=0.9)
    titles(axes)
    figure.tight_layout()
    save(figure, "figure_3_weld_mesh")


def figure_4():
    """Stress-strain loops of cycle 15."""
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, stress_range in zip(axes, (70, 100, 140)):
        level = read("weld_model", "weld_%d_base.json" % (2 * stress_range))
        for zone, colour in (("WM", ZONE_COLOURS[0]), ("HAZ1", ZONE_COLOURS[1]), ("HAZ3", ZONE_COLOURS[3])):
            ax.plot(1e3 * np.array(level[zone]["loop_strain"]), level[zone]["loop_stress"], "o-", ms=2.2, lw=1.1,
                    color=colour, label=zone)
        ax.set_title("$\\Delta\\sigma$ = %d MPa" % stress_range, fontsize=9)
        ax.set(xlabel="$LE_{22}$ ($10^{-3}$)", ylabel="$S_{22}$ (MPa)")
        ax.grid(alpha=0.3, ls="--")
    axes[0].legend(frameon=False)
    figure.tight_layout()
    save(figure, "figure_4_loops")


def figure_5():
    """Residual stress in the symmetry plane of the 114 mm link."""
    with np.load(os.path.join(DATA, "link_model", "stress_map_114.npz")) as f:
        p, stress = f["position"], f["stress"]
    x, y = p[..., 0], p[..., 1]
    figure, ax = plt.subplots(figsize=(4.9, 5.6))
    filled = ax.contourf(x, y, stress, np.arange(-600, 601, 100), cmap="RdBu_r", extend="both")
    ax.contour(x, y, stress, [0], colors="#444444", linewidths=0.8)
    ax.plot(np.r_[x[0], x[:, -1], x[::-1, 0]], np.r_[y[0], y[:, -1], y[::-1, 0]], color="#333333", lw=0.8)
    bar = figure.colorbar(filled, ax=ax, fraction=0.045, pad=0.04, ticks=range(-600, 601, 200))
    bar.set_label("Longitudinal residual stress (MPa)")
    inner, outer, crown, depth = x[0, 0], x[0, -1], y[-1, -1], 3 / 114
    for px, py in ((inner + depth, 0.012), (outer - depth, 0.012), (0.012, crown - depth)):
        ax.plot(px, py, "o", ms=5, mfc="white", mec="black", mew=1.1, zorder=6, clip_on=False)
    ax.plot([inner, outer], [0, 0], "k-", lw=2.2, clip_on=False)
    ax.text((inner + outer) / 2, -0.13, "Weld plane", ha="center", va="top")
    ax.text(inner - 0.06, 0.1, "Inner face", ha="right")
    ax.text(outer + 0.05, 0.1, "Outer\nface")
    ax.text(0.45, crown + 0.06, "Crown")
    ax.text(0.02, 1.45, "Contact\nwith the\nnext link", va="top")
    ax.annotate("", (0.06, y[-1, 0] - 0.02), (0.2, 1.47), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.9))
    ax.set(aspect="equal", xlim=(-0.02, 2.02), ylim=(-0.34, 3.15), xlabel="x/D", ylabel="y/D", xticks=[0, 0.5, 1, 1.5],
           yticks=np.arange(0, 3.1, 0.5))
    figure.tight_layout()
    save(figure, "figure_5_link_residual_stress")


def figure_6():
    """Elastic stress range and residual stress over the depth."""
    profiles = read("link_model", "profiles.json")
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))
    elastic = profiles["D145_elastic"]
    depth = np.array(elastic["depth_ratio"])
    axes[0].plot(depth, elastic["weld_range"], c="#0b5fa5", lw=1.8, label="Straight section, weld plane")
    axes[0].plot(1 - depth, elastic["crown_range"], c="#d95f02", lw=1.8, ls="--", label="Crown")
    axes[0].set(xlabel="Depth / diameter (weld plane: from inner face;\ncrown: from outer face)",
                ylabel="Stress range / nominal range", xlim=(0, 0.5), ylim=(0, 4.8))
    for run, colour, style in (("D76_coarse_damped", "#0b5fa5", "-"), ("D114", "#d95f02", "-"),
                               ("D142_coarse", "#1b8a5a", "-."), ("D171", "#4d4d4d", "--")):
        depth, name = np.array(profiles[run]["depth_ratio"]), "FE, %d mm" % profiles[run]["diameter_mm"]
        load = 0.02 * mechanics.breaking_stress(profiles[run]["diameter_mm"])     # the stress at 2 % of the MBL is removed
        weld, crown = (np.array(profiles[run][k + "_stress"]) - load * np.interp(
            depth, elastic["depth_ratio"], elastic[k + "_range"]) for k in ("weld", "crown"))
        axes[1].plot(depth, weld, c=colour, ls=style, lw=1.6, label=name)
        axes[2].plot(1 - depth, crown, c=colour, ls=style, lw=1.6, label=name)
    with open(os.path.join(DATA, "neutron_diffraction_114mm.csv"), encoding="utf-8") as f:
        measured = list(csv.DictReader(f))
    for ax, places in ((axes[1], ("weld_inner_face", "weld_outer_face")), (axes[2], ("crown_outer_face",))):
        points = [m for m in measured if m["location"] in places]
        position = [float(m["depth_mm"]) / 114 for m in points]
        position = [1 - x if m["location"] == "weld_outer_face" else x for x, m in zip(position, points)]
        ax.errorbar(position, [float(m["stress_MPa"]) for m in points], [float(m["uncertainty_MPa"]) for m in points],
                    fmt="o", ms=5, c="k", mfc="w", capsize=2, label="Measured, 114 mm")
        ax.axhline(0, c="#bbbbbb", lw=0.8, zorder=0)
        ax.set(ylabel="Residual stress (MPa)", ylim=(-760, 600))
    axes[1].set(xlabel="Depth / diameter from inner face,\nweld plane", xlim=(0, 1))
    axes[2].set(xlabel="Depth / diameter from outer face,\ncrown", xlim=(0, 0.5))
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    titles(axes)
    figure.tight_layout()
    save(figure, "figure_6_link_profiles")


def figure_7():
    """Comparison with the full-scale tests."""
    tests = read_tests()
    with open(os.path.join(RESULTS, "test_lives.csv"), encoding="utf-8") as f:
        lives = list(csv.DictReader(f))
    cycles = np.array([t["cycles"] for t in tests])
    stress = np.array([t["stress_range"] for t in tests])
    high = np.array([np.mean(t["means"]) > 0.16 for t in tests])
    figure, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.3))
    a.scatter(cycles[high], stress[high], marker="D", s=34, fc="white", ec=GREY, label="Tests, mean load 20 % MBL")
    a.scatter(cycles[~high], stress[~high], marker="o", s=30, color=GREY, label="Tests, mean load 8–15 % MBL")
    for diameter, mean, style in ((76.0, 0.20, "--"), (142.0, 0.14, "-")):
        for case, colour, name in (("link", BLUE, "Model, FE residual stress"),
                                   ("anchored", ORANGE, "Model, neutron-data-anchored")):
            levels = [s for s in np.linspace(42, 152, 40) if mean * mechanics.breaking_stress(diameter) - s / 2 > 0]
            a.plot([mechanics.propagation_life(diameter, s, mean, "WM", 0.0, case) for s in levels], levels, color=colour,
                   ls=style, lw=1.6, label="%s, %d mm, %d %% MBL" % (name, diameter, round(100 * mean)))
    a.set(xscale="log", yscale="log", xlabel="Cycles", ylabel="Nominal stress range (MPa)", xlim=(1.5e4, 1e7),
          ylim=(20, 175))
    a.minorticks_off()
    a.set_yticks([40, 60, 80, 100, 150], [40, 60, 80, 100, 150])
    a.legend(frameon=False, fontsize=6.8, loc="lower left")

    line = np.array([1e4, 1e7])
    b.plot(line, line, color="#333333", lw=1)
    b.fill_between(line, line / 2, line * 2, color="#999999", alpha=0.18, lw=0)
    for name, colour, marker, label in (("link_null", BLUE, "o", "FE residual stress (reference)"),
                                        ("anchored_null", ORANGE, "s", "Neutron-data-anchored (sensitivity)")):
        middle, low, up = (np.array([float(row[name + s]) for row in lives]) for s in ("", "_shortest", "_longest"))
        b.errorbar(cycles, middle, yerr=np.maximum([middle - low, up - middle], 0), fmt=marker, color=colour, ms=5, lw=0.8,
                   mec="white", mew=0.5, label=label)
    b.set(xscale="log", yscale="log", xlim=(5e4, 5e6), ylim=(1e4, 3e7), xlabel="Test life (cycles)",
          ylabel="Calculated propagation life $N_p$ (cycles)")
    b.legend(frameon=False, fontsize=7.5, loc="upper left")
    titles((a, b))
    figure.tight_layout()
    save(figure, "figure_7_tests")


def figure_8():
    """Growth rate and its slope on three crack paths."""
    full = network.load(os.path.join(NETWORKS, "gbld.npz"))
    no_physics = network.load(os.path.join(NETWORKS, "gbld_no_physics.npz"))
    figure, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.7))
    for stress_range, mean, colour in ((66, 0.10, BLUE), (99, 0.14, ORANGE), (132, 0.20, GREEN)):
        _, x = network.crack_path(76.0, stress_range, mean, "WM", n=300)
        dk = 10 ** x[:, network.LOG_DK]
        a.plot(dk, mechanics.growth_rate(dk, x[:, 9], "WM", 0.5), color=colour, lw=1.2)
        a.plot(dk[::15], 10 ** network.predict(full[0], x, full[1])[::15, 0], "o", ms=4, color=colour,
               label="%d MPa, %d %% MBL" % (stress_range, round(100 * mean)))
        shifted = x.copy()
        shifted[:, network.LOG_DK] += 0.02
        for (params, norm), style in ((full, "-"), (no_physics, ":")):
            slope = (network.predict(params, shifted, norm)[:, 0] - network.predict(params, x, norm)[:, 0]) / 0.02
            b.plot(dk, slope, color=colour, ls=style, lw=1.4)
    a.set(xscale="log", yscale="log", xlabel="$\\Delta K$ (MPa$\\sqrt{\\mathrm{m}}$)", ylabel="da/dN (m/cycle)")
    a.legend(frameon=False, fontsize=7.5, title="Lines: growth law, points: NOFM", title_fontsize=7.5)
    b.axhline(2, color="#333333", lw=0.8)
    b.plot([], [], "k-", label="with physics loss")
    b.plot([], [], "k:", label="without physics loss")
    b.set(xscale="log", xlabel="$\\Delta K$ (MPa$\\sqrt{\\mathrm{m}}$)", ylabel="Slope at constant $R_\\mathrm{eff}$",
          ylim=(1.7, 2.3))
    b.legend(frameon=False, fontsize=7.5)
    titles((a, b))
    figure.tight_layout()
    save(figure, "figure_8_growth_rate")


for draw in (figure_1, figure_3, figure_4, figure_5, figure_6, figure_7, figure_8):
    draw()
    print(draw.__name__)
