"""
Fig. 9: cumulative slab liquid d11B for the Marianas and Chile.

  a) original model: initial slab composition of table S1, each slab on its
     own thermal path
  b) initial B and d11B profiles of the original and alternative models
  c) alternative model: the alternative initial slab profile on the S Marianas
     and SC Chile thermal paths
"""

import matplotlib.pyplot as plt
import numpy as np

from plotting import D11B_LABEL, save_figure
from slab_model import AlternativeProfile, run_model


DOUBLE_COLUMN_WIDTH_IN = 7.1
ORIGINAL_COLOR = "#E69F00"
ALTERNATIVE_COLOR = "#009E73"
PATH_COLORS = {"Marianas": "#1f77b4", "Chile": "#d55e00"}


def plot_cumulative_d11b(ax, results, title, ylim, show_ylabel=True, show_legend=True):
    """Forearc (dotted) and wedge (solid) cumulative liquid paths for each slab."""
    for name, result in results.items():
        liquids = result.liquids
        forearc = liquids.iloc[: result.coupling_col + 1].dropna(subset=["forearc_cumulative_d11b"])
        wedge = liquids.iloc[result.coupling_col :].dropna(subset=["wedge_cumulative_d11b"])
        ax.plot(
            forearc["trench_distance_km"],
            forearc["forearc_cumulative_d11b"],
            color=PATH_COLORS[name],
            linewidth=1.2,
            linestyle=":",
            label=f"{name} forearc",
        )
        ax.plot(
            wedge["trench_distance_km"],
            wedge["wedge_cumulative_d11b"],
            color=PATH_COLORS[name],
            linewidth=1.7,
            label=f"{name} wedge",
        )

    ax.set_ylim(ylim)
    ax.set_xlabel("Distance from trench (km)")
    if show_ylabel:
        ax.set_ylabel(D11B_LABEL)
    ax.set_title(title, fontsize=7, loc="left")
    if show_legend:
        ax.legend(
            loc="upper right",
            frameon=False,
            fontsize=6.5,
            handlelength=1.6,
            title="Cumulative slab\nliquid paths",
            title_fontsize=6.5,
        )


def plot_initial_profiles(fig, subplot_spec, marianas_original, chile_original, alternative):
    """Initial B and d11B against depth, as two touching panels."""
    grid = subplot_spec.subgridspec(1, 2, wspace=0.0)
    ax_b = fig.add_subplot(grid[0, 0])
    ax_d11b = fig.add_subplot(grid[0, 1], sharey=ax_b)

    # The two original d11B profiles are identical and the B profiles differ
    # only in the top ~1 km, so Chile is drawn (dotted) only for B over that
    # interval.
    profiles = [
        (marianas_original, "Original", ORIGINAL_COLOR, "-", 1.2, True, None),
        (chile_original, None, ORIGINAL_COLOR, (0, (1, 1.5)), 1.0, False, 1.0),
        (alternative, "Alternative", ALTERNATIVE_COLOR, "-", 1.2, True, None),
    ]
    for result, label, color, line_style, line_width, show_d11b, max_depth in profiles:
        order = np.argsort(result.initial_depth_km)
        depth, b, d11b = result.initial_depth_km[order], result.initial_b[order], result.initial_d11b[order]
        if max_depth is not None:
            keep = depth <= max_depth
            depth, b, d11b = depth[keep], b[keep], d11b[keep]
        ax_b.step(b, depth, where="post", color=color, linestyle=line_style, linewidth=line_width, label=label)
        if show_d11b:
            ax_d11b.step(d11b, depth, where="post", color=color, linestyle=line_style, linewidth=line_width)

    ax_b.set_ylim(8.2, 0.0)
    ax_b.set_xlim(0, 52)
    ax_d11b.set_xlim(-8, 22)
    ax_b.set_xticks([20, 40])
    ax_d11b.set_xticks([0, 10, 20])
    ax_b.set_xlabel("B (ppm)", loc="left")
    ax_d11b.set_xlabel(D11B_LABEL, loc="right")
    ax_b.set_ylabel("Depth below slab surface (km)")
    ax_d11b.tick_params(axis="y", left=False, labelleft=False)
    # The legend is wider than either panel, so it sits above their shared edge.
    handles, labels = ax_b.get_legend_handles_labels()
    ax_d11b.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.0, 0.99),
        ncol=2,
        frameon=False,
        fontsize=6.5,
        handlelength=1.2,
        columnspacing=0.8,
        title="b) Initial slab profiles",
        title_fontsize=7,
    )


def make_figure(cases=None, show=False):
    if cases is None:
        alternative = AlternativeProfile()
        cases = {
            "marianas_original": run_model("S_Marianas"),
            "chile_original": run_model("SC_Chile"),
            "marianas_alternative": run_model("S_Marianas", composition=alternative),
            "chile_path_alternative": run_model("S_Marianas", thermal_path="SC_Chile", composition=alternative),
        }
    original = {"Marianas": cases["marianas_original"], "Chile": cases["chile_original"]}
    alternative = {"Marianas": cases["marianas_alternative"], "Chile": cases["chile_path_alternative"]}

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH_IN, 2.2))
    grid = fig.add_gridspec(
        1, 3, width_ratios=(1.6, 0.8, 1.6), wspace=0.18, left=0.075, right=0.995, bottom=0.155, top=0.885
    )

    # Panels a and c share one d11B scale.
    d11b = np.concatenate(
        [
            result.liquids[column].dropna().to_numpy()
            for result in cases.values()
            for column in ("forearc_cumulative_d11b", "wedge_cumulative_d11b")
        ]
    )
    ylim = (d11b.min() - 1.5, d11b.max() + 1.5)

    ax_original = fig.add_subplot(grid[0])
    plot_cumulative_d11b(ax_original, original, "a) Original model, Marianas vs Chile", ylim)
    plot_initial_profiles(fig, grid[1], original["Marianas"], original["Chile"], alternative["Marianas"])
    ax_alternative = fig.add_subplot(grid[2], sharey=ax_original, sharex=ax_original)
    plot_cumulative_d11b(
        ax_alternative,
        alternative,
        "c) Alternative model, Marianas vs Chile",
        ylim,
        show_ylabel=False,
        show_legend=False,
    )

    save_figure(fig, "Fig9_marianas_chile_comparison.png", show=show, dpi=600, bbox_inches="tight")


if __name__ == "__main__":
    make_figure()
