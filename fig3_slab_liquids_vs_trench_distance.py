"""
Fig. 3c-d: d11B and Ce/B of S Marianas slab liquids against distance from the
trench.

Incremental slab liquids are colored by the depth of the slab top where they
leave the slab; the cumulative forearc and wedge liquid paths are drawn over
them. The Ce/B panel has a broken log axis because the forearc fluids
(~1e-4) and the deeper liquids (0.02-0.6) are two orders of magnitude apart.
"""

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, LogLocator, NullFormatter

from plotting import (
    D11B_LABEL,
    DEPTH_COLORBAR_LABEL,
    FOREARC_FINAL_LABEL,
    FOREARC_PATH_LABEL,
    INCREMENTAL_LABEL,
    WEDGE_FINAL_LABEL,
    WEDGE_PATH_LABEL,
    brokenaxes,
    decimal_log_tick,
    first_artist,
    save_figure,
)
from slab_model import run_model


TRENCH_RANGE = (25.0, 300.0)
LOW_CE_B_RANGE = (1.0e-4, 1.0e-3)
HIGH_CE_B_RANGE = (2.0e-2, 1.9)
PATH_COLOR = "#1f77b4"


def plot_cumulative_paths(target, liquids, coupling_col, column):
    """Forearc and wedge cumulative liquid paths, with their final compositions."""
    forearc = liquids.iloc[: coupling_col + 1].dropna(subset=[column])
    wedge = liquids.iloc[coupling_col + 1 :].dropna(subset=[column])
    forearc_line = target.plot(
        forearc["trench_distance_km"],
        forearc[column],
        color=PATH_COLOR,
        linestyle=":",
        linewidth=1.5,
        label=FOREARC_PATH_LABEL,
        zorder=5,
    )
    wedge_line = target.plot(
        wedge["trench_distance_km"],
        wedge[column],
        color=PATH_COLOR,
        linewidth=2.2,
        label=WEDGE_PATH_LABEL,
        zorder=5,
    )
    forearc_final = target.scatter(
        [forearc["trench_distance_km"].iloc[-1]],
        [forearc[column].iloc[-1]],
        marker="D",
        s=50,
        facecolors="white",
        edgecolors="0.30",
        linewidths=1.0,
        label=FOREARC_FINAL_LABEL,
        zorder=6,
    )
    wedge_final = target.scatter(
        [wedge["trench_distance_km"].iloc[-1]],
        [wedge[column].iloc[-1]],
        marker="D",
        s=50,
        color="0.30",
        edgecolor="white",
        linewidth=0.6,
        label=WEDGE_FINAL_LABEL,
        zorder=6,
    )
    return [first_artist(a) for a in (forearc_line, wedge_line, forearc_final, wedge_final)]


def make_figure(result=None, show=False):
    if result is None:
        result = run_model("S_Marianas")
    liquids = result.liquids
    incremental = liquids.dropna(subset=["incremental_d11b", "incremental_ce_b", "slab_top_depth_km"])
    depth_range = dict(vmin=incremental["slab_top_depth_km"].min(), vmax=incremental["slab_top_depth_km"].max())

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(6.4, 4.0))
    outer = gridspec.GridSpec(2, 1, figure=fig, hspace=0.0, left=0.13, right=0.84, bottom=0.10, top=0.97)

    # c) d11B
    ax_d11b = fig.add_subplot(outer[0])
    points = ax_d11b.scatter(
        incremental["trench_distance_km"],
        incremental["incremental_d11b"],
        c=incremental["slab_top_depth_km"],
        cmap="jet",
        s=18,
        edgecolors="none",
        label=INCREMENTAL_LABEL,
        zorder=3,
        **depth_range,
    )
    path_handles = plot_cumulative_paths(ax_d11b, liquids, result.coupling_col, "cumulative_d11b")
    ax_d11b.set_xlim(TRENCH_RANGE)
    ax_d11b.set_ylim(-10.0, 25.0)
    # -10 is left unlabeled; it would collide with the top tick of the panel below.
    ax_d11b.set_yticks([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
    ax_d11b.tick_params(labelbottom=False)
    ax_d11b.set_ylabel(D11B_LABEL)
    ax_d11b.legend(
        handles=path_handles + [points],
        labels=[FOREARC_PATH_LABEL, WEDGE_PATH_LABEL, FOREARC_FINAL_LABEL, WEDGE_FINAL_LABEL, INCREMENTAL_LABEL],
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="0.80",
        framealpha=0.9,
        handlelength=1.7,
        borderpad=0.5,
    )

    # d) Ce/B. Segment heights are proportional to the decades they span, so
    # log ticks are evenly spaced across the break.
    bax = brokenaxes(
        xlims=(TRENCH_RANGE,),
        ylims=(LOW_CE_B_RANGE, HIGH_CE_B_RANGE),
        yscale="log",
        d=0.012,
        hspace=0.08,
        height_ratios=[
            np.log10(HIGH_CE_B_RANGE[1] / HIGH_CE_B_RANGE[0]),
            np.log10(LOW_CE_B_RANGE[1] / LOW_CE_B_RANGE[0]),
        ],
        subplot_spec=outer[1],
        fig=fig,
        despine=False,
    )
    # brokenaxes 0.6 uses yscale only to size the panels, so set it on each.
    for ax, ylims in zip(bax.axs, (HIGH_CE_B_RANGE, LOW_CE_B_RANGE)):
        ax.set_yscale("log")
        ax.set_ylim(ylims)

    bax.scatter(
        incremental["trench_distance_km"],
        incremental["incremental_ce_b"],
        c=incremental["slab_top_depth_km"],
        cmap="jet",
        s=18,
        edgecolors="none",
        zorder=3,
        **depth_range,
    )
    plot_cumulative_paths(bax, liquids, result.coupling_col, "cumulative_ce_b")
    bax.set_xlabel("Distance from Trench (km)")
    bax.set_ylabel("Ce/B")

    for ax in bax.axs:
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
        ax.yaxis.set_minor_formatter(NullFormatter())
    bax.axs[0].set_yticks([0.02, 0.2])
    bax.axs[0].yaxis.set_major_formatter(FuncFormatter(decimal_log_tick))
    bax.axs[1].set_yticks([1.0e-4, 1.0e-3])
    bax.axs[1].yaxis.set_major_formatter(LogFormatterMathtext())
    for handle in bax.diag_handles:
        handle.set_linewidth(1.8)
        handle.set_color("0.08")

    colorbar = fig.colorbar(points, cax=fig.add_axes([0.88, 0.32, 0.028, 0.42]))
    colorbar.set_label(DEPTH_COLORBAR_LABEL)

    save_figure(fig, "Fig3cd_slab_liquids_vs_trench_distance.png", show=show, dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    make_figure()
