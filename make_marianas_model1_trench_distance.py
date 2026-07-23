"""
Plot Marianas Model 1 incremental d11B and Ce/B against trench distance.

Makes a two-panel stack with a shared trench-distance x axis: the published
d11B-vs-trench-distance panel (incremental slab liquids colored by slab-top
depth) on top, and the matching Ce/B panel below. The Ce/B panel needs a
broken y axis because the shallow forearc branch (~1e-4) and the deep Cooper
branch (~0.05-0.6) are separated by two orders of magnitude; the segment heights are
proportional to their decade spans so log ticks are evenly spaced across the
break. The cumulative fluid paths are overlaid on both panels.

The model output is calculated in memory by ``OGslab_model.py``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, LogLocator, NullFormatter

from OGslab_model import ModelResult, run_model

try:
    from brokenaxes import brokenaxes
except ImportError as exc:
    raise SystemExit(
        "The brokenaxes package is not installed. Install it with:\n"
        "    conda run -n thermoengine python -m pip install brokenaxes"
    ) from exc


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
TRENCH_RANGE = (25.0, 300.0)
LOW_CE_B_RANGE = (1.0e-4, 1.0e-3)
HIGH_CE_B_RANGE = (2.0e-2, 1.9)

PATH_COLOR = "#1f77b4"
FOREARC_LABEL = "Cumulative fluid path (forearc)"
POST_LABEL = "Cumulative fluid path (post coupling)"
FOREARC_FINAL_LABEL = "Final cumulative fluid (forearc)"
POST_FINAL_LABEL = "Final cumulative fluid (post coupling)"
POINTS_LABEL = "Incremental slab liquids"


def decimal_log_tick(value: float, position: int) -> str:
    """Format log ticks as compact decimals on the high-Ce/B axis."""
    if value >= 1:
        return f"{value:g}"
    label = f"{value:.3g}"
    return label[1:] if label.startswith("0") else label


def first_artist(artists):
    """Return the first matplotlib artist from a brokenaxes return value."""
    if isinstance(artists, (list, tuple)):
        return first_artist(artists[0])
    return artists


def plot_cumulative_paths(target, output: pd.DataFrame, coupling_col: int, value_column: str) -> tuple:
    """Add the forearc and post-coupling cumulative paths versus trench distance."""
    forearc = output.iloc[: coupling_col + 1].dropna(subset=[value_column])
    post_coupling = output.iloc[coupling_col + 1 :].dropna(subset=[value_column])
    forearc_line = target.plot(
        forearc["trench_distance_km"],
        forearc[value_column],
        color=PATH_COLOR,
        linestyle=":",
        linewidth=1.5,
        label=FOREARC_LABEL,
        zorder=5,
    )
    post_line = target.plot(
        post_coupling["trench_distance_km"],
        post_coupling[value_column],
        color=PATH_COLOR,
        linewidth=2.2,
        label=POST_LABEL,
        zorder=5,
    )
    forearc_final = forearc.iloc[-1]
    post_final = post_coupling.iloc[-1]
    forearc_final_point = target.scatter(
        [forearc_final["trench_distance_km"]],
        [forearc_final[value_column]],
        marker="D",
        s=50,
        facecolors="white",
        edgecolors="0.30",
        linewidths=1.0,
        label=FOREARC_FINAL_LABEL,
        zorder=6,
    )
    post_final_point = target.scatter(
        [post_final["trench_distance_km"]],
        [post_final[value_column]],
        marker="D",
        s=50,
        color="0.30",
        edgecolor="white",
        linewidth=0.6,
        label=POST_FINAL_LABEL,
        zorder=6,
    )
    return (
        first_artist(forearc_line),
        first_artist(post_line),
        first_artist(forearc_final_point),
        first_artist(post_final_point),
    )


def make_stacked_figure(output: pd.DataFrame, coupling_col: int, show: bool) -> None:
    """d11B (top) and broken-axis Ce/B (bottom) versus trench distance."""
    incremental = output.dropna(subset=["incremental_d11b", "incremental_ce_b", "slab_top_depth_km"])
    depth_min = incremental["slab_top_depth_km"].min()
    depth_max = incremental["slab_top_depth_km"].max()

    fig = plt.figure(figsize=(6.4, 4.0))
    outer = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.0, 1.0],
        hspace=0.0,
        left=0.13,
        right=0.84,
        bottom=0.10,
        top=0.97,
    )

    # Top panel: incremental d11B.
    ax_d11b = fig.add_subplot(outer[0])
    points_top = ax_d11b.scatter(
        incremental["trench_distance_km"],
        incremental["incremental_d11b"],
        c=incremental["slab_top_depth_km"],
        cmap="jet",
        vmin=depth_min,
        vmax=depth_max,
        s=18,
        edgecolors="none",
        label=POINTS_LABEL,
        zorder=3,
    )
    forearc_handle, post_handle, forearc_final_handle, post_final_handle = plot_cumulative_paths(
        ax_d11b, output, coupling_col, "cumulative_d11b"
    )
    ax_d11b.set_xlim(TRENCH_RANGE)
    ax_d11b.set_ylim(-10.0, 25.0)
    # Leave the -10 tick unlabeled: it sits on the shared boundary and would
    # collide with the top tick of the panel below.
    ax_d11b.set_yticks([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
    ax_d11b.tick_params(labelbottom=False)
    ax_d11b.set_ylabel("$\\delta^{11}$B (‰)")
    ax_d11b.legend(
        handles=[forearc_handle, post_handle, forearc_final_handle, post_final_handle, points_top],
        labels=[FOREARC_LABEL, POST_LABEL, FOREARC_FINAL_LABEL, POST_FINAL_LABEL, POINTS_LABEL],
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="0.80",
        framealpha=0.9,
        handlelength=1.7,
        borderpad=0.5,
    )

    # Bottom panel: incremental Ce/B with a broken log y axis. Segment
    # heights proportional to their decade spans keep the spacing between
    # log ticks identical above and below the break.
    log_heights = [
        np.log10(HIGH_CE_B_RANGE[1] / HIGH_CE_B_RANGE[0]),
        np.log10(LOW_CE_B_RANGE[1] / LOW_CE_B_RANGE[0]),
    ]
    bax = brokenaxes(
        xlims=(TRENCH_RANGE,),
        ylims=(LOW_CE_B_RANGE, HIGH_CE_B_RANGE),
        yscale="log",
        d=0.012,
        hspace=0.08,
        height_ratios=log_heights,
        subplot_spec=outer[1],
        fig=fig,
        despine=False,
    )
    # brokenaxes 0.6.x only uses yscale to size the panels; force the log
    # scale on each panel (top panel is the high range, bottom the low one).
    for ax, ylims in zip(bax.axs, (HIGH_CE_B_RANGE, LOW_CE_B_RANGE)):
        ax.set_yscale("log")
        ax.set_ylim(ylims)

    points_bottom = bax.scatter(
        incremental["trench_distance_km"],
        incremental["incremental_ce_b"],
        c=incremental["slab_top_depth_km"],
        cmap="jet",
        vmin=depth_min,
        vmax=depth_max,
        s=18,
        edgecolors="none",
        label=POINTS_LABEL,
        zorder=3,
    )
    plot_cumulative_paths(bax, output, coupling_col, "cumulative_ce_b")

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

    colorbar_axis = fig.add_axes([0.88, 0.32, 0.028, 0.42])
    colorbar = fig.colorbar(points_top, cax=colorbar_axis)
    colorbar.set_label("Slab-top depth (km)")

    fig.savefig(OUTPUT_DIR / "marianas_model1_d11b_ce_b_vs_trench_distance.png", dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print("Wrote outputs/marianas_model1_d11b_ce_b_vs_trench_distance.png")


def generate_figure(model_result: ModelResult | None = None, show: bool = False) -> None:
    """Run the OGslab model if needed and save the trench-distance figure."""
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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if model_result is None:
        model_result = run_model("40_S_Marianas")
    make_stacked_figure(model_result.output, model_result.coupling_col, show=show)


if __name__ == "__main__":
    generate_figure()
