"""
Plot Marianas Model 1 Ce/B versus d11B with the brokenaxes package.

This version uses bendichter/brokenaxes for the discontinuous Ce/B axis. It
runs the OGslab model and writes a vertically stacked three-panel
figure: full model output, incremental-fluid mixing lines, and cumulative-fluid
mixing lines.

Install the plotting dependency in the thermoengine environment with:

    conda run -n thermoengine python -m pip install brokenaxes

Run with ``python make_marianas_model1_ce_b_mixing.py``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, LogLocator, NullFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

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
LOW_CE_B_RANGE = (1.0e-4, 1.0e-3)
# Matches the published figure: the unlabeled minimum cuts off the group of
# deepest incremental points near 0.06 and the axis runs to 20 with ticks at
# 0.2, 2, and 20.
HIGH_CE_B_RANGE = (7.0e-2, 20.0)
D11B_RANGE = (-10.0, 18.0)
SINGLE_COLUMN_WIDTH_IN = 3.45
THREE_PANEL_HEIGHT_IN = 7.6
# The model resets the cumulative liquid at the mantle coupling depth; the
# CSV stores the forearc series up to that column and the post-coupling
# series after it (the same 80 km definition used by the OGslab model).
# Ambient-mantle mixing endmembers for the mixing figures.
# Ce/B = 10 is the MORB-source mantle average of Marschall et al. (2017).
# The post-coupling mixing uses the depleted DMM (D-DMM) Ce content of
# Workman & Hart (2005); the forearc mixing uses the depleted forearc mantle
# Ce content of Savov et al. (2007). The mantle d11B is not a constant: it
# is the linear regression through the Marianas volcanics data evaluated at
# Ce/B = 10 (see mantle_d11b_from_marianas).
MANTLE_CE_B = 10.0
POST_MANTLE_CE_PPM = 0.421
FOREARC_MANTLE_CE_PPM = 0.02
# Arc and MORB Ce/B-d11B data plotted for comparison; copied into input_data
# from the same source spreadsheets used by make_figure.py in the
# 'Finalizing SA Figs' folder.
ARC_DATA_DIR = ROOT / "input_data"
OTHER_ARC_SUITES = ("El Salvador", "Northern Kamchatka", "Central Honshu")
# Forearc serpentinite clast composition plotted in the original MATLAB
# figure: scatter(0.00065, 14, ...) in IntegratedDehydration21_MarTTest2.
FOREARC_SERP_CE_B = 6.5e-4
FOREARC_SERP_D11B = 14.0


def decimal_log_tick(value: float, position: int) -> str:
    """Format log ticks as compact decimals on the high-Ce/B axis."""
    if value >= 1:
        return f"{value:g}"
    label = f"{value:.3g}"
    return label[1:] if label.startswith("0") else label


def emphasize_x_break(fig, bax) -> None:
    """Add a pale gap behind the brokenaxes diagonal marks."""
    if len(bax.axs) < 2:
        return
    left_box = bax.axs[0].get_position()
    right_box = bax.axs[1].get_position()
    gap = right_box.x0 - left_box.x1
    if gap <= 0:
        return
    band = plt.Rectangle(
        (left_box.x1, left_box.y0),
        gap,
        left_box.height,
        transform=fig.transFigure,
        facecolor="0.94",
        edgecolor="none",
        zorder=0,
    )
    fig.add_artist(band)


def first_artist(artists):
    """Return the first matplotlib artist from a brokenaxes return value."""
    if isinstance(artists, (list, tuple)):
        return first_artist(artists[0])
    return artists


def _excel_col(frame: pd.DataFrame, name: str) -> int:
    """Index of the first column whose header (row 0) equals name."""
    for i, value in enumerate(frame.iloc[0].values):
        if isinstance(value, str) and value.strip() == name:
            return i
    raise KeyError(name)


def _excel_num(frame: pd.DataFrame, i: int) -> pd.Series:
    return pd.to_numeric(frame[i][1:], errors="coerce")


def load_arc_and_morb_data() -> dict:
    """Ce/B and d11B for the arc suites and MORB.

    Same source spreadsheets and column handling as make_figure.py in the
    'Finalizing SA Figs' folder, copied here into input_data.
    """
    out = {}

    d = pd.read_excel(ARC_DATA_DIR / "Marianas_ForFig.xlsx", header=None)
    out["Marianas"] = (_excel_num(d, _excel_col(d, "Ce/B")), _excel_num(d, _excel_col(d, "D11B")))

    d = pd.read_excel(ARC_DATA_DIR / "ElSalvador_ForFig.xlsx", header=None)
    out["El Salvador"] = (_excel_num(d, _excel_col(d, "Ce/B")), _excel_num(d, _excel_col(d, "d11B")))

    d = pd.read_excel(ARC_DATA_DIR / "Kamchatka_ForFig.xlsx", header=None)
    out["Northern Kamchatka"] = (
        _excel_num(d, _excel_col(d, "Ce/B")),
        _excel_num(d, _excel_col(d, "\u03b411B")),
    )

    # MORB sheet is already filtered to Cl/K < 0.09; the first of the two
    # "Ce/B" columns equals Ce/B recomputed from the element columns.
    d = pd.read_excel(ARC_DATA_DIR / "MarschallMORBData_forFig.xlsx", sheet_name="ClK<0.09", header=None)
    ceb_cols = [i for i, v in enumerate(d.iloc[0].values) if isinstance(v, str) and v.strip() == "Ce/B"]
    out["MORB"] = (_excel_num(d, ceb_cols[0]), _excel_num(d, _excel_col(d, "d11B (\u2030)")))

    d = pd.read_excel(ARC_DATA_DIR / "Japan_Boron.xls", header=None)
    ce = _excel_num(d, _excel_col(d, "CE(PPM)"))
    b = _excel_num(d, _excel_col(d, "B(PPM)"))
    out["Central Honshu"] = (ce / b, _excel_num(d, _excel_col(d, "D11B")))

    filtered = {}
    for k, (x, y) in out.items():
        m = x.notna() & y.notna()
        filtered[k] = (x[m].to_numpy(float), y[m].to_numpy(float))
    return filtered


def plot_arc_and_morb(target, arc_data: dict) -> dict:
    """Add MORB, other-arc, and Marianas points; returns legend handles.

    The Marianas symbol matches make_figure.py (pink pentagon); the other
    arc suites share one symbol; MORB matches make_figure.py.
    """
    morb = target.scatter(
        arc_data["MORB"][0],
        arc_data["MORB"][1],
        marker="o",
        s=18,
        facecolors="#B3B3B3",
        edgecolors="#6E6E6E",
        linewidths=0.45,
        alpha=0.6,
        label="MORB",
        zorder=1.5,
    )
    other_x = np.concatenate([arc_data[k][0] for k in OTHER_ARC_SUITES])
    other_y = np.concatenate([arc_data[k][1] for k in OTHER_ARC_SUITES])
    other = target.scatter(
        other_x,
        other_y,
        marker="D",
        s=14,
        facecolors="#7A7A7A",
        edgecolors="#3F3F3F",
        linewidths=0.45,
        alpha=0.9,
        label="Other arcs",
        zorder=1.6,
    )
    marianas = target.scatter(
        arc_data["Marianas"][0],
        arc_data["Marianas"][1],
        marker="p",
        s=24,
        facecolors="#CC79A7",
        edgecolors="#8E4F73",
        linewidths=0.55,
        alpha=0.92,
        label="Marianas volcanics",
        zorder=1.7,
    )
    return {
        "MORB": first_artist(morb),
        "Other arcs": first_artist(other),
        "Marianas volcanics": first_artist(marianas),
    }


def mantle_d11b_from_marianas(arc_data: dict) -> float:
    """Ambient-mantle d11B: the linear regression through the Marianas
    volcanics data (same fit form as make_figure.py) evaluated at Ce/B = 10."""
    x, y = arc_data["Marianas"]
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope * MANTLE_CE_B + intercept)


def mixing_series(
    fluid_b: float,
    fluid_ce: float,
    fluid_d11b: float,
    mantle_ce_ppm: float,
    mantle_d11b: float,
    fractions: np.ndarray,
) -> tuple:
    """Mass-balance mixing between a slab fluid and the ambient mantle.

    fractions is the mass fraction of the fluid component. The mantle B
    content follows from its Ce content and the fixed Ce/B = 10.
    """
    mantle_b = mantle_ce_ppm / MANTLE_CE_B
    b = fractions * fluid_b + (1 - fractions) * mantle_b
    ce = fractions * fluid_ce + (1 - fractions) * mantle_ce_ppm
    d11b = (fractions * fluid_b * fluid_d11b + (1 - fractions) * mantle_b * mantle_d11b) / b
    return ce / b, d11b


def ce_b_is_visible(ce_b: float) -> bool:
    """True when a Ce/B value falls in one of the two displayed x-axis windows."""
    return LOW_CE_B_RANGE[0] <= ce_b <= LOW_CE_B_RANGE[1] or HIGH_CE_B_RANGE[0] <= ce_b <= HIGH_CE_B_RANGE[1]


def fluid_endpoint_is_visible(row: pd.Series) -> bool:
    """Keep only mixing lines whose slab-fluid endmember is visible on the panel."""
    return ce_b_is_visible(row["incremental_ce_b"]) and D11B_RANGE[0] <= row["incremental_d11b"] <= D11B_RANGE[1]


def setup_ce_b_brokenaxes(
    fig,
    subplot_spec,
    show_bottom_xlabel: bool,
    show_bottom_ticks: bool,
    show_top_ticks: bool = False,
):
    """Create one Ce/B-d11B brokenaxes panel with the shared axis styling."""
    log_widths = [
        np.log10(LOW_CE_B_RANGE[1] / LOW_CE_B_RANGE[0]),
        np.log10(HIGH_CE_B_RANGE[1] / HIGH_CE_B_RANGE[0]),
    ]
    bax = brokenaxes(
        xlims=(LOW_CE_B_RANGE, HIGH_CE_B_RANGE),
        ylims=(D11B_RANGE,),
        xscale="log",
        d=0.012,
        wspace=0.08,
        width_ratios=log_widths,
        subplot_spec=subplot_spec,
        fig=fig,
        despine=False,
    )
    for panel, xlims in zip(bax.axs, (LOW_CE_B_RANGE, HIGH_CE_B_RANGE)):
        panel.set_xscale("log")
        panel.set_xlim(xlims)
        panel.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
        panel.xaxis.set_minor_formatter(NullFormatter())
        if show_top_ticks:
            panel.xaxis.tick_top()
            panel.tick_params(
                axis="x",
                which="both",
                bottom=False,
                labelbottom=False,
                top=True,
                labeltop=True,
                pad=2,
            )
        elif show_bottom_ticks:
            panel.xaxis.tick_bottom()
            panel.tick_params(
                axis="x",
                which="both",
                bottom=True,
                labelbottom=True,
                top=False,
                labeltop=False,
                pad=2,
            )
        else:
            panel.tick_params(
                axis="x",
                which="both",
                bottom=False,
                labelbottom=False,
                top=False,
                labeltop=False,
            )

    bax.axs[0].set_xticks([1.0e-4, 1.0e-3])
    bax.axs[0].xaxis.set_major_formatter(LogFormatterMathtext())
    bax.axs[1].set_xticks([0.2, 2.0, 20.0])
    bax.axs[1].xaxis.set_major_formatter(FuncFormatter(decimal_log_tick))
    for panel in bax.axs:
        panel.tick_params(axis="x", pad=2)
    bax.set_ylabel("$\\delta^{11}$B (\u2030)")
    if show_bottom_xlabel:
        bax.set_xlabel("Ce/B", labelpad=7)
    bax.big_ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False, labeltop=False)
    bax.big_ax.set_xticks([])
    bax.big_ax.set_xticklabels([])
    bax.big_ax.yaxis.labelpad = 12

    for handle in bax.diag_handles:
        handle.remove()
    bax.diag_handles.clear()
    bax.draw_diags()
    emphasize_x_break(fig, bax)
    for handle in bax.diag_handles:
        handle.set_linewidth(1.1)
        handle.set_color("0.08")
    for panel in bax.axs:
        if show_top_ticks:
            panel.xaxis.set_ticks_position("top")
            panel.tick_params(
                axis="x",
                which="both",
                bottom=False,
                labelbottom=False,
                top=True,
                labeltop=True,
                pad=2,
            )
        elif show_bottom_ticks:
            panel.xaxis.set_ticks_position("bottom")
            panel.tick_params(
                axis="x",
                which="both",
                bottom=True,
                labelbottom=True,
                top=False,
                labeltop=False,
                pad=2,
            )
        else:
            panel.tick_params(
                axis="x",
                which="both",
                bottom=False,
                labelbottom=False,
                top=False,
                labeltop=False,
            )
    bax.big_ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False, labeltop=False)
    bax.big_ax.set_xticks([])
    bax.big_ax.set_xticklabels([])
    return bax


def plot_cumulative_paths_on_ce_b_panel(bax, output: pd.DataFrame, coupling_col: int) -> tuple:
    """Add forearc and post-coupling cumulative paths to a Ce/B-d11B panel."""
    forearc = output.iloc[: coupling_col + 1].dropna(subset=["cumulative_ce_b", "cumulative_d11b"])
    post_coupling = output.iloc[coupling_col + 1 :].dropna(subset=["cumulative_ce_b", "cumulative_d11b"])
    forearc_line = bax.plot(
        forearc["cumulative_ce_b"],
        forearc["cumulative_d11b"],
        color="#1f77b4",
        linestyle=":",
        linewidth=1.0,
        label="Cumulative fluid path (forearc)",
        zorder=5,
    )
    post_line = bax.plot(
        post_coupling["cumulative_ce_b"],
        post_coupling["cumulative_d11b"],
        color="#1f77b4",
        linewidth=1.35,
        label="Cumulative fluid path (post coupling)",
        zorder=5,
    )
    forearc_final = forearc.iloc[-1]
    post_final = post_coupling.iloc[-1]
    forearc_final_point = bax.scatter(
        [forearc_final["cumulative_ce_b"]],
        [forearc_final["cumulative_d11b"]],
        marker="D",
        s=25,
        facecolors="white",
        edgecolors="0.30",
        linewidths=0.7,
        label="Final cumulative fluid (forearc)",
        zorder=6,
    )
    post_final_point = bax.scatter(
        [post_final["cumulative_ce_b"]],
        [post_final["cumulative_d11b"]],
        marker="D",
        s=25,
        color="0.30",
        edgecolor="white",
        linewidth=0.4,
        label="Final cumulative fluid (post coupling)",
        zorder=6,
    )
    return (
        forearc,
        post_coupling,
        first_artist(forearc_line),
        first_artist(post_line),
        first_artist(forearc_final_point),
        first_artist(post_final_point),
    )


def add_common_context(bax, arc_data: dict) -> dict:
    """Add the comparison data and the forearc serpentinite clast point."""
    handles = plot_arc_and_morb(bax, arc_data)
    serp_point = bax.scatter(
        [FOREARC_SERP_CE_B],
        [FOREARC_SERP_D11B],
        marker="h",
        s=36,
        color="#2840c8",
        edgecolor="white",
        linewidth=0.4,
        label="Forearc serp. clasts",
        zorder=4,
    )
    handles["Forearc serp. clasts"] = first_artist(serp_point)
    return handles


def generate_figure(model_result: ModelResult | None = None, show: bool = False) -> None:
    """Stack the full model panel, incremental mixing demo, and cumulative mixing demo."""
    if model_result is None:
        model_result = run_model("40_S_Marianas")
    output = model_result.output
    coupling_col = model_result.coupling_col
    incremental = output.dropna(
        subset=["incremental_ce_b", "incremental_b_ppm", "incremental_d11b", "slab_top_depth_km"]
    )
    every_other_incremental = incremental.iloc[::2]
    visible_incremental = every_other_incremental[every_other_incremental.apply(fluid_endpoint_is_visible, axis=1)]
    if visible_incremental.empty:
        raise RuntimeError("No every-other incremental fluids have endpoints inside the plotted Ce/B-d11B windows.")

    arc_data = load_arc_and_morb_data()
    mantle_d11b = mantle_d11b_from_marianas(arc_data)
    depth_min = incremental["slab_top_depth_km"].min()
    depth_max = incremental["slab_top_depth_km"].max()
    depth_norm = Normalize(depth_min, depth_max)
    depth_cmap = plt.get_cmap("jet")

    plt.rcParams.update(
        {
            "font.size": 6.5,
            "axes.labelsize": 7.0,
            "legend.fontsize": 5.6,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.minor.width": 0.50,
            "ytick.minor.width": 0.50,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.8,
            "ytick.minor.size": 1.8,
        }
    )

    fig = plt.figure(figsize=(SINGLE_COLUMN_WIDTH_IN, THREE_PANEL_HEIGHT_IN))
    grid = fig.add_gridspec(3, 1, left=0.155, right=0.965, bottom=0.07, top=0.865, hspace=0.0)

    # Panel A: full model-output view.
    bax_full = setup_ce_b_brokenaxes(
        fig,
        grid[0],
        show_bottom_xlabel=False,
        show_bottom_ticks=False,
        show_top_ticks=True,
    )
    context_handles = add_common_context(bax_full, arc_data)
    forearc, post_coupling, forearc_line, post_line, forearc_final, post_final = plot_cumulative_paths_on_ce_b_panel(
        bax_full, output, coupling_col
    )
    bax_full.scatter(
        incremental["incremental_ce_b"],
        incremental["incremental_d11b"],
        c=incremental["slab_top_depth_km"],
        cmap=depth_cmap,
        norm=depth_norm,
        s=5,
        edgecolors="none",
        label="Incremental slab liquids",
        zorder=3,
    )
    bax_full.text(0.00011, 16.7, "A", fontsize=7.5, fontweight="bold")
    fig.legend(
        handles=[
            forearc_line,
            post_line,
            forearc_final,
            post_final,
            context_handles["Marianas volcanics"],
            context_handles["Other arcs"],
            context_handles["MORB"],
        ],
        labels=[
            "Cumulative fluid, forearc",
            "Cumulative fluid, post coupling",
            "Final forearc fluid",
            "Final post-coupling fluid",
            "Marianas volcanics",
            "Other arcs",
            "MORB",
        ],
        loc="upper center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="0.80",
        framealpha=0.9,
        handlelength=1.3,
        handletextpad=0.45,
        columnspacing=0.8,
        labelspacing=0.25,
        borderpad=0.35,
    )

    panel_a_box = grid[0].get_position(fig)
    fig.text(
        0.5 * (panel_a_box.x0 + panel_a_box.x1),
        panel_a_box.y1 + 0.022,
        "Ce/B",
        ha="center",
        va="bottom",
        fontsize=7.0,
    )

    # Panel B: selected incremental fluids, shown as mixing curves only.
    bax_incremental = setup_ce_b_brokenaxes(
        fig,
        grid[1],
        show_bottom_xlabel=False,
        show_bottom_ticks=False,
        show_top_ticks=False,
    )
    add_common_context(bax_incremental, arc_data)
    curve_fractions = np.concatenate(([0.0], np.logspace(-5, 0, 320)))
    for _, row in visible_incremental.iterrows():
        fluid_b = row["incremental_b_ppm"]
        fluid_ce = row["incremental_ce_b"] * fluid_b
        curve_ce_b, curve_d11b = mixing_series(
            fluid_b, fluid_ce, row["incremental_d11b"], POST_MANTLE_CE_PPM, mantle_d11b, curve_fractions
        )
        color = depth_cmap(depth_norm(row["slab_top_depth_km"]))
        bax_incremental.plot(curve_ce_b, curve_d11b, color=color, linewidth=0.35, alpha=0.50, zorder=2.5)
    mantle_point_incremental = bax_incremental.scatter(
        [MANTLE_CE_B],
        [mantle_d11b],
        marker="*",
        s=42,
        color="#2b7a2b",
        edgecolor="white",
        linewidth=0.35,
        zorder=4,
    )
    bax_incremental.text(0.00011, 16.7, "B", fontsize=7.5, fontweight="bold")

    # Panel C: cumulative fluids, shown as mixing curves only.
    bax_cumulative = setup_ce_b_brokenaxes(
        fig,
        grid[2],
        show_bottom_xlabel=True,
        show_bottom_ticks=True,
        show_top_ticks=False,
    )
    add_common_context(bax_cumulative, arc_data)
    endpoint_styles = (
        (forearc.iloc[-1], FOREARC_MANTLE_CE_PPM, ":", "0.55", "Forearc final cumulative fluid"),
        (post_coupling.iloc[-1], POST_MANTLE_CE_PPM, "-", "0.45", "Post-coupling final cumulative fluid"),
    )
    for row, mantle_ce, line_style, line_color, label in endpoint_styles:
        fluid_b = row["cumulative_b_ppm"]
        fluid_ce = row["cumulative_ce_b"] * fluid_b
        fluid_d11b = row["cumulative_d11b"]
        curve_ce_b, curve_d11b = mixing_series(fluid_b, fluid_ce, fluid_d11b, mantle_ce, mantle_d11b, curve_fractions)
        bax_cumulative.plot(curve_ce_b, curve_d11b, color=line_color, linestyle=line_style, linewidth=0.9, zorder=2)
        bax_cumulative.scatter(
            [row["cumulative_ce_b"]],
            [fluid_d11b],
            marker="D",
            s=25,
            facecolors="white" if line_style == ":" else "0.30",
            edgecolors="0.30" if line_style == ":" else "white",
            linewidths=0.7 if line_style == ":" else 0.4,
            zorder=4,
        )
    bax_cumulative.scatter(
        [MANTLE_CE_B],
        [mantle_d11b],
        marker="*",
        s=42,
        color="#2b7a2b",
        edgecolor="white",
        linewidth=0.35,
        zorder=4,
    )
    bax_cumulative.text(0.00011, 16.7, "C", fontsize=7.5, fontweight="bold")

    colorbar_axis = inset_axes(bax_full.axs[1], width="44%", height="4.5%", loc="upper right", borderpad=1.0)
    colorbar = fig.colorbar(
        ScalarMappable(norm=depth_norm, cmap=depth_cmap),
        cax=colorbar_axis,
        orientation="horizontal",
    )
    colorbar.set_label("Slab-top depth (km)", fontsize=5.2, labelpad=0.6)
    colorbar.ax.xaxis.set_label_position("top")
    colorbar.ax.tick_params(labelsize=4.8, width=0.45, length=1.7, pad=0.8)
    colorbar.outline.set_linewidth(0.45)

    for panel in bax_full.axs:
        panel.xaxis.set_ticks_position("top")
        panel.tick_params(
            axis="x",
            which="both",
            bottom=False,
            labelbottom=False,
            top=True,
            labeltop=True,
            pad=2,
        )
    for panel in bax_incremental.axs:
        panel.tick_params(
            axis="x",
            which="both",
            bottom=False,
            labelbottom=False,
            top=False,
            labeltop=False,
        )
    for bax in (bax_full, bax_incremental):
        bax.big_ax.set_xticks([])
        bax.big_ax.set_xticklabels([])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "marianas_model1_ce_b_d11b_three_panel_mixing.png", dpi=600)

    if show:
        plt.show()
    plt.close(fig)

    print("Wrote outputs/marianas_model1_ce_b_d11b_three_panel_mixing.png")


if __name__ == "__main__":
    generate_figure()

