"""
Fig. 4: Ce/B versus d11B of S Marianas slab liquids, compared with arc lavas,
MORB and Marianas forearc serpentinite clasts.

  a) incremental slab liquids and the cumulative forearc and wedge liquid paths
  b) mixing lines between the ambient mantle and incremental slab liquids
  c) mixing lines between the ambient mantle and the final cumulative forearc
     and wedge liquids

The Ce/B axis is broken between the forearc fluids (~1e-4) and everything else.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, LogLocator, NullFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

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
from slab_model import DATA_DIR, run_model


LOW_CE_B_RANGE = (1.0e-4, 1.0e-3)
# The lower limit cuts off the deepest incremental liquids near Ce/B = 0.06.
HIGH_CE_B_RANGE = (7.0e-2, 20.0)
D11B_RANGE = (-10.0, 18.0)
SINGLE_COLUMN_WIDTH_IN = 3.45
THREE_PANEL_HEIGHT_IN = 7.6

# Ambient mantle end members. Ce/B = 10 is the MORB-source average of
# Marschall et al. (2017). Wedge liquids mix with depleted DMM (Ce from
# Workman and Hart, 2005) and forearc liquids with depleted forearc mantle
# (Marianas forearc clasts). Mantle d11B is where a linear regression through
# the Marianas lavas reaches Ce/B = 10.
MANTLE_CE_B = 10.0
WEDGE_MANTLE_CE_PPM = 0.421
FOREARC_MANTLE_CE_PPM = 0.02

OTHER_ARC_SUITES = ("El Salvador", "Northern Kamchatka", "Central Honshu")
# Representative Marianas forearc serpentinite clast composition.
FOREARC_SERP_CE_B = 6.5e-4
FOREARC_SERP_D11B = 14.0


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


def _excel_col(frame: pd.DataFrame, name: str) -> int:
    """Index of the first column whose header (row 0) equals name."""
    for i, value in enumerate(frame.iloc[0].values):
        if isinstance(value, str) and value.strip() == name:
            return i
    raise KeyError(name)


def _excel_num(frame: pd.DataFrame, i: int) -> pd.Series:
    return pd.to_numeric(frame[i][1:], errors="coerce")


def load_arc_and_morb_data() -> dict:
    """Ce/B and d11B of the arc suites and MORB, read from input_data."""
    out = {}

    d = pd.read_excel(DATA_DIR / "Marianas_ForFig.xlsx", header=None)
    out["Marianas"] = (_excel_num(d, _excel_col(d, "Ce/B")), _excel_num(d, _excel_col(d, "D11B")))

    d = pd.read_excel(DATA_DIR / "ElSalvador_ForFig.xlsx", header=None)
    out["El Salvador"] = (_excel_num(d, _excel_col(d, "Ce/B")), _excel_num(d, _excel_col(d, "d11B")))

    d = pd.read_excel(DATA_DIR / "Kamchatka_ForFig.xlsx", header=None)
    out["Northern Kamchatka"] = (
        _excel_num(d, _excel_col(d, "Ce/B")),
        _excel_num(d, _excel_col(d, "\u03b411B")),
    )

    # MORB sheet is already filtered to Cl/K < 0.09; the first of the two
    # "Ce/B" columns equals Ce/B recomputed from the element columns.
    d = pd.read_excel(DATA_DIR / "MarschallMORBData_forFig.xlsx", sheet_name="ClK<0.09", header=None)
    ceb_cols = [i for i, v in enumerate(d.iloc[0].values) if isinstance(v, str) and v.strip() == "Ce/B"]
    out["MORB"] = (_excel_num(d, ceb_cols[0]), _excel_num(d, _excel_col(d, "d11B (\u2030)")))

    d = pd.read_excel(DATA_DIR / "Japan_Boron.xls", header=None)
    ce = _excel_num(d, _excel_col(d, "CE(PPM)"))
    b = _excel_num(d, _excel_col(d, "B(PPM)"))
    out["Central Honshu"] = (ce / b, _excel_num(d, _excel_col(d, "D11B")))

    filtered = {}
    for k, (x, y) in out.items():
        m = x.notna() & y.notna()
        filtered[k] = (x[m].to_numpy(float), y[m].to_numpy(float))
    return filtered


def plot_arc_and_morb(target, arc_data: dict) -> dict:
    """Add MORB, other-arc and Marianas points; returns legend handles."""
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
        label="Other arc transects",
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
        label="Marianas lavas",
        zorder=1.7,
    )
    return {
        "MORB": first_artist(morb),
        "Other arc transects": first_artist(other),
        "Marianas lavas": first_artist(marianas),
    }


def mantle_d11b_from_marianas(arc_data: dict) -> float:
    """Ambient mantle d11B: linear regression through the Marianas lavas at Ce/B = 10."""
    x, y = arc_data["Marianas"]
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope * MANTLE_CE_B + intercept)


def mixing_line(liquid_b, liquid_ce, liquid_d11b, mantle_ce_ppm, mantle_d11b, fractions):
    """
    Two-component mixing between a slab liquid and ambient mantle.

    fractions is the mass fraction of liquid. Mantle B follows from its Ce
    content and Ce/B = 10; d11B of the mixture is weighted by B.
    """
    mantle_b = mantle_ce_ppm / MANTLE_CE_B
    b = fractions * liquid_b + (1 - fractions) * mantle_b
    ce = fractions * liquid_ce + (1 - fractions) * mantle_ce_ppm
    d11b = (fractions * liquid_b * liquid_d11b + (1 - fractions) * mantle_b * mantle_d11b) / b
    return ce / b, d11b


def ce_b_is_visible(ce_b: float) -> bool:
    """True when a Ce/B value falls in one of the two displayed x-axis windows."""
    return LOW_CE_B_RANGE[0] <= ce_b <= LOW_CE_B_RANGE[1] or HIGH_CE_B_RANGE[0] <= ce_b <= HIGH_CE_B_RANGE[1]


def liquid_is_visible(row: pd.Series) -> bool:
    """Keep only mixing lines whose slab liquid end member plots inside the panel."""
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
    bax.set_ylabel(D11B_LABEL)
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


def plot_cumulative_paths(bax, liquids: pd.DataFrame, coupling_col: int) -> tuple:
    """Add the forearc and wedge cumulative liquid paths to a Ce/B-d11B panel."""
    forearc = liquids.iloc[: coupling_col + 1].dropna(subset=["cumulative_ce_b", "cumulative_d11b"])
    wedge = liquids.iloc[coupling_col + 1 :].dropna(subset=["cumulative_ce_b", "cumulative_d11b"])
    forearc_line = bax.plot(
        forearc["cumulative_ce_b"],
        forearc["cumulative_d11b"],
        color="#1f77b4",
        linestyle=":",
        linewidth=1.0,
        label=FOREARC_PATH_LABEL,
        zorder=5,
    )
    wedge_line = bax.plot(
        wedge["cumulative_ce_b"],
        wedge["cumulative_d11b"],
        color="#1f77b4",
        linewidth=1.35,
        label=WEDGE_PATH_LABEL,
        zorder=5,
    )
    forearc_final = forearc.iloc[-1]
    wedge_final = wedge.iloc[-1]
    forearc_final_point = bax.scatter(
        [forearc_final["cumulative_ce_b"]],
        [forearc_final["cumulative_d11b"]],
        marker="D",
        s=25,
        facecolors="white",
        edgecolors="0.30",
        linewidths=0.7,
        label=FOREARC_FINAL_LABEL,
        zorder=6,
    )
    wedge_final_point = bax.scatter(
        [wedge_final["cumulative_ce_b"]],
        [wedge_final["cumulative_d11b"]],
        marker="D",
        s=25,
        color="0.30",
        edgecolor="white",
        linewidth=0.4,
        label=WEDGE_FINAL_LABEL,
        zorder=6,
    )
    return (
        forearc,
        wedge,
        first_artist(forearc_line),
        first_artist(wedge_line),
        first_artist(forearc_final_point),
        first_artist(wedge_final_point),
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


def make_figure(result=None, show=False):
    if result is None:
        result = run_model("S_Marianas")
    liquids = result.liquids
    coupling_col = result.coupling_col
    incremental = liquids.dropna(
        subset=["incremental_ce_b", "incremental_b_ppm", "incremental_d11b", "slab_top_depth_km"]
    )
    every_other_incremental = incremental.iloc[::2]
    visible_incremental = every_other_incremental[every_other_incremental.apply(liquid_is_visible, axis=1)]
    if visible_incremental.empty:
        raise RuntimeError("No incremental liquids plot inside the Ce/B-d11B axis limits.")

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

    # a) Model liquids.
    bax_full = setup_ce_b_brokenaxes(
        fig,
        grid[0],
        show_bottom_xlabel=False,
        show_bottom_ticks=False,
        show_top_ticks=True,
    )
    context_handles = add_common_context(bax_full, arc_data)
    forearc, wedge, forearc_line, wedge_line, forearc_final, wedge_final = plot_cumulative_paths(
        bax_full, liquids, coupling_col
    )
    bax_full.scatter(
        incremental["incremental_ce_b"],
        incremental["incremental_d11b"],
        c=incremental["slab_top_depth_km"],
        cmap=depth_cmap,
        norm=depth_norm,
        s=5,
        edgecolors="none",
        label=INCREMENTAL_LABEL,
        zorder=3,
    )
    bax_full.text(0.00011, 16.7, "a)", fontsize=7.5)
    fig.legend(
        handles=[
            forearc_line,
            wedge_line,
            forearc_final,
            wedge_final,
            context_handles["Marianas lavas"],
            context_handles["Forearc serp. clasts"],
            context_handles["Other arc transects"],
            context_handles["MORB"],
        ],
        labels=[
            FOREARC_PATH_LABEL,
            WEDGE_PATH_LABEL,
            FOREARC_FINAL_LABEL,
            WEDGE_FINAL_LABEL,
            "Marianas lavas",
            "Forearc serp. clasts",
            "Other arc transects",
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

    # b) Mixing lines to every other incremental liquid.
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
        liquid_b = row["incremental_b_ppm"]
        liquid_ce = row["incremental_ce_b"] * liquid_b
        curve_ce_b, curve_d11b = mixing_line(
            liquid_b, liquid_ce, row["incremental_d11b"], WEDGE_MANTLE_CE_PPM, mantle_d11b, curve_fractions
        )
        color = depth_cmap(depth_norm(row["slab_top_depth_km"]))
        bax_incremental.plot(curve_ce_b, curve_d11b, color=color, linewidth=0.35, alpha=0.50, zorder=2.5)
    bax_incremental.scatter(
        [MANTLE_CE_B],
        [mantle_d11b],
        marker="*",
        s=42,
        color="#2b7a2b",
        edgecolor="white",
        linewidth=0.35,
        zorder=4,
    )
    bax_incremental.text(0.00011, 16.7, "b)", fontsize=7.5)

    # c) Mixing lines to the final cumulative forearc and wedge liquids.
    bax_cumulative = setup_ce_b_brokenaxes(
        fig,
        grid[2],
        show_bottom_xlabel=True,
        show_bottom_ticks=True,
        show_top_ticks=False,
    )
    add_common_context(bax_cumulative, arc_data)
    endpoint_styles = (
        (forearc.iloc[-1], FOREARC_MANTLE_CE_PPM, ":", "0.55"),
        (wedge.iloc[-1], WEDGE_MANTLE_CE_PPM, "-", "0.45"),
    )
    for row, mantle_ce, line_style, line_color in endpoint_styles:
        liquid_b = row["cumulative_b_ppm"]
        liquid_ce = row["cumulative_ce_b"] * liquid_b
        liquid_d11b = row["cumulative_d11b"]
        curve_ce_b, curve_d11b = mixing_line(liquid_b, liquid_ce, liquid_d11b, mantle_ce, mantle_d11b, curve_fractions)
        bax_cumulative.plot(curve_ce_b, curve_d11b, color=line_color, linestyle=line_style, linewidth=0.9, zorder=2)
        bax_cumulative.scatter(
            [row["cumulative_ce_b"]],
            [liquid_d11b],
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
    bax_cumulative.text(0.00011, 16.7, "c)", fontsize=7.5)

    colorbar_axis = inset_axes(bax_full.axs[1], width="44%", height="4.5%", loc="upper right", borderpad=1.0)
    colorbar = fig.colorbar(
        ScalarMappable(norm=depth_norm, cmap=depth_cmap),
        cax=colorbar_axis,
        orientation="horizontal",
    )
    colorbar.set_label(DEPTH_COLORBAR_LABEL, fontsize=4.8, labelpad=0.6)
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

    save_figure(fig, "Fig4_ce_b_d11b_mixing.png", show=show, dpi=600)


if __name__ == "__main__":
    make_figure()
