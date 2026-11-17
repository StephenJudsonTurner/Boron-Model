"""
Supplementary Figs. S2-S4.

  S2  residual structural H2O in the S Marianas and SC Chile slabs
  S3  provenance of B in the cumulative slab liquids, for the original and
      alternative initial slab compositions
  S4  residual B and d11B in the S Marianas slab, and the residual B that
      started in each slab layer

Provenance comes from the passive layer tracers carried by slab_model.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from plotting import save_figure
from slab_model import LAYERS, AlternativeProfile, run_model


TWO_COLUMN_WIDTH_IN = 7.2
LAYER_LABELS = {
    "sediment": "Sediment",
    "upper_extrusives": "Upper AOC",
    "lower_extrusives": "Lower AOC",
    "sheeted_dikes": "Dikes",
    "gabbro": "Gabbro",
    "slab_mantle": "Slab mantle",
}
LAYER_COLORS = {
    "sediment": "#8f4fbf",
    "upper_extrusives": "#2f80ed",
    "lower_extrusives": "#00a99d",
    "sheeted_dikes": "#e9a23b",
    "gabbro": "#c84c3f",
    "slab_mantle": "#6b8e23",
}
POSITION_LABEL = "Position relative to slab top (km)"


def plot_residual_h2o(marianas, chile, show=False):
    """Fig. S2."""
    results = [marianas, chile]
    titles = ["A. Original slab compositions\nS Marianas", "B. Original slab compositions\nSC Chile"]
    max_h2o = max(float(np.nanmax(result.residual_h2o)) for result in results)

    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMN_WIDTH_IN, 3.15), sharey=True, constrained_layout=True)
    for ax, result, title in zip(axes, results, titles):
        h2o = np.ma.masked_where(~np.isfinite(result.residual_h2o) | (result.residual_h2o <= 0), result.residual_h2o)
        image = ax.pcolormesh(
            result.x_grid, result.z_grid, h2o, shading="auto", cmap="Blues", vmin=0, vmax=max_h2o, rasterized=True
        )
        ax.axvline(result.coupling_distance_km, color="black", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.set_ylim(-10, 4)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Distance from trench (km)")
        ax.grid(False)
    axes[0].set_ylabel(POSITION_LABEL)
    fig.colorbar(image, ax=axes, label="Residual H2O (wt%)", shrink=0.88)

    save_figure(fig, "FigS2_residual_h2o.png", show=show, dpi=300, bbox_inches="tight")


def plot_cumulative_provenance(cases, show=False):
    """Fig. S3."""
    panels = [
        ("A. Original slab compositions\nS Marianas", cases["marianas_original"]),
        ("B. Original slab compositions\nSC Chile", cases["chile_original"]),
        ("C. Alternative slab composition\nS Marianas path", cases["marianas_alternative"]),
        ("D. Alternative slab composition\nSC Chile path", cases["chile_path_alternative"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(TWO_COLUMN_WIDTH_IN, 5.35), sharey=True, constrained_layout=True)
    axes = axes.ravel()
    for ax, (title, result) in zip(axes, panels):
        fractions = result.cumulative_b_fraction_by_layer
        finite = np.isfinite(fractions).all(axis=0)
        ax.stackplot(
            result.trench_distance_km[finite],
            100 * fractions[:, finite],
            labels=[LAYER_LABELS[layer] for layer in LAYERS],
            colors=[LAYER_COLORS[layer] for layer in LAYERS],
            linewidth=0,
        )
        ax.axvline(result.coupling_distance_km, color="black", linewidth=0.9, linestyle="--", alpha=0.65)
        ax.set_ylim(0, 100)
        ax.grid(True, color="0.88", linewidth=0.6)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Distance from trench (km)")
    axes[0].set_ylabel("Cumulative B provenance (%)")
    axes[2].set_ylabel("Cumulative B provenance (%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

    save_figure(fig, "FigS3_cumulative_b_provenance.png", show=show, dpi=300, bbox_inches="tight")


def residual_b_from_layer(result, layer):
    """Residual B that started in one layer, masked where it is under 1% of the local B."""
    layer_b = result.residual_b_by_layer[LAYERS.index(layer)]
    with np.errstate(invalid="ignore", divide="ignore"):
        fraction = layer_b / result.residual_b
    visible = np.isfinite(fraction) & (layer_b > 0) & (fraction >= 0.01)
    return np.ma.masked_where(~visible, layer_b)


def plot_residual_b_provenance(result, show=False):
    """Fig. S4."""
    total_b = np.ma.masked_where(~np.isfinite(result.residual_b) | (result.residual_b <= 0), result.residual_b)
    d11b = np.ma.masked_where(total_b.mask | ~np.isfinite(result.residual_d11b), result.residual_d11b)

    fig = plt.figure(figsize=(TWO_COLUMN_WIDTH_IN, 8.8), constrained_layout=True)
    grid = fig.add_gridspec(5, 2, height_ratios=[1.0, 0.16, 1.0, 1.0, 1.0])
    axes = np.array([fig.add_subplot(grid[row, col]) for row in (0, 2, 3, 4) for col in (0, 1)])
    for ax in axes[1:]:
        ax.sharex(axes[0])
        ax.sharey(axes[0])

    heading = fig.add_subplot(grid[1, :])
    heading.set_axis_off()
    heading.plot([0, 1], [0.78, 0.78], color="0.2", linewidth=1.0, transform=heading.transAxes)
    heading.text(
        0.5,
        0.20,
        "Tracing B redistribution based on original layer provenance",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        transform=heading.transAxes,
    )

    image = axes[0].pcolormesh(result.x_grid, result.z_grid, total_b, shading="auto", cmap="YlGnBu", rasterized=True)
    axes[0].set_title("Total residual B")
    fig.colorbar(image, ax=axes[0], label="B (ppm)")

    image = axes[1].pcolormesh(result.x_grid, result.z_grid, d11b, shading="auto", cmap="coolwarm", rasterized=True)
    axes[1].set_title("Residual d11B")
    fig.colorbar(image, ax=axes[1], label="d11B")

    # The six layer maps share one logarithmic color scale.
    maps = {layer: residual_b_from_layer(result, layer) for layer in LAYERS}
    values = np.concatenate([m.compressed() for m in maps.values()])
    norm = LogNorm(vmin=max(float(values.min()), 1.0e-6), vmax=float(values.max()))
    for ax, (layer, layer_b) in zip(axes[2:], maps.items()):
        ax.set_title(LAYER_LABELS[layer])
        if layer_b.count():
            image = ax.pcolormesh(
                result.x_grid, result.z_grid, layer_b, shading="auto", cmap="magma", norm=norm, rasterized=True
            )
        else:
            ax.text(0.5, 0.5, "No visible contribution", transform=ax.transAxes, ha="center", va="center", color="0.35")
    fig.colorbar(image, ax=axes[2:].tolist(), label="B (ppm)", location="right")

    for ax in axes:
        ax.axvline(result.coupling_distance_km, color="white", linewidth=0.8, linestyle="--", alpha=0.8)
        ax.set_ylim(-10, 4)
        ax.grid(False)
    axes[0].set_ylabel(POSITION_LABEL)
    fig.text(0.012, 0.32, POSITION_LABEL, rotation="vertical", ha="center", va="center")
    for ax in axes[-2:]:
        ax.set_xlabel("Distance from trench (km)")
    fig.suptitle("Original S Marianas slab composition: residual B provenance", fontweight="bold")

    save_figure(fig, "FigS4_residual_b_provenance.png", show=show, dpi=300, bbox_inches="tight")


def make_figures(cases=None, show=False):
    if cases is None:
        alternative = AlternativeProfile()
        cases = {
            "marianas_original": run_model("S_Marianas"),
            "chile_original": run_model("SC_Chile"),
            "marianas_alternative": run_model("S_Marianas", composition=alternative),
            "chile_path_alternative": run_model("S_Marianas", thermal_path="SC_Chile", composition=alternative),
        }
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    plot_residual_h2o(cases["marianas_original"], cases["chile_original"], show=show)
    plot_cumulative_provenance(cases, show=show)
    plot_residual_b_provenance(cases["marianas_original"], show=show)


if __name__ == "__main__":
    make_figures()
