"""
Generate B provenance figures for the original and alternative slab compositions.

This script is the companion to make_d11b_OGslab_ALTslab_comparison.py. It uses the same
self-contained input_data/ folder and only produces the provenance-focused
figures requested for the supplement:

1. A four-panel cumulative B provenance figure:
   - top row: original slab compositions for S Marianas and SC Chile,
   - bottom row: alternative slab composition on the same two P-T paths.

2. A residual B provenance map for the original S Marianas composition only.

3. A two-panel residual H2O map for the original S Marianas and SC Chile
   compositions.

The provenance tracers are passive. They do not change the B transport model;
they only keep track of the slab layer in which each unit of B originally
resided before dehydration and fluid-rock exchange.

Run with ``python make_b_provenance_figures.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from make_d11b_OGslab_ALTslab_comparison import (
    StepProfile,
    build_grids,
    cumulative_concentration,
    h2o_capacity_interpolator,
    interpolate_h2o_capacity,
    jarrard_altered_crust,
    layer_depths,
    load_slab_params,
    load_van_keken_paths,
    nearest_index,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
TWO_COLUMN_WIDTH_IN = 7.2


SOURCE_NAMES = ("sediment", "upper_aoc", "lower_aoc", "dikes", "gabbro", "slab_mantle")
SOURCE_LABELS = {
    "sediment": "Sediment",
    "upper_aoc": "Upper AOC",
    "lower_aoc": "Lower AOC",
    "dikes": "Dikes",
    "gabbro": "Gabbro",
    "slab_mantle": "Slab mantle",
}
SOURCE_COLORS = {
    "sediment": "#8f4fbf",
    "upper_aoc": "#2f80ed",
    "lower_aoc": "#00a99d",
    "dikes": "#e9a23b",
    "gabbro": "#c84c3f",
    "slab_mantle": "#6b8e23",
}


@dataclass
class ProvenanceResult:
    """Model output needed for provenance plotting."""

    label: str
    scenario: str
    parameter_slab: str
    path_slab: str
    trench_distance_km: np.ndarray
    x_grid: np.ndarray
    z_grid: np.ndarray
    coupling_col: int
    coupling_distance_km: float
    residual_h2o_wt: np.ndarray
    residual_b_ppm: np.ndarray
    residual_d11b: np.ndarray
    residual_b_by_source_ppm: np.ndarray
    cumulative_b_ppm: np.ndarray
    cumulative_b_by_source_ppm: np.ndarray
    cumulative_fraction_by_source: np.ndarray


def safe_fraction(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide arrays and return NaN where the denominator is absent or zero."""
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=float),
        where=np.isfinite(denominator) & (denominator != 0),
    )


def cumulative_isotope(
    isotopes: np.ndarray,
    b_concentration: np.ndarray,
    masses: np.ndarray,
    cumulative_b: np.ndarray,
) -> np.ndarray:
    """Fluid-mass and B-concentration weighted cumulative isotope composition."""
    cumulative_mass = np.cumsum(np.where(np.isnan(masses), 0.0, masses))
    out = np.full_like(isotopes, np.nan, dtype=float)
    for col in range(1, len(isotopes)):
        if not np.isnan(isotopes[col]) and np.isnan(out[col - 1]):
            out[col] = isotopes[col]
        elif np.isnan(isotopes[col]) and not np.isnan(out[col - 1]):
            out[col] = out[col - 1]
        elif not np.isnan(isotopes[col]) and not np.isnan(out[col - 1]):
            out[col] = (
                (cumulative_mass[col - 1] / cumulative_mass[col]) * out[col - 1] * cumulative_b[col - 1]
                + (masses[col] / cumulative_mass[col]) * isotopes[col] * b_concentration[col]
            ) / cumulative_b[col]
    return out


def source_row_slices(rows: dict[str, int]) -> dict[str, slice]:
    """Return row slices for each original slab source layer."""
    return {
        "sediment": slice(rows["sediment_base"], rows["slab_top"] + 1),
        "upper_aoc": slice(rows["upper_crust_base"], rows["sediment_base"]),
        "lower_aoc": slice(rows["lower_crust_base"], rows["upper_crust_base"]),
        "dikes": slice(rows["dike_base"], rows["lower_crust_base"]),
        "gabbro": slice(rows["gabbro_base"], rows["dike_base"]),
        "slab_mantle": slice(rows["mantle_base"], rows["gabbro_base"]),
    }


def assign_original_b_and_isotopes(
    b_total_ppm: np.ndarray,
    d11b: np.ndarray,
    b_by_source_ppm: np.ndarray,
    params,
    crust,
    rows: dict[str, int],
) -> None:
    """
    Assign the original slab B and d11B structure.

    Sediment B comes from the hard-coded incoming sediment composition for each
    slab. Altered crust, dike, and gabbro B are estimated from K2O using the
    same linear K2O-B relation as the original model. The isotope values are the
    original simplified layer assignments:
    sediment 0, altered crust 1.2, dikes and gabbro 5, and shallow slab mantle
    20.
    """
    dike_k2o_wt = 0.014
    gabbro_k2o_wt = 0.06

    def b_from_k2o(k2o_wt: float) -> float:
        return k2o_wt * 41.127 + 2.336

    b_values = {
        "sediment": params.sediment_b_ppm,
        "upper_aoc": b_from_k2o(crust.upper_k2o_wt),
        "lower_aoc": b_from_k2o(crust.lower_k2o_wt),
        "dikes": b_from_k2o(dike_k2o_wt),
        "gabbro": b_from_k2o(gabbro_k2o_wt),
        "slab_mantle": 10.0,
    }
    d11b_values = {
        "sediment": 0.0,
        "upper_aoc": 1.2,
        "lower_aoc": 1.2,
        "dikes": 5.0,
        "gabbro": 5.0,
        "slab_mantle": 20.0,
    }

    for source_index, source_name in enumerate(SOURCE_NAMES):
        layer_rows = source_row_slices(rows)[source_name]
        b_by_source_ppm[source_index, layer_rows, 0] = b_values[source_name]
        d11b[layer_rows, 0] = d11b_values[source_name]

    b_total_ppm[:, 0] = b_by_source_ppm[:, :, 0].sum(axis=0)


def assign_alternative_b_and_isotopes(
    b_total_ppm: np.ndarray,
    d11b: np.ndarray,
    b_by_source_ppm: np.ndarray,
    z_grid: np.ndarray,
    rows: dict[str, int],
    profile: StepProfile,
) -> None:
    """
    Assign the imposed depth profile while preserving source-layer tracers.

    The B concentration and isotope composition are imposed by depth, but each
    cell still carries a provenance label for its original slab layer. This
    lets the stack plots answer where the final fluid B originally came from.
    """
    depth_below_slab_top_km = -z_grid[:, 0]
    profile_b_ppm, profile_d11b = profile.values_at_depth(depth_below_slab_top_km)

    for source_index, source_name in enumerate(SOURCE_NAMES):
        layer_rows = source_row_slices(rows)[source_name]
        b_by_source_ppm[source_index, layer_rows, 0] = profile_b_ppm[layer_rows]
        d11b[layer_rows, 0] = profile_d11b[layer_rows]

    b_total_ppm[:, 0] = b_by_source_ppm[:, :, 0].sum(axis=0)


def build_h2o_grid(params, crust, rows: dict[str, int], temperature_grid: np.ndarray, pressure_grid: np.ndarray):
    """
    Build the residual H2O, K2O, and phengite grids before B transport.

    Pelite, MORB, and depleted mantle capacity tables set the maximum
    structural H2O. Phengite is parameterized from K2O rather than solved as a
    phase mode; its H2O contribution is added to the layer capacity where
    appropriate.
    """
    dmm_h2o = interpolate_h2o_capacity(h2o_capacity_interpolator("HackerDMM2.xls"), pressure_grid, temperature_grid)
    morb_h2o = interpolate_h2o_capacity(h2o_capacity_interpolator("SchmidtMORBMod.xls"), pressure_grid, temperature_grid)
    pelite_h2o = interpolate_h2o_capacity(h2o_capacity_interpolator("HackerPelite2.xls"), pressure_grid, temperature_grid)

    h2o_in_phengite = 0.04
    k2o_in_phengite = 0.09
    dike_h2o_max_wt = 1.5
    gabbro_h2o_max_wt = 0.5
    dike_k2o_wt = 0.014
    gabbro_k2o_wt = 0.06

    h2o = np.zeros_like(temperature_grid)
    k2o = np.zeros_like(temperature_grid)
    phengite = np.zeros_like(temperature_grid)

    for row in range(rows["slab_top"] + 1):
        for col in range(temperature_grid.shape[1]):
            if row >= rows["sediment_base"]:
                h2o[row, col] = max(pelite_h2o[row, col] - 1.5, 0.0)
                k2o[row, col] = np.clip(
                    (-0.1224 * temperature_grid[row, col] + 104.04) * 0.09,
                    0.0,
                    params.sediment_k2o_wt,
                )
                phengite[row, col] = 100 * k2o_in_phengite * k2o[row, col]
                h2o[row, col] = min(h2o[row, col] + h2o_in_phengite * phengite[row, col], params.sediment_h2o_wt)
            elif row >= rows["upper_crust_base"]:
                k2o[row, col] = crust.upper_k2o_wt
                phengite[row, col] = 100 * k2o_in_phengite * k2o[row, col]
                h2o[row, col] = min(
                    max(morb_h2o[row, col] - 0.08, 0.0) + h2o_in_phengite * phengite[row, col],
                    crust.upper_h2o_max_wt,
                )
            elif row >= rows["lower_crust_base"]:
                k2o[row, col] = crust.lower_k2o_wt
                phengite[row, col] = 100 * k2o_in_phengite * k2o[row, col]
                h2o[row, col] = min(
                    max(morb_h2o[row, col] - 0.08, 0.0) + h2o_in_phengite * phengite[row, col],
                    crust.lower_h2o_max_wt,
                )
            elif row >= rows["dike_base"]:
                k2o[row, col] = dike_k2o_wt
                phengite[row, col] = 100 * k2o_in_phengite * k2o[row, col]
                h2o[row, col] = min(
                    max(morb_h2o[row, col] - 0.08, 0.0) + h2o_in_phengite * phengite[row, col],
                    dike_h2o_max_wt,
                )
            elif row >= rows["gabbro_base"]:
                k2o[row, col] = gabbro_k2o_wt
                phengite[row, col] = 100 * k2o_in_phengite * k2o[row, col]
                h2o[row, col] = min(
                    max(morb_h2o[row, col] - 0.08, 0.0) + h2o_in_phengite * phengite[row, col],
                    gabbro_h2o_max_wt,
                )
            elif row >= rows["mantle_base"]:
                h2o[row, col] = min(dmm_h2o[row, col], 3.0)

            if col > 0:
                if h2o[row, col] > h2o[row, col - 1]:
                    h2o[row, col] = h2o[row, col - 1]
                if h2o[row, col] > h2o[row, col - 1] - 0.1:
                    h2o[row, col] = h2o[row, col - 1]

    return h2o, k2o, phengite


def run_provenance_model(
    label: str,
    scenario: str,
    parameter_slab: str,
    path_slab: str,
    starting_profile: StepProfile | None = None,
    coupling_depth_km: float = 80.0,
) -> ProvenanceResult:
    """Run the dehydration model while tracking B provenance by source layer."""
    params = load_slab_params(parameter_slab)
    path_params = load_slab_params(path_slab)
    path_points = load_van_keken_paths(path_params.name, path_params.sediment_thickness_for_path_remap_km)
    crust = jarrard_altered_crust(params)
    depths = layer_depths(params, crust)

    x_grid, z_grid, temperature_grid, pressure_grid, slab_depth_grid = build_grids(path_points)
    n_rows, n_cols = z_grid.shape

    rows = {
        "slab_top": nearest_index(z_grid[:, 0], 0.0),
        "sediment_base": nearest_index(z_grid[:, 0], -depths.sediment_base),
        "upper_crust_base": nearest_index(z_grid[:, 0], -depths.upper_crust_base),
        "lower_crust_base": nearest_index(z_grid[:, 0], -depths.lower_crust_base),
        "dike_base": nearest_index(z_grid[:, 0], -depths.dike_base),
        "gabbro_base": nearest_index(z_grid[:, 0], -depths.gabbro_base),
        "mantle_base": nearest_index(z_grid[:, 0], -depths.mantle_base),
    }
    rows["reaction_base"] = rows["mantle_base"]
    coupling_col = nearest_index(slab_depth_grid[rows["slab_top"], :], -coupling_depth_km)

    h2o, k2o, phengite = build_h2o_grid(params, crust, rows, temperature_grid, pressure_grid)
    h2o_loss = np.zeros_like(h2o)
    solid_mass = np.ones_like(h2o)

    delta_b = -10.69 * (1000 / (temperature_grid + 273.15)) + 3.88
    b_kd = 0.011 * (1 - phengite * 0.01) + 0.72 * phengite * 0.01

    b_total_ppm = np.zeros_like(temperature_grid)
    d11b = np.zeros_like(temperature_grid)
    b_by_source_ppm = np.zeros((len(SOURCE_NAMES), n_rows, n_cols), dtype=float)
    if starting_profile is None:
        assign_original_b_and_isotopes(b_total_ppm, d11b, b_by_source_ppm, params, crust, rows)
    else:
        assign_alternative_b_and_isotopes(b_total_ppm, d11b, b_by_source_ppm, z_grid, rows, starting_profile)

    incremental_fluid_mass = np.full(n_cols, np.nan)
    incremental_b = np.full(n_cols, np.nan)
    incremental_d11b = np.full(n_cols, np.nan)
    incremental_b_by_source = np.full((len(SOURCE_NAMES), n_cols), np.nan)

    h2o_in_phengite = 0.04
    k2o_in_phengite = 0.09
    n_reacting_rows = rows["slab_top"] - rows["reaction_base"]

    for col in range(1, n_cols):
        liquid_mass = 0.0
        liquid_b = 0.0
        liquid_d11b = np.nan
        liquid_b_by_source = np.zeros(len(SOURCE_NAMES), dtype=float)

        for layer_index in range(n_reacting_rows + 1):
            row = rows["reaction_base"] + layer_index
            liquid_mass_in = liquid_mass
            h2o_loss[row, col] = h2o[row, col - 1] - h2o[row, col]
            liquid_mass += 0.01 * h2o_loss[row, col]

            total_mass = liquid_mass_in + solid_mass[row, col - 1]
            fluid_fraction_after = liquid_mass / total_mass
            fluid_fraction_before = liquid_mass_in / total_mass

            if fluid_fraction_before > 0:
                bulk_b = fluid_fraction_before * liquid_b + (1 - fluid_fraction_before) * b_total_ppm[row, col - 1]
                bulk_b_by_source = (
                    fluid_fraction_before * liquid_b_by_source
                    + (1 - fluid_fraction_before) * b_by_source_ppm[:, row, col - 1]
                )
                bulk_k2o = (1 - fluid_fraction_before) * k2o[row, col - 1]
                if bulk_b > 0:
                    bulk_d11b = (
                        fluid_fraction_before * liquid_b * liquid_d11b
                        + (1 - fluid_fraction_before) * b_total_ppm[row, col - 1] * d11b[row, col - 1]
                    ) / bulk_b
                else:
                    bulk_d11b = liquid_d11b
            else:
                bulk_b = b_total_ppm[row, col - 1]
                bulk_b_by_source = b_by_source_ppm[:, row, col - 1].copy()
                bulk_k2o = k2o[row, col - 1]
                bulk_d11b = d11b[row, col - 1]

            if fluid_fraction_after > 0:
                f = fluid_fraction_after
                old_bulk_phengite = k2o_in_phengite * bulk_k2o
                liquid_mass = f * total_mass
                solid_mass[row, col:] = (1 - f) * total_mass
                phengite[row, col:] = 100 * old_bulk_phengite * total_mass / solid_mass[row, col]

                phengite_h2o_change = h2o_in_phengite * (
                    phengite[row, col - 1] * solid_mass[row, col - 1] - phengite[row, col] * solid_mass[row, col]
                )
                h2o[row, col:] = h2o[row, col:] - phengite_h2o_change
                if h2o[row, col] < 0:
                    h2o[row, col:] = 0.0
                h2o_loss[row, col] = h2o[row, col - 1] - h2o[row, col]
                b_kd[row, col:] = 0.011 * (1 - 0.01 * phengite[row, col]) + 0.72 * 0.01 * phengite[row, col]

                liquid_b = (bulk_b / f) * (1 - (1 - f) ** (1 / b_kd[row, col]))
                residual_b = (bulk_b - f * liquid_b) / (1 - f)
                d11b[row, col] = (bulk_b * bulk_d11b + f * liquid_b * delta_b[row, col]) / (
                    f * liquid_b + residual_b - f * residual_b
                )
                liquid_d11b = d11b[row, col] - delta_b[row, col]

                if bulk_b > 0:
                    source_fraction = bulk_b_by_source / bulk_b
                    liquid_b_by_source = source_fraction * liquid_b
                    b_by_source_ppm[:, row, col] = source_fraction * residual_b
                else:
                    liquid_b_by_source[:] = 0.0
                    b_by_source_ppm[:, row, col] = 0.0

                b_total_ppm[row, col] = residual_b
            else:
                b_total_ppm[row, col] = bulk_b
                b_by_source_ppm[:, row, col] = bulk_b_by_source
                d11b[row, col] = np.round(bulk_d11b, 8)
                k2o[row, col] = np.round(bulk_k2o, 8)

        incremental_fluid_mass[col] = liquid_mass
        incremental_b[col] = liquid_b
        incremental_d11b[col] = liquid_d11b
        incremental_b_by_source[:, col] = liquid_b_by_source

    cumulative_b_all = cumulative_concentration(incremental_b, incremental_fluid_mass)
    cumulative_b_by_source_all = np.vstack(
        [cumulative_concentration(incremental_b_by_source[i], incremental_fluid_mass) for i in range(len(SOURCE_NAMES))]
    )

    # The post-coupling cumulative fluid is reset at the coupling depth, which
    # is the comparison used for the arcward cumulative-fluid compositions.
    cumulative_mass = np.cumsum(np.where(np.isnan(incremental_fluid_mass), 0.0, incremental_fluid_mass))
    post_mass = cumulative_mass - cumulative_mass[coupling_col - 1]
    post_b = np.full(n_cols, np.nan)
    post_b_by_source = np.full((len(SOURCE_NAMES), n_cols), np.nan)
    post_b[coupling_col - 1] = 0.0
    post_b_by_source[:, coupling_col - 1] = 0.0

    for col in range(coupling_col, n_cols):
        with np.errstate(invalid="ignore", divide="ignore"):
            post_b[col] = post_b[col - 1] * post_mass[col - 1] / post_mass[col] + (
                incremental_b[col] * incremental_fluid_mass[col] / post_mass[col]
            )
            post_b_by_source[:, col] = post_b_by_source[:, col - 1] * post_mass[col - 1] / post_mass[col] + (
                incremental_b_by_source[:, col] * incremental_fluid_mass[col] / post_mass[col]
            )
        if np.isnan(post_b[col]):
            post_b[col] = post_b[col - 1]
        missing_sources = np.isnan(post_b_by_source[:, col])
        post_b_by_source[missing_sources, col] = post_b_by_source[missing_sources, col - 1]

    cumulative_b = np.r_[cumulative_b_all[: coupling_col + 1], post_b[coupling_col + 1 :]]
    cumulative_b_by_source = np.vstack(
        [
            np.r_[cumulative_b_by_source_all[i, : coupling_col + 1], post_b_by_source[i, coupling_col + 1 :]]
            for i in range(len(SOURCE_NAMES))
        ]
    )
    cumulative_fraction = safe_fraction(cumulative_b_by_source, cumulative_b)

    return ProvenanceResult(
        label=label,
        scenario=scenario,
        parameter_slab=params.name,
        path_slab=path_params.name,
        trench_distance_km=x_grid[0, :],
        x_grid=x_grid,
        z_grid=z_grid,
        coupling_col=coupling_col,
        coupling_distance_km=float(x_grid[0, coupling_col]),
        residual_h2o_wt=h2o,
        residual_b_ppm=b_total_ppm,
        residual_d11b=d11b,
        residual_b_by_source_ppm=b_by_source_ppm,
        cumulative_b_ppm=cumulative_b,
        cumulative_b_by_source_ppm=cumulative_b_by_source,
        cumulative_fraction_by_source=cumulative_fraction,
    )


def plot_cumulative_provenance(results: list[ProvenanceResult], show: bool) -> None:
    """Plot cumulative B provenance fractions for the four requested scenarios."""
    labels = [SOURCE_LABELS[name] for name in SOURCE_NAMES]
    colors = [SOURCE_COLORS[name] for name in SOURCE_NAMES]
    titles = [
        "A. Original slab compositions\nS Marianas",
        "B. Original slab compositions\nSC Chile",
        "C. Alternative slab composition\nS Marianas path",
        "D. Alternative slab composition\nSC Chile path",
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(TWO_COLUMN_WIDTH_IN, 5.35),
        sharey=True,
        constrained_layout=True,
    )
    axes = axes.ravel()
    for ax, result, title in zip(axes, results, titles):
        finite = np.isfinite(result.cumulative_fraction_by_source).all(axis=0)
        ax.stackplot(
            result.trench_distance_km[finite],
            100 * result.cumulative_fraction_by_source[:, finite],
            labels=labels,
            colors=colors,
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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "cumulative_b_provenance_four_panel.png", dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def source_map_data(result: ProvenanceResult, source_name: str) -> np.ma.MaskedArray:
    """Return residual B from one source, clipped where it contributes less than 1%."""
    source_index = SOURCE_NAMES.index(source_name)
    source_b = result.residual_b_by_source_ppm[source_index]
    source_fraction = safe_fraction(source_b, result.residual_b_ppm)
    visible = np.isfinite(source_b) & np.isfinite(source_fraction) & (source_b > 0) & (source_fraction >= 0.01)
    return np.ma.masked_where(~visible, source_b)


def draw_source_map(
    ax,
    result: ProvenanceResult,
    source_name: str,
    mapped: np.ma.MaskedArray,
    norm: LogNorm,
):
    """Draw one source map using the common scale for the provenance block."""
    if mapped.count() == 0:
        ax.text(0.5, 0.5, "No visible contribution", transform=ax.transAxes, ha="center", va="center", color="0.35")
        ax.set_title(SOURCE_LABELS[source_name])
        return None

    image = ax.pcolormesh(
        result.x_grid,
        result.z_grid,
        mapped,
        shading="auto",
        cmap="magma",
        norm=norm,
        rasterized=True,
    )
    ax.set_title(SOURCE_LABELS[source_name])
    return image


def plot_residual_b_provenance_maps(result: ProvenanceResult, show: bool) -> None:
    """Plot total residual B, residual d11B, and source-resolved residual B maps."""
    total_b = np.ma.masked_where(~np.isfinite(result.residual_b_ppm) | (result.residual_b_ppm <= 0), result.residual_b_ppm)
    residual_d11b = np.ma.masked_where(total_b.mask | ~np.isfinite(result.residual_d11b), result.residual_d11b)

    fig = plt.figure(figsize=(TWO_COLUMN_WIDTH_IN, 8.8), constrained_layout=True)
    grid = fig.add_gridspec(5, 2, height_ratios=[1.0, 0.16, 1.0, 1.0, 1.0])
    axes = np.array(
        [
            fig.add_subplot(grid[0, 0]),
            fig.add_subplot(grid[0, 1]),
            fig.add_subplot(grid[2, 0]),
            fig.add_subplot(grid[2, 1]),
            fig.add_subplot(grid[3, 0]),
            fig.add_subplot(grid[3, 1]),
            fig.add_subplot(grid[4, 0]),
            fig.add_subplot(grid[4, 1]),
        ]
    )
    for ax in axes[1:]:
        ax.sharex(axes[0])
        ax.sharey(axes[0])

    provenance_heading = fig.add_subplot(grid[1, :])
    provenance_heading.set_axis_off()
    provenance_heading.plot([0, 1], [0.78, 0.78], color="0.2", linewidth=1.0, transform=provenance_heading.transAxes)
    provenance_heading.text(
        0.5,
        0.20,
        "Tracing B redistribution based on original layer provenance",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        transform=provenance_heading.transAxes,
    )

    b_image = axes[0].pcolormesh(
        result.x_grid,
        result.z_grid,
        total_b,
        shading="auto",
        cmap="YlGnBu",
        rasterized=True,
    )
    axes[0].set_title("Total residual B")
    fig.colorbar(b_image, ax=axes[0], label="B (ppm)")

    isotope_image = axes[1].pcolormesh(
        result.x_grid,
        result.z_grid,
        residual_d11b,
        shading="auto",
        cmap="coolwarm",
        rasterized=True,
    )
    axes[1].set_title("Residual d11B")
    fig.colorbar(isotope_image, ax=axes[1], label="d11B")

    source_maps = [source_map_data(result, source_name) for source_name in SOURCE_NAMES]
    source_values = np.concatenate([mapped.compressed() for mapped in source_maps if mapped.count()])
    source_norm = LogNorm(vmin=max(float(source_values.min()), 1.0e-6), vmax=float(source_values.max()))
    source_images = [
        draw_source_map(axes[axis_index], result, source_name, mapped, source_norm)
        for axis_index, (source_name, mapped) in enumerate(zip(SOURCE_NAMES, source_maps), start=2)
    ]
    source_mappable = next(image for image in source_images if image is not None)
    fig.colorbar(source_mappable, ax=axes[2:].tolist(), label="B (ppm)", location="right")

    for ax in axes:
        ax.axvline(result.coupling_distance_km, color="white", linewidth=0.8, linestyle="--", alpha=0.8)
        ax.set_ylim(-10, 4)
        ax.grid(False)

    axes[0].set_ylabel("Position relative to slab top (km)")
    fig.text(
        0.012,
        0.32,
        "Position relative to slab top (km)",
        rotation="vertical",
        ha="center",
        va="center",
    )
    for ax in axes[-2:]:
        ax.set_xlabel("Distance from trench (km)")

    fig.suptitle("Original S Marianas slab composition: residual B provenance", fontweight="bold")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "b_provenance_tracers_residual_b_provenance_maps.png", dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_residual_h2o(original_results: list[ProvenanceResult], show: bool) -> None:
    """Plot residual H2O for the two original-composition slab models."""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(TWO_COLUMN_WIDTH_IN, 3.15),
        sharey=True,
        constrained_layout=True,
    )
    max_h2o = max(float(np.nanmax(result.residual_h2o_wt)) for result in original_results)

    titles = ["A. Original slab compositions\nS Marianas", "B. Original slab compositions\nSC Chile"]
    for ax, result, title in zip(axes, original_results, titles):
        h2o = np.ma.masked_where(~np.isfinite(result.residual_h2o_wt) | (result.residual_h2o_wt <= 0), result.residual_h2o_wt)
        image = ax.pcolormesh(
            result.x_grid,
            result.z_grid,
            h2o,
            shading="auto",
            cmap="Blues",
            vmin=0,
            vmax=max_h2o,
            rasterized=True,
        )
        ax.axvline(result.coupling_distance_km, color="black", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.set_ylim(-10, 4)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Distance from trench (km)")
        ax.grid(False)

    axes[0].set_ylabel("Position relative to slab top (km)")
    fig.colorbar(image, ax=axes, label="Residual H2O (wt%)", shrink=0.88)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "residual_h2o_marianas_chile.png", dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def generate_figures(show: bool = False) -> None:
    """Run the provenance cases and save the three requested PNG figures."""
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

    alternative_profile = StepProfile()
    original_marianas = run_provenance_model(
        label="S Marianas",
        scenario="original_slab_compositions",
        parameter_slab="40_S_Marianas",
        path_slab="40_S_Marianas",
    )
    original_chile = run_provenance_model(
        label="SC Chile",
        scenario="original_slab_compositions",
        parameter_slab="17_SC_Chile",
        path_slab="17_SC_Chile",
    )
    alternative_marianas = run_provenance_model(
        label="S Marianas",
        scenario="alternative_slab_composition",
        parameter_slab="40_S_Marianas",
        path_slab="40_S_Marianas",
        starting_profile=alternative_profile,
    )
    alternative_chile_path = run_provenance_model(
        label="SC Chile path",
        scenario="alternative_slab_composition",
        parameter_slab="40_S_Marianas",
        path_slab="17_SC_Chile",
        starting_profile=alternative_profile,
    )

    results = [original_marianas, original_chile, alternative_marianas, alternative_chile_path]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_cumulative_provenance(results, show=show)
    plot_residual_b_provenance_maps(original_marianas, show=show)
    plot_residual_h2o([original_marianas, original_chile], show=show)

    print("Wrote outputs/cumulative_b_provenance_four_panel.png")
    print("Wrote outputs/b_provenance_tracers_residual_b_provenance_maps.png")
    print("Wrote outputs/residual_h2o_marianas_chile.png")


if __name__ == "__main__":
    generate_figures()
