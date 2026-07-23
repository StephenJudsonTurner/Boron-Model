"""
Generate the B isotope comparison figure.

This folder is intended to be self-contained. The script reads only the files
in input_data/, runs the dehydration and B isotope model for the four cases
needed by the figure, and writes the finished figure plus a compact summary
table to outputs/.

The two comparisons are:

1. Model 1, with the initial slab constrained by core samples:
   - South Marianas parameters with the South Marianas P-T path.
   - South-Central Chile parameters with the South-Central Chile P-T path.

2. Model 2, with an alternative initial slab composition:
   - South Marianas parameters with the South Marianas P-T path.
   - South Marianas parameters with the South-Central Chile P-T path.

The example starting profile is imposed by depth below the top of the slab:

    0.0-0.5 km: B = 49 ppm, d11B = +14
    0.5-2.0 km: B = 10 ppm, d11B = -2
    >2.0 km:    B =  1 ppm, d11B = -7

Run from this folder, or from the project root, with:

    python make_d11b_OGslab_ALTslab_comparison.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, griddata


DATA_DIR = Path(__file__).resolve().parent / "input_data"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


@dataclass(frozen=True)
class SlabParams:
    """Slab parameters used by the supplement calculations."""

    name: str
    slab_age_ma: float
    convergence_rate: float
    sediment_thickness_for_path_remap_km: float
    sediment_h2o_wt: float
    sediment_k2o_wt: float
    sediment_b_ppm: float
    dry_sediment_thickness_m: float


@dataclass(frozen=True)
class AlteredCrust:
    """Altered oceanic crust properties from the Jarrard-style parameterization."""

    upper_density: float
    lower_density: float
    dike_density: float
    gabbro_density: float
    upper_h2o_max_wt: float
    lower_h2o_max_wt: float
    upper_k2o_wt: float
    lower_k2o_wt: float


@dataclass(frozen=True)
class LayerDepths:
    """Layer boundaries in km below the top of the sediment."""

    sediment_base: float
    upper_crust_base: float
    lower_crust_base: float
    dike_base: float
    gabbro_base: float
    mantle_base: float


@dataclass(frozen=True)
class StepProfile:
    """Three-layer starting B and d11B profile used for ALTslab."""

    upper_depth_km: float = 0.5
    lower_depth_km: float = 2.0
    upper_b_ppm: float = 49.0
    middle_b_ppm: float = 10.0
    lower_b_ppm: float = 1.0
    upper_d11b: float = 14.0
    middle_d11b: float = -2.0
    lower_d11b: float = -7.0

    def values_at_depth(self, depth_km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return piecewise-constant B and d11B at each depth."""
        b_ppm = np.select(
            [depth_km < self.upper_depth_km, depth_km < self.lower_depth_km],
            [self.upper_b_ppm, self.middle_b_ppm],
            default=self.lower_b_ppm,
        )
        d11b = np.select(
            [depth_km < self.upper_depth_km, depth_km < self.lower_depth_km],
            [self.upper_d11b, self.middle_d11b],
            default=self.lower_d11b,
        )
        return b_ppm.astype(float), d11b.astype(float)


# Slab-specific inputs used by the three supplement scripts.
#
# The sediment terms need two different thicknesses because the path geometry
# and the dehydration calculation use sediment in different ways. The
# Syracuse et al. (2010) sediment thickness is used only to remap van Keken
# path levels onto depth below the top of the sediment. For the dehydration
# grid, the sediment row is recalculated from an incoming dry sediment column
# and converted to the equivalent thickness at eclogite density. That is the
# purpose of dry_sediment_thickness_m in the table below.
SLAB_INPUTS: dict[str, dict[str, float | str]] = {
    "40_S_Marianas": {
        "name": "40_S_Marianas",
        "slab_age_ma": 151.6,
        "convergence_rate": 50.0,
        "sediment_thickness_for_path_remap_km": 0.2,
        "sediment_h2o_wt": 6.79,
        "sediment_k2o_wt": 1.36,
        "sediment_b_ppm": 37.4,
        "dry_sediment_thickness_m": 210.0,
    },
    "17_SC_Chile": {
        "name": "17_SC_Chile",
        "slab_age_ma": 23.5,
        "convergence_rate": 74.7,
        "sediment_thickness_for_path_remap_km": 1.3,
        "sediment_h2o_wt": 5.81,
        "sediment_k2o_wt": 1.76,
        "sediment_b_ppm": 30.0,
        "dry_sediment_thickness_m": 200.0,
    },
}


@dataclass
class ModelResult:
    """Model output arrays needed by the figure."""

    label: str
    parameter_slab: str
    path_slab: str
    trench_distance_km: np.ndarray
    coupling_col: int
    coupling_distance_km: float
    cumulative_d11b_all: np.ndarray
    cumulative_d11b_post_coupling: np.ndarray
    cumulative_d11b_for_plot: np.ndarray
    cumulative_b_for_plot: np.ndarray
    profile_depth_km: np.ndarray
    profile_b_ppm: np.ndarray
    profile_d11b: np.ndarray
    incremental_ce_b: np.ndarray
    incremental_d11b: np.ndarray
    slab_top_depths: np.ndarray


def nearest_index(values: np.ndarray, target: float) -> int:
    """Return the index of the finite grid value nearest to target."""
    return int(np.nanargmin(np.abs(values - target)))


def range_not_past_stop(start: float, step: float, stop: float) -> np.ndarray:
    """Return regularly spaced values without stepping beyond stop."""
    n_steps = int(np.floor((stop - start) / step + 1e-12))
    return start + step * np.arange(n_steps + 1)


def load_slab_params(name: str) -> SlabParams:
    """Return the named slab parameter set hard-coded for this supplement."""
    if name not in SLAB_INPUTS:
        known = ", ".join(sorted(SLAB_INPUTS))
        raise ValueError(f"Unknown slab '{name}'. Available slabs: {known}")
    values = SLAB_INPUTS[name]
    return SlabParams(
        name=str(values["name"]),
        slab_age_ma=float(values["slab_age_ma"]),
        convergence_rate=float(values["convergence_rate"]),
        sediment_thickness_for_path_remap_km=float(values["sediment_thickness_for_path_remap_km"]),
        sediment_h2o_wt=float(values["sediment_h2o_wt"]),
        sediment_k2o_wt=float(values["sediment_k2o_wt"]),
        sediment_b_ppm=float(values["sediment_b_ppm"]),
        dry_sediment_thickness_m=float(values["dry_sediment_thickness_m"]),
    )


def load_van_keken_paths(slab_name: str, sediment_thickness_for_path_remap_km: float) -> np.ndarray:
    """
    Read and translate a van Keken slab path file.

    The source columns are x, y, T, p, ic, isz, s. Distance units are km,
    temperature is C, and pressure is GPa. The ic labels are translated into
    z positions relative to the top of the sediment. The translation follows
    the van Keken README: ic=98 is the top of sediment, ic=100 is the top of
    igneous oceanic crust, ic=101-103 are volcanic/dike levels, ic=104-108 are
    gabbros, and ic=109-120 are slab mantle levels.
    """
    raw = np.loadtxt(DATA_DIR / f"{slab_name}_slabpaths.003")
    ic = raw[:, 4]
    z_km = np.full(raw.shape[0], np.nan)
    z_km[ic == 98] = 0.0
    z_km[ic == 100] = -sediment_thickness_for_path_remap_km
    z_km[ic == 101] = -sediment_thickness_for_path_remap_km - 0.150
    z_km[ic == 102] = -sediment_thickness_for_path_remap_km - 0.450
    z_km[ic == 103] = -sediment_thickness_for_path_remap_km - 1.4
    z_km[ic > 103] = -(ic[ic > 103] - 101.5) - sediment_thickness_for_path_remap_km
    z_km[ic < 98] = -ic[ic < 98] + 98

    keep = np.isfinite(z_km)
    return np.column_stack((raw[keep, 0], raw[keep, 1], raw[keep, 2], raw[keep, 3], z_km[keep]))


def jarrard_altered_crust(params: SlabParams) -> AlteredCrust:
    """
    Parameterize altered oceanic crust after Jarrard (2003).

    The former A parameter is Slab Age. This empirical relation
    uses age to estimate porosity, density, maximum structural H2O, and K2O in
    the upper and lower altered oceanic crust.
    """
    slab_age_ma = params.slab_age_ma
    upper_matrix_density = 3.01 - 0.0631 * np.log10(slab_age_ma)
    lower_matrix_density = 3.01 - 0.5 * 0.0631 * np.log10(slab_age_ma)
    upper_porosity = 13.01 - 5.625 * np.log10(slab_age_ma)
    lower_porosity = upper_porosity * 0.5

    upper_density = 0.01 * (upper_porosity + 7.8) * 1.02 + (
        1 - 0.01 * (upper_porosity + 7.8)
    ) * upper_matrix_density
    lower_density = 0.01 * (lower_porosity + 5.1) * 1.02 + (
        1 - 0.01 * (lower_porosity + 5.1)
    ) * lower_matrix_density
    dike_density = 0.01 * (2.2 + 0.84) * 1.02 + (1 - 0.01 * (2.2 + 0.84)) * 2.98
    gabbro_density = 0.01 * 0.7 * 1.02 + (1 - 0.01 * 0.7) * 2.99

    upper_h2o_max_wt = (103.1 - 34 * upper_matrix_density) + (0.17 * (13.01 - upper_porosity))
    lower_h2o_max_wt = (103.1 - 34 * lower_matrix_density) + (0.17 * (13.01 - lower_porosity))
    upper_k2o_wt = 11.58 - 3.823 * upper_matrix_density
    lower_k2o_wt = 11.58 - 3.823 * lower_matrix_density

    return AlteredCrust(
        upper_density=upper_density,
        lower_density=lower_density,
        dike_density=dike_density,
        gabbro_density=gabbro_density,
        upper_h2o_max_wt=upper_h2o_max_wt,
        lower_h2o_max_wt=lower_h2o_max_wt,
        upper_k2o_wt=upper_k2o_wt,
        lower_k2o_wt=lower_k2o_wt,
    )


def layer_depths(params: SlabParams, crust: AlteredCrust) -> LayerDepths:
    """
    Convert layer thicknesses into the mass-scaled model depth grid.

    The sediment thickness used here is the dry incoming sediment column
    converted onto an eclogite-density grid. The Syracuse et al. (2010)
    sediment thickness is used only for translating path-file levels into
    physical z positions.
    """
    sediment_bulk_density = 1.6
    sediment_base = (params.dry_sediment_thickness_m / 1000) * (sediment_bulk_density / 3.3)
    upper_crust_base = sediment_base + (crust.upper_density / 3.3) * 0.3
    lower_crust_base = upper_crust_base + (crust.lower_density / 3.3) * 0.3
    dike_base = lower_crust_base + (crust.dike_density / 3.3) * 1.4
    gabbro_base = dike_base + (crust.gabbro_density / 3.3) * 5.0
    return LayerDepths(
        sediment_base=sediment_base,
        upper_crust_base=upper_crust_base,
        lower_crust_base=lower_crust_base,
        dike_base=dike_base,
        gabbro_base=gabbro_base,
        mantle_base=gabbro_base + 1.5,
    )


def build_grids(path_points: np.ndarray, grid_size_km: float = 0.1):
    """
    Interpolate path points onto the regular x-z grid used by the model.

    Cubic interpolation is retained here because it is the interpolation used
    for the current Python reproduction of the original calculation.
    """
    keep = (path_points[:, 0] < np.nanmax(path_points[:, 0]) - 30) & (path_points[:, 4] <= 7) & (
        path_points[:, 4] > -12
    )
    last_kept = int(np.flatnonzero(keep)[-1]) + 1
    trimmed = np.zeros((last_kept, 5))
    trimmed[keep[:last_kept], :] = path_points[:last_kept, :][keep[:last_kept], :]

    x_values = range_not_past_stop(30, grid_size_km, np.nanmax(trimmed[:, 0]))
    z_values = range_not_past_stop(-12, grid_size_km, 7)
    x_grid, z_grid = np.meshgrid(x_values, z_values)
    points = trimmed[:, [0, 4]]
    temperature_grid = griddata(points, trimmed[:, 2], (x_grid, z_grid), method="cubic")
    pressure_grid = griddata(points, trimmed[:, 3], (x_grid, z_grid), method="cubic")
    slab_depth_grid = griddata(points, trimmed[:, 1], (x_grid, z_grid), method="cubic")
    return x_grid, z_grid, temperature_grid, pressure_grid, slab_depth_grid


def h2o_capacity_interpolator(filename: str):
    """
    Read an H2O capacity table as pressure-temperature interpolators.

    The tables are used as Hacker-style Perple_X capacity grids for pelite and
    depleted mantle, and as the Schmidt and Poli MORB capacity grid modified
    for high-pressure amphibole stability after Forneris and Holloway.
    """
    table = pd.read_excel(DATA_DIR / filename, header=None).to_numpy(dtype=float)
    pressures = table[0, 1:]
    temperatures = table[1:, 0]
    values = table[1:, 1:]
    linear = RegularGridInterpolator(
        (pressures, temperatures),
        values.T,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    nearest = RegularGridInterpolator(
        (pressures, temperatures),
        values.T,
        method="nearest",
        bounds_error=False,
        fill_value=None,
    )
    return linear, nearest


def interpolate_h2o_capacity(interpolators, pressure_grid: np.ndarray, temperature_grid: np.ndarray) -> np.ndarray:
    """Evaluate an H2O capacity table and fill out-of-range cells by nearest neighbor."""
    points = np.column_stack((pressure_grid.ravel(), temperature_grid.ravel()))
    linear, nearest = interpolators
    values = linear(points)
    outside_table = np.isnan(values)
    if np.any(outside_table):
        values[outside_table] = nearest(points[outside_table])
    return values.reshape(pressure_grid.shape)


def cumulative_concentration(values: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Fluid-mass weighted cumulative concentration along the slab path."""
    cumulative_mass = np.cumsum(np.where(np.isnan(masses), 0.0, masses))
    out = np.full_like(values, np.nan, dtype=float)
    out[0] = 0.0
    for col in range(1, len(values)):
        with np.errstate(invalid="ignore", divide="ignore"):
            out[col] = (
                out[col - 1] * cumulative_mass[col - 1] / cumulative_mass[col]
                + values[col] * masses[col] / cumulative_mass[col]
            )
        if np.isnan(out[col]):
            out[col] = out[col - 1]
    return out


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


def liquid_h2o_wt_for_ce_b(slab_top_temperature_c: np.ndarray) -> np.ndarray:
    """
    Return the liquid H2O content used to convert H2O/Ce into Ce/B.

    The shallow branch of the Ce/B calculation is used until the slab top
    first exceeds 726 C. Once the Cooper et al. (2012) H2O/Ce parameterization
    is applied, liquid H2O is assumed to be 30 wt% at 726 C and to decrease
    linearly to 15 wt% at 950 C. Hotter temperatures are held at 15 wt% H2O.
    """
    return np.interp(slab_top_temperature_c, [726.0, 950.0], [30.0, 15.0])


def assign_original_b_isotopes(
    b_ppm: np.ndarray,
    d11b: np.ndarray,
    params: SlabParams,
    crust: AlteredCrust,
    rows: dict[str, int],
) -> None:
    """
    Assign the starting B and d11B structure used by Model 1.

    Crustal B concentrations are estimated from K2O using the linear relation
    used in the original model. Sediment B comes from the hard-coded incoming
    sediment composition for each slab.
    Sediment d11B is set to 0, altered crust is 1.2, dikes and gabbro are 5,
    and the modeled shallow slab mantle is 20.
    """
    dike_k2o_wt = 0.014
    gabbro_k2o_wt = 0.06
    b_from_k2o = lambda k2o_wt: k2o_wt * 41.127 + 2.336

    b_ppm[rows["sediment_base"] : rows["slab_top"] + 1, 0] = params.sediment_b_ppm
    b_ppm[rows["upper_crust_base"] : rows["sediment_base"], 0] = b_from_k2o(crust.upper_k2o_wt)
    b_ppm[rows["lower_crust_base"] : rows["upper_crust_base"], 0] = b_from_k2o(crust.lower_k2o_wt)
    b_ppm[rows["dike_base"] : rows["lower_crust_base"], 0] = b_from_k2o(dike_k2o_wt)
    b_ppm[rows["reaction_base"] : rows["dike_base"], 0] = b_from_k2o(gabbro_k2o_wt)
    b_ppm[rows["mantle_base"] : rows["gabbro_base"], 0] = 10.0

    d11b[rows["sediment_base"] : rows["slab_top"] + 1, 0] = 0.0
    d11b[rows["upper_crust_base"] : rows["sediment_base"], 0] = 1.2
    d11b[rows["lower_crust_base"] : rows["upper_crust_base"], 0] = 1.2
    d11b[rows["dike_base"] : rows["lower_crust_base"], 0] = 5.0
    d11b[rows["reaction_base"] : rows["dike_base"], 0] = 5.0
    d11b[rows["mantle_base"] : rows["gabbro_base"], 0] = 20.0


def assign_step_profile(
    b_ppm: np.ndarray,
    d11b: np.ndarray,
    z_grid: np.ndarray,
    rows: dict[str, int],
    profile: StepProfile,
) -> None:
    """Assign the imposed depth-dependent B and d11B profile for the example case."""
    active_rows = slice(rows["reaction_base"], rows["slab_top"] + 1)
    depth_km = -z_grid[active_rows, 0]
    profile_b, profile_d11b = profile.values_at_depth(depth_km)
    b_ppm[active_rows, 0] = profile_b
    d11b[active_rows, 0] = profile_d11b


def run_model(
    label: str,
    parameter_slab: str,
    path_slab: str,
    starting_profile: StepProfile | None = None,
    coupling_depth_km: float = 80.0,
) -> ModelResult:
    """Run the dehydration and B isotope calculation for one plotted curve."""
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
    solid_mass = np.ones_like(temperature_grid)
    h2o_loss = np.zeros_like(temperature_grid)

    for row in range(rows["slab_top"] + 1):
        for col in range(n_cols):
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

    # B isotope fractionation follows Wunder et al. (2005). The effective B
    # partition coefficient mixes a non-phengite term with a phengite-rich term
    # following Kessel (2005) and Marschall et al. (2006).
    delta_b = -10.69 * (1000 / (temperature_grid + 273.15)) + 3.88
    b_kd = 0.011 * (1 - phengite * 0.01) + 0.72 * phengite * 0.01

    b_ppm = np.zeros_like(temperature_grid)
    d11b = np.zeros_like(temperature_grid)
    if starting_profile is None:
        assign_original_b_isotopes(b_ppm, d11b, params, crust, rows)
    else:
        assign_step_profile(b_ppm, d11b, z_grid, rows, starting_profile)

    active_rows = slice(rows["reaction_base"], rows["slab_top"] + 1)
    profile_depth_km = -z_grid[active_rows, 0].copy()
    profile_b_ppm = b_ppm[active_rows, 0].copy()
    profile_d11b = d11b[active_rows, 0].copy()

    incremental_fluid_mass = np.full(n_cols, np.nan)
    incremental_b = np.full(n_cols, np.nan)
    incremental_d11b = np.full(n_cols, np.nan)

    for col in range(1, n_cols):
        liquid_mass = 0.0
        liquid_b = 0.0
        liquid_d11b = np.nan
        n_reacting_rows = rows["slab_top"] - rows["reaction_base"]

        for layer_index in range(n_reacting_rows + 1):
            row = rows["reaction_base"] + layer_index
            liquid_mass_in = liquid_mass
            h2o_loss[row, col] = h2o[row, col - 1] - h2o[row, col]
            liquid_mass += 0.01 * h2o_loss[row, col]

            total_mass = liquid_mass_in + solid_mass[row, col - 1]
            fluid_fraction_after = liquid_mass / total_mass
            fluid_fraction_before = liquid_mass_in / total_mass

            if fluid_fraction_before > 0:
                bulk_b = fluid_fraction_before * liquid_b + (1 - fluid_fraction_before) * b_ppm[row, col - 1]
                bulk_k2o = (1 - fluid_fraction_before) * k2o[row, col - 1]
                if b_ppm[row, col - 1] > 0:
                    bulk_d11b = (
                        fluid_fraction_before * liquid_b * liquid_d11b
                        + (1 - fluid_fraction_before) * b_ppm[row, col - 1] * d11b[row, col - 1]
                    ) / bulk_b
                else:
                    bulk_d11b = liquid_d11b
            else:
                bulk_b = b_ppm[row, col - 1]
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
                b_ppm[row, col] = np.round(residual_b, 8)
            else:
                b_ppm[row, col] = np.round(bulk_b, 8)
                d11b[row, col] = np.round(bulk_d11b, 8)
                k2o[row, col] = np.round(bulk_k2o, 8)

        incremental_fluid_mass[col] = liquid_mass
        incremental_b[col] = liquid_b
        incremental_d11b[col] = liquid_d11b

    cumulative_b_all = cumulative_concentration(incremental_b, incremental_fluid_mass)
    cumulative_d11b_all = cumulative_isotope(incremental_d11b, incremental_b, incremental_fluid_mass, cumulative_b_all)

    # Ce/B is calculated only for incremental fluids, following the logic used
    # in the OGslab calculation. Before the slab top reaches 726 C, the
    # model uses the shallow-fluid branch from the original script. At higher
    # temperatures, Ce/B is inferred from the Cooper et al. (2012) H2O/Ce
    # parameterization, using modeled incremental B and a liquid H2O content
    # that decreases linearly from 30 wt% at 726 C to 15 wt% at 950 C.
    transition_candidates = np.flatnonzero(temperature_grid[rows["slab_top"], :] > 726.0)
    ce_b_transition_col = int(transition_candidates[0]) if len(transition_candidates) else n_cols - 1
    slab_top_depths = -slab_depth_grid[rows["slab_top"], :]
    slab_top_temp = temperature_grid[rows["slab_top"], :]
    avg_top_km_temp = np.mean(temperature_grid[rows["slab_top"] - 10 : rows["slab_top"] + 1, :], axis=0)
    incremental_b_for_ce = incremental_b.copy()
    incremental_b_for_ce[incremental_b_for_ce == 0] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        h2o_ce = np.exp(16.81 - 0.0109 * (avg_top_km_temp - 2.5 * (slab_top_depths - 124.0)))
        liquid_h2o_ppm = liquid_h2o_wt_for_ce_b(slab_top_temp) * 10_000.0
        b_ce = h2o_ce * incremental_b_for_ce / liquid_h2o_ppm
        incremental_ce_b = 1.0 / b_ce
        incremental_ce_b[: ce_b_transition_col + 1] = 0.045 / incremental_b_for_ce[: ce_b_transition_col + 1]

    # The manuscript comparison separates forearc fluids from fluids released
    # after the slab reaches the coupling depth. The post-coupling cumulative
    # fluid is therefore reset at the coupling column rather than continuing
    # from the trench.
    cumulative_mass = np.cumsum(np.where(np.isnan(incremental_fluid_mass), 0.0, incremental_fluid_mass))
    post_coupling_mass = cumulative_mass - cumulative_mass[coupling_col - 1]
    post_coupling_b = np.full(n_cols, np.nan)
    post_coupling_d11b = np.full(n_cols, np.nan)
    post_coupling_b[coupling_col - 1] = 0.0

    for col in range(coupling_col, n_cols):
        with np.errstate(invalid="ignore", divide="ignore"):
            post_coupling_b[col] = (
                post_coupling_b[col - 1] * post_coupling_mass[col - 1] / post_coupling_mass[col]
                + incremental_b[col] * incremental_fluid_mass[col] / post_coupling_mass[col]
            )
        if np.isnan(post_coupling_b[col]):
            post_coupling_b[col] = post_coupling_b[col - 1]

        if not np.isnan(incremental_d11b[col]) and np.isnan(post_coupling_d11b[col - 1]):
            post_coupling_d11b[col] = incremental_d11b[col]
        elif np.isnan(incremental_d11b[col]) and not np.isnan(post_coupling_d11b[col - 1]):
            post_coupling_d11b[col] = post_coupling_d11b[col - 1]
        elif not np.isnan(incremental_d11b[col]) and not np.isnan(post_coupling_d11b[col - 1]):
            post_coupling_d11b[col] = (
                (post_coupling_mass[col - 1] / post_coupling_mass[col])
                * post_coupling_d11b[col - 1]
                * post_coupling_b[col - 1]
                + (incremental_fluid_mass[col] / post_coupling_mass[col])
                * incremental_d11b[col]
                * incremental_b[col]
            ) / post_coupling_b[col]

    cumulative_b_for_plot = np.r_[cumulative_b_all[: coupling_col + 1], post_coupling_b[coupling_col + 1 :]]
    cumulative_d11b_for_plot = np.r_[
        cumulative_d11b_all[: coupling_col + 1],
        post_coupling_d11b[coupling_col + 1 :],
    ]

    trench_distance = x_grid[0, :]
    return ModelResult(
        label=label,
        parameter_slab=params.name,
        path_slab=path_params.name,
        trench_distance_km=trench_distance,
        coupling_col=coupling_col,
        coupling_distance_km=float(trench_distance[coupling_col]),
        cumulative_d11b_all=cumulative_d11b_all,
        cumulative_d11b_post_coupling=post_coupling_d11b,
        cumulative_d11b_for_plot=cumulative_d11b_for_plot,
        cumulative_b_for_plot=cumulative_b_for_plot,
        profile_depth_km=profile_depth_km,
        profile_b_ppm=profile_b_ppm,
        profile_d11b=profile_d11b,
        incremental_ce_b=incremental_ce_b,
        incremental_d11b=incremental_d11b,
        slab_top_depths=slab_top_depths,
    )


def sort_profile(result: ModelResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return profile arrays ordered from shallow to deep."""
    order = np.argsort(result.profile_depth_km)
    return result.profile_depth_km[order], result.profile_b_ppm[order], result.profile_d11b[order]


OGSLAB_LABEL = "Model 1 (initial slab\nconstrained by core samples)"
ALTSLAB_LABEL = "Model 2 (alternative\ninitial slab composition)"
DOUBLE_COLUMN_WIDTH_IN = 7.1


def plot_starting_profiles(
    fig,
    subplot_spec,
    marianas_original: ModelResult,
    chile_original: ModelResult,
    marianas_example: ModelResult,
) -> None:
    """Plot starting B and d11B profiles as touching panels with a shared depth axis."""
    profile_grid = subplot_spec.subgridspec(1, 2, wspace=0.0)
    ax_b = fig.add_subplot(profile_grid[0, 0])
    ax_d11b = fig.add_subplot(profile_grid[0, 1], sharey=ax_b)

    # The Marianas and Chile d11B profiles are identical in Model 1, so the
    # d11B sub-panel carries only the Marianas line, and the Chile B profile
    # (fine dotted) is drawn only over the top 1 km where it differs.
    profile_styles = [
        (marianas_original, "Model 1, Marianas", "#E69F00", "-", 1.2, True, None),
        (chile_original, "Model 1, Chile", "#E69F00", (0, (1, 1.5)), 1.0, False, 1.0),
        (marianas_example, "Model 2", "#009E73", "-", 1.2, True, None),
    ]

    for result, label, color, line_style, line_width, include_d11b, max_depth in profile_styles:
        depth, b_ppm, d11b = sort_profile(result)
        if max_depth is not None:
            keep = depth <= max_depth
            depth, b_ppm, d11b = depth[keep], b_ppm[keep], d11b[keep]
        ax_b.step(b_ppm, depth, where="post", color=color, linestyle=line_style, linewidth=line_width, label=label)
        if include_d11b:
            ax_d11b.step(d11b, depth, where="post", color=color, linestyle=line_style, linewidth=line_width)

    for ax in (ax_b, ax_d11b):
        ax.set_ylim(8.2, 0.0)

    ax_b.set_xlim(0, 52)
    ax_d11b.set_xlim(-8, 22)
    ax_b.set_xticks([20, 40])
    ax_d11b.set_xticks([0, 10, 20])
    # Anchor the labels at the outer edges so they cannot collide under the
    # narrow sub-panels.
    ax_b.set_xlabel("B (ppm)", loc="left")
    ax_d11b.set_xlabel("$\\delta^{11}$B (‰)", loc="right")
    ax_b.set_ylabel("Depth beneath slab surface (km)")
    ax_d11b.tick_params(axis="y", left=False, labelleft=False)
    # The legend is wider than the narrow sub-panels, so place it in the
    # title band above them, centered on the shared boundary. It is attached
    # to the later-drawn axes so the neighbor's background cannot cover it.
    handles, labels = ax_b.get_legend_handles_labels()
    ax_d11b.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.0, 1.02),
        frameon=False,
        fontsize=6.5,
        handlelength=1.5,
    )


def plot_cumulative_d11b(
    ax,
    results: list[ModelResult],
    model_label: str,
    ylim: tuple[float, float],
    show_ylabel: bool = True,
    show_legend: bool = True,
) -> None:
    """Plot forearc and wedge (post-coupling) cumulative d11B as separate curve segments."""
    colors = ["#1f77b4", "#d55e00"]
    for result, color in zip(results, colors):
        forearc_cols = np.arange(result.coupling_col + 1)
        post_cols = np.arange(result.coupling_col, len(result.trench_distance_km))
        forearc_ok = np.isfinite(result.cumulative_d11b_all[forearc_cols])
        post_ok = np.isfinite(result.cumulative_d11b_post_coupling[post_cols])

        ax.plot(
            result.trench_distance_km[forearc_cols][forearc_ok],
            result.cumulative_d11b_all[forearc_cols][forearc_ok],
            color=color,
            linewidth=1.2,
            linestyle=":",
            label=f"{result.label} forearc liquid path",
        )
        ax.plot(
            result.trench_distance_km[post_cols][post_ok],
            result.cumulative_d11b_post_coupling[post_cols][post_ok],
            color=color,
            linewidth=1.7,
            label=f"{result.label} wedge liquid path",
        )

    ax.set_ylim(ylim)
    ax.set_xlabel("Distance from trench (km)")
    # Tick numbers are always shown; the axis title is omitted where it
    # would crowd the neighboring panel (the scale is shared).
    if show_ylabel:
        ax.set_ylabel("$\\delta^{11}$B (‰)")
    ax.set_title(model_label, fontsize=7, loc="left")
    if show_legend:
        ax.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=1.6)


def make_figure(
    marianas_original: ModelResult,
    chile_original: ModelResult,
    marianas_example: ModelResult,
    chile_path_example: ModelResult,
    show: bool,
) -> None:
    """Create and save the comparison figure."""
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

    # Two-column Science Advances figure; the PNG is written at 600 dpi to
    # match the other supplement figures.
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH_IN, 2.2))
    # Model panels flank a narrow starting-profile pair: Model 1 (A),
    # profiles (B), Model 2 (C).
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=(1.6, 0.8, 1.6),
        wspace=0.18,
        left=0.075,
        right=0.995,
        bottom=0.155,
        top=0.885,
    )

    # Both model panels share one y scale so their difference
    # models can be read directly.
    plotted_curves = [marianas_original, chile_original, marianas_example, chile_path_example]
    finite_values = np.concatenate(
        [
            series[np.isfinite(series)]
            for result in plotted_curves
            for series in (result.cumulative_d11b_all, result.cumulative_d11b_post_coupling)
        ]
    )
    shared_ylim = (finite_values.min() - 1.5, finite_values.max() + 1.5)

    ax_model_1 = fig.add_subplot(grid[0])
    plot_cumulative_d11b(
        ax_model_1,
        [marianas_original, chile_original],
        model_label=OGSLAB_LABEL,
        ylim=shared_ylim,
    )
    plot_starting_profiles(
        fig,
        grid[1],
        marianas_original,
        chile_original,
        marianas_example,
    )
    ax_model_2 = fig.add_subplot(grid[2], sharey=ax_model_1, sharex=ax_model_1)
    plot_cumulative_d11b(
        ax_model_2,
        [marianas_example, chile_path_example],
        model_label=ALTSLAB_LABEL,
        ylim=shared_ylim,
        show_ylabel=False,
        show_legend=False,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "d11b_OGslab_ALTslab_comparison.png", dpi=600, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def generate_figure(show: bool = False) -> None:
    """Run the four model cases and save the OGslab/ALTslab comparison."""
    ALTslab_profile = StepProfile()

    marianas_original = run_model(
        label="Marianas",
        parameter_slab="40_S_Marianas",
        path_slab="40_S_Marianas",
    )
    chile_original = run_model(
        label="Chile",
        parameter_slab="17_SC_Chile",
        path_slab="17_SC_Chile",
    )
    marianas_example = run_model(
        label="Marianas",
        parameter_slab="40_S_Marianas",
        path_slab="40_S_Marianas",
        starting_profile=ALTslab_profile,
    )
    chile_path_example = run_model(
        label="Chile path",
        parameter_slab="40_S_Marianas",
        path_slab="17_SC_Chile",
        starting_profile=ALTslab_profile,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    make_figure(marianas_original, chile_original, marianas_example, chile_path_example, show=show)
    print("Wrote outputs/d11b_OGslab_ALTslab_comparison.png")


if __name__ == "__main__":
    generate_figure()
