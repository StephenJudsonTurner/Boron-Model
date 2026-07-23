"""South Marianas OGslab dehydration, Ce/B, and B-isotope calculation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, griddata


DATA_DIR = Path(__file__).resolve().parent / "input_data"


@dataclass
class SlabParams:
    """Input parameters for one slab model row."""

    name: str
    # Slab Age from the former A parameter. The Jarrard-style
    # altered-oceanic-crust parameterization uses this age to estimate porosity,
    # density, H2O capacity, and K2O.
    slab_age_ma: float
    # Plate convergence rate from the parameter table.
    convergence_rate: float
    # Sediment thickness used when translating van Keken path identifiers.
    sediment_thickness_for_path_remap_km: float
    # Incoming sediment volatile and trace-element composition.
    sediment_h2o: float
    sediment_k2o: float
    sediment_b: float
    # Incoming dry sediment column thickness. The dehydration grid converts this
    # to the equivalent thickness at eclogite density.
    dry_sediment_thickness_m: float


@dataclass
class AlteredCrustProperties:
    """Jarrard-style altered oceanic crust properties."""

    upper_density: float
    lower_density: float
    dike_density: float
    gabbro_density: float
    upper_h2o_max: float
    lower_h2o_max: float
    upper_k2o: float
    lower_k2o: float


@dataclass
class LayerDepths:
    """Model-grid positions of layer boundaries relative to the sediment top."""

    sediment_base: float
    upper_crust_base: float
    lower_crust_base: float
    dike_base: float
    gabbro_base: float


@dataclass
class ModelResult:
    """Calculated arrays used by the two OGslab figure routines."""

    params: SlabParams
    x: np.ndarray
    z: np.ndarray
    h2o: np.ndarray
    coupling_col: int
    ce_b_transition_col: int
    slab_top_row: int
    crust_base_row: int
    incremental_b: np.ndarray
    incremental_ce_b: np.ndarray
    incremental_d11b: np.ndarray
    slab_top_depths: np.ndarray
    cumulative_d11b_all: np.ndarray
    cumulative_d11b_post_coupling: np.ndarray
    cumulative_ce_b: np.ndarray
    cumulative_d11b: np.ndarray
    output: pd.DataFrame


def range_not_past_stop(start: float, step: float, stop: float) -> np.ndarray:
    """Return regularly spaced values that do not exceed the requested stop."""
    n = int(np.floor((stop - start) / step + 1e-12))
    return start + step * np.arange(n + 1)


def nearest_index(values: np.ndarray, target: float) -> int:
    """Index of the finite grid value nearest to a target coordinate."""
    return int(np.nanargmin(np.abs(values - target)))


SLAB_INPUTS: dict[str, dict[str, float | str]] = {
    "40_S_Marianas": {
        "name": "40_S_Marianas",
        "slab_age_ma": 151.6,
        "convergence_rate": 50.0,
        "sediment_thickness_for_path_remap_km": 0.2,
        "sediment_h2o": 6.79,
        "sediment_k2o": 1.36,
        "sediment_b": 37.4,
        "dry_sediment_thickness_m": 210.0,
    },
    "17_SC_Chile": {
        "name": "17_SC_Chile",
        "slab_age_ma": 23.5,
        "convergence_rate": 74.7,
        "sediment_thickness_for_path_remap_km": 1.3,
        "sediment_h2o": 5.81,
        "sediment_k2o": 1.76,
        "sediment_b": 30.0,
        "dry_sediment_thickness_m": 200.0,
    },
}


def load_slab_params(name: str) -> SlabParams:
    """
    Return the named slab parameter set hard-coded for this supplement.

    The Syracuse et al. (2010) sediment thickness is used only to remap van
    Keken path levels onto depth below the top of sediment. For the dehydration
    grid, sediment thickness is recalculated from the incoming dry sediment
    column and converted to the equivalent eclogite-density thickness.
    """
    if name not in SLAB_INPUTS:
        known = ", ".join(sorted(SLAB_INPUTS))
        raise ValueError(f"Unknown slab '{name}'. Available slabs: {known}")
    values = SLAB_INPUTS[name]
    return SlabParams(
        name=str(values["name"]),
        slab_age_ma=float(values["slab_age_ma"]),
        convergence_rate=float(values["convergence_rate"]),
        sediment_thickness_for_path_remap_km=float(values["sediment_thickness_for_path_remap_km"]),
        sediment_h2o=float(values["sediment_h2o"]),
        sediment_k2o=float(values["sediment_k2o"]),
        sediment_b=float(values["sediment_b"]),
        dry_sediment_thickness_m=float(values["dry_sediment_thickness_m"]),
    )


def load_van_keken_crusts(path: Path, sediment_thickness_for_path_remap_km: float) -> np.ndarray:
    """
    van Keken slab path columns are (x, y, T, p, ic, isz, s), with x/y/s in km,
    T in C, and p in GPa.

    ic positions from the van Keken README:
      98  top of sediments
      100 top of igneous oceanic crust
      101 middle of upper volcanics, 150 m depth
      102 middle of lower volcanics, 450 m depth
      103 middle of dikes, 1.4 km depth
      104-108 gabbros, 2.5 to 6.5 km depth
      109-120 slab mantle, 7.5, 8.5, ... km depth
      90-97 above top of sediments at 1 km intervals

    The level ic=99 is not used by this model.
    """
    paths = np.loadtxt(path)
    ic = paths[:, 4]
    z = np.full(paths.shape[0], np.nan)
    z[ic == 98] = 0.0
    z[ic == 100] = -sediment_thickness_for_path_remap_km
    z[ic == 101] = -sediment_thickness_for_path_remap_km - 0.150
    z[ic == 102] = -sediment_thickness_for_path_remap_km - 0.450
    z[ic == 103] = -sediment_thickness_for_path_remap_km - 1.4
    z[ic > 103] = -(ic[ic > 103] - 101.5) - sediment_thickness_for_path_remap_km
    z[ic < 98] = -ic[ic < 98] + 98
    keep = np.isfinite(z)
    return np.column_stack((paths[keep, 0], paths[keep, 1], paths[keep, 2], paths[keep, 3], z[keep]))


def jarrard_aoc_model(params: SlabParams) -> AlteredCrustProperties:
    """
    Altered oceanic crust model of Jarrard (2003).

    This empirical model uses slab age to set upper/lower altered crust
    densities, maximum structural H2O, and K2O. Those K2O values later control
    the parameterized phengite abundance.
    """
    slab_age_ma = params.slab_age_ma
    upper_matrix_density = 3.01 - 0.0631 * np.log10(slab_age_ma)
    lower_matrix_density = 3.01 - 0.5 * 0.0631 * np.log10(slab_age_ma)
    upper_porosity = 13.01 - 5.625 * np.log10(slab_age_ma)
    lower_porosity = upper_porosity * 0.5
    upper_density = 0.01 * (upper_porosity + 7.8) * 1.02 + (1 - 0.01 * (upper_porosity + 7.8)) * upper_matrix_density
    lower_density = 0.01 * (lower_porosity + 5.1) * 1.02 + (1 - 0.01 * (lower_porosity + 5.1)) * lower_matrix_density
    dike_density = 0.01 * (2.2 + 0.84) * 1.02 + (1 - 0.01 * (2.2 + 0.84)) * 2.98
    gabbro_density = 0.01 * 0.7 * 1.02 + (1 - 0.01 * 0.7) * 2.99
    upper_h2o_max = (103.1 - 34 * upper_matrix_density) + (0.17 * (13.01 - upper_porosity))
    lower_h2o_max = (103.1 - 34 * lower_matrix_density) + (0.17 * (13.01 - lower_porosity))
    upper_k2o = 11.58 - 3.823 * upper_matrix_density
    lower_k2o = 11.58 - 3.823 * lower_matrix_density
    return AlteredCrustProperties(
        upper_density=upper_density,
        lower_density=lower_density,
        dike_density=dike_density,
        gabbro_density=gabbro_density,
        upper_h2o_max=upper_h2o_max,
        lower_h2o_max=lower_h2o_max,
        upper_k2o=upper_k2o,
        lower_k2o=lower_k2o,
    )


def layer_depths(params: SlabParams, aoc: AlteredCrustProperties) -> LayerDepths:
    """
    Convert layer thicknesses to the mass-scaled z grid used by the model.

    The sediment boundary in this dehydration grid uses the incoming dry
    sediment column converted to the equivalent thickness at eclogite density.
    The Syracuse et al. (2010) sediment thickness is used separately when
    translating path identifiers into physical positions.
    """
    sediment_bulk_density = 1.6
    sed_depth_for_dehydration = params.dry_sediment_thickness_m / 1000
    sediment_base = sed_depth_for_dehydration * (sediment_bulk_density / 3.3)
    upper_crust_base = sediment_base + (aoc.upper_density / 3.3) * 0.3
    lower_crust_base = upper_crust_base + (aoc.lower_density / 3.3) * 0.3
    dike_base = lower_crust_base + (aoc.dike_density / 3.3) * 1.4
    gabbro_base = dike_base + (aoc.gabbro_density / 3.3) * 5
    return LayerDepths(
        sediment_base=sediment_base,
        upper_crust_base=upper_crust_base,
        lower_crust_base=lower_crust_base,
        dike_base=dike_base,
        gabbro_base=gabbro_base,
    )


def build_grids(crusts: np.ndarray, grid_size: float):
    """
    Build x-z grids from the slab path cloud.

    The accepted path points are stored in their source-order positions before
    interpolation. This preserves the gridding support used for the published
    calculation.
    """
    keep = (crusts[:, 0] < np.nanmax(crusts[:, 0]) - 30) & (crusts[:, 4] <= 7) & (crusts[:, 4] > -12)
    last_kept = int(np.flatnonzero(keep)[-1]) + 1
    trimmed = np.zeros((last_kept, 5))
    trimmed[keep[:last_kept], :] = crusts[:last_kept, :][keep[:last_kept], :]

    xv = range_not_past_stop(30, grid_size, np.nanmax(trimmed[:, 0]))
    zv = range_not_past_stop(-12, grid_size, 7)
    xgrid, zgrid = np.meshgrid(xv, zv)
    points = trimmed[:, [0, 4]]
    tgrid = griddata(points, trimmed[:, 2], (xgrid, zgrid), method="cubic")
    pgrid = griddata(points, trimmed[:, 3], (xgrid, zgrid), method="cubic")
    ygrid = griddata(points, trimmed[:, 1], (xgrid, zgrid), method="cubic")
    return xgrid, zgrid, tgrid, pgrid, ygrid


def h2o_capacity_interpolator(path: Path):
    """
    Read an H2O capacity table as a pressure-temperature interpolator.

    The tables use pressure columns and temperature rows. Values inside the
    table are linearly interpolated; points outside the table take the nearest
    tabulated value.
    """
    table = pd.read_excel(path, header=None).to_numpy(dtype=float)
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


def interpolate_h2o_capacity(interp, pgrid: np.ndarray, tgrid: np.ndarray) -> np.ndarray:
    points = np.column_stack((pgrid.ravel(), tgrid.ravel()))
    linear, nearest = interp
    values = linear(points)
    outside = np.isnan(values)
    if np.any(outside):
        values[outside] = nearest(points[outside])
    return values.reshape(pgrid.shape)


def cumulative_concentration(values: np.ndarray, masses: np.ndarray) -> np.ndarray:
    cumulative_mass = np.cumsum(np.where(np.isnan(masses), 0.0, masses))
    out = np.full_like(values, np.nan, dtype=float)
    out[0] = 0
    for c in range(1, len(values)):
        with np.errstate(invalid="ignore", divide="ignore"):
            out[c] = out[c - 1] * cumulative_mass[c - 1] / cumulative_mass[c] + values[c] * masses[c] / cumulative_mass[c]
        if np.isnan(out[c]):
            out[c] = out[c - 1]
    return out


def cumulative_isotope(isotopes: np.ndarray, b_conc: np.ndarray, masses: np.ndarray, cumulative_b: np.ndarray) -> np.ndarray:
    cumulative_mass = np.cumsum(np.where(np.isnan(masses), 0.0, masses))
    out = np.full_like(isotopes, np.nan, dtype=float)
    for c in range(1, len(isotopes)):
        if not np.isnan(isotopes[c]) and np.isnan(out[c - 1]):
            out[c] = isotopes[c]
        elif np.isnan(isotopes[c]) and not np.isnan(out[c - 1]):
            out[c] = out[c - 1]
        elif not np.isnan(isotopes[c]) and not np.isnan(out[c - 1]):
            out[c] = (
                (cumulative_mass[c - 1] / cumulative_mass[c]) * out[c - 1] * cumulative_b[c - 1]
                + (masses[c] / cumulative_mass[c]) * isotopes[c] * b_conc[c]
            ) / cumulative_b[c]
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


def run_model(slab_name: str = "40_S_Marianas", grid_size: float = 0.1, coupling_depth_km: float = 80):
    """Run the slab dehydration and B isotope calculation."""
    params = load_slab_params(slab_name)
    crusts = load_van_keken_crusts(
        DATA_DIR / f"{params.name}_slabpaths.003",
        params.sediment_thickness_for_path_remap_km,
    )
    aoc = jarrard_aoc_model(params)
    depths = layer_depths(params, aoc)
    x, z, tgrid, pgrid, ygrid = build_grids(crusts, grid_size)
    n_rows, n_cols = z.shape

    # Row indices for layer boundaries in the model grid. The z coordinate is
    # positive above the sediment top and negative into the slab.
    slab_top_row = nearest_index(z[:, 0], 0)
    crust_base_row_from_paths = nearest_index(z[:, 0], -depths.gabbro_base)
    sediment_base_row = nearest_index(z[:, 0], -depths.sediment_base)
    upper_crust_base_row = nearest_index(z[:, 0], -depths.upper_crust_base)
    lower_crust_base_row = nearest_index(z[:, 0], -depths.lower_crust_base)
    dike_base_row = nearest_index(z[:, 0], -depths.dike_base)
    gabbro_base_row = nearest_index(z[:, 0], -depths.gabbro_base)
    mantle_base_row = nearest_index(z[:, 0], -(depths.gabbro_base + 1.5))

    # Column where slab-top depth reaches the prescribed coupling depth.
    coupling_col = nearest_index(ygrid[slab_top_row, :], -coupling_depth_km)
    ce_b_transition_col = int(np.flatnonzero(tgrid[slab_top_row, :] > 726)[0])

    # Structural H2O capacities. DMM and pelite are from Hacker-style Perple_X
    # outputs; MORB uses Schmidt and Poli (1998), modified with higher-P
    # amphibole after Forneris and Holloway.
    dmm_h2o = interpolate_h2o_capacity(h2o_capacity_interpolator(DATA_DIR / "HackerDMM2.xls"), pgrid, tgrid)
    morb_h2o = interpolate_h2o_capacity(h2o_capacity_interpolator(DATA_DIR / "SchmidtMORBMod.xls"), pgrid, tgrid)
    pelite_h2o = interpolate_h2o_capacity(h2o_capacity_interpolator(DATA_DIR / "HackerPelite2.xls"), pgrid, tgrid)

    # Phengite is parameterized from K2O rather than solved as a phase mode.
    # The constants below specify the assumed H2O and K2O contents of phengite.
    h2o_in_phengite = 0.04
    k2o_in_phengite = 0.09

    # Layer-specific caps and K2O values for dikes and gabbro.
    dike_h2o_max = 1.5
    gabbro_h2o_max = 0.5
    dike_k2o = 0.014
    gabbro_k2o = 0.06

    # Cell-wise solid properties. Concentrations are carried from left to right
    # along the slab path as the slab heats and dehydrates.
    h2o = np.zeros_like(tgrid)       # retained structural H2O, wt%
    k2o = np.zeros_like(tgrid)       # bulk/residual K2O used to parameterize phengite
    phen = np.zeros_like(tgrid)      # parameterized phengite abundance
    mass = np.ones_like(tgrid)       # residual solid mass relative to initial cell mass
    h2o_loss = np.zeros_like(tgrid)  # H2O released between adjacent path columns

    for r in range(slab_top_row + 1):
        for c in range(n_cols):
            if r >= sediment_base_row:
                h2o[r, c] = max(pelite_h2o[r, c] - 1.5, 0)
                k2o[r, c] = np.clip((-0.1224 * tgrid[r, c] + 104.04) * 0.09, 0, params.sediment_k2o)
                phen[r, c] = 100 * k2o_in_phengite * k2o[r, c]
                h2o[r, c] = min(h2o[r, c] + h2o_in_phengite * phen[r, c], params.sediment_h2o)
            elif r >= upper_crust_base_row:
                k2o[r, c] = aoc.upper_k2o
                phen[r, c] = 100 * k2o_in_phengite * k2o[r, c]
                h2o[r, c] = min(max(morb_h2o[r, c] - 0.08, 0) + h2o_in_phengite * phen[r, c], aoc.upper_h2o_max)
            elif r >= lower_crust_base_row:
                k2o[r, c] = aoc.lower_k2o
                phen[r, c] = 100 * k2o_in_phengite * k2o[r, c]
                h2o[r, c] = min(max(morb_h2o[r, c] - 0.08, 0) + h2o_in_phengite * phen[r, c], aoc.lower_h2o_max)
            elif r >= dike_base_row:
                k2o[r, c] = dike_k2o
                phen[r, c] = 100 * k2o_in_phengite * k2o[r, c]
                h2o[r, c] = min(max(morb_h2o[r, c] - 0.08, 0) + h2o_in_phengite * phen[r, c], dike_h2o_max)
            elif r >= crust_base_row_from_paths:
                k2o[r, c] = gabbro_k2o
                phen[r, c] = 100 * k2o_in_phengite * k2o[r, c]
                h2o[r, c] = min(max(morb_h2o[r, c] - 0.08, 0) + h2o_in_phengite * phen[r, c], gabbro_h2o_max)
            elif r >= mantle_base_row:
                h2o[r, c] = min(dmm_h2o[r, c], 3)

            if c > 0:
                # H2O only decreases down the slab path. Losses smaller than
                # 0.1 wt% are suppressed to prevent tiny interpolation-scale
                # oscillations from being treated as discrete dehydration events.
                if h2o[r, c] > h2o[r, c - 1]:
                    h2o[r, c] = h2o[r, c - 1]
                if h2o[r, c] > h2o[r, c - 1] - 0.1:
                    h2o[r, c] = h2o[r, c - 1]

    # Fluids are tracked from the shallow slab mantle upward to the sediment
    # surface. This row is the bottom of the active reacting column.
    reaction_base_row = mantle_base_row

    # B fractionation from Wunder et al. (2005). B partition coefficients are
    # based on Kessel (2005) and Marschall et al. (2006), mixed according to
    # the parameterized phengite content.
    delta_b = -10.69 * (1000 / (tgrid + 273.15)) + 3.88
    b_kd = 0.011 * (1 - phen * 0.01) + 0.72 * phen * 0.01

    b = np.zeros_like(tgrid)     # residual solid B concentration, ppm
    d11b = np.zeros_like(tgrid)  # residual solid B isotope composition, per mil

    b_slab_mantle = 10
    d11b_slab_mantle = 20
    d11b_uc = 1.2
    d11b_dike = 5
    b_gabbro = gabbro_k2o * 41.127 + 2.336

    b[sediment_base_row : slab_top_row + 1, 0] = params.sediment_b
    b[dike_base_row:lower_crust_base_row, 0] = dike_k2o * 41.127 + 2.336
    b[reaction_base_row:dike_base_row, 0] = b_gabbro
    b[lower_crust_base_row:upper_crust_base_row, 0] = aoc.lower_k2o * 41.127 + 2.336
    b[upper_crust_base_row:sediment_base_row, 0] = aoc.upper_k2o * 41.127 + 2.336
    b[mantle_base_row:gabbro_base_row, 0] = b_slab_mantle

    # Sediment d11B is set to 0 per mil for this model run.
    d11b[sediment_base_row : slab_top_row + 1, 0] = 0
    d11b[dike_base_row:lower_crust_base_row, 0] = d11b_dike
    d11b[reaction_base_row:dike_base_row, 0] = d11b_dike
    d11b[upper_crust_base_row:sediment_base_row, 0] = d11b_uc
    d11b[lower_crust_base_row:upper_crust_base_row, 0] = d11b_uc
    d11b[mantle_base_row:gabbro_base_row, 0] = d11b_slab_mantle

    # Incremental liquid properties for each path column. The liquid is reset
    # at the start of each column and then accumulates upward through the slab.
    inc_liq_mass = np.full(n_cols, np.nan)
    inc_b = np.full(n_cols, np.nan)
    inc_h2o = np.full(n_cols, np.nan)
    inc_d11b = np.full(n_cols, np.nan)

    for c in range(1, n_cols):
        liquid_mass = 0.0
        liquid_b = 0.0
        liquid_d11b = np.nan
        if c >= coupling_col:
            n_reacting_rows = n_rows - reaction_base_row - 1
        else:
            n_reacting_rows = slab_top_row - reaction_base_row

        for j in range(n_reacting_rows + 1):
            r = reaction_base_row + j
            if j > slab_top_row - reaction_base_row:
                continue

            liquid_mass_in = liquid_mass
            h2o_loss[r, c] = h2o[r, c - 1] - h2o[r, c]
            liquid_mass += 0.01 * h2o_loss[r, c]
            total_mass = liquid_mass_in + mass[r, c - 1]
            fi = liquid_mass / total_mass
            fo = liquid_mass_in / total_mass

            if fo > 0:
                bulk_b = fo * liquid_b + (1 - fo) * b[r, c - 1]
                bulk_k = (1 - fo) * k2o[r, c - 1]
                if b[r, c - 1] > 0:
                    bulk_d11b = (
                        fo * liquid_b * liquid_d11b
                        + (1 - fo) * b[r, c - 1] * d11b[r, c - 1]
                    ) / bulk_b
                else:
                    bulk_d11b = liquid_d11b
            else:
                bulk_b = b[r, c - 1]
                bulk_k = k2o[r, c - 1]
                bulk_d11b = d11b[r, c - 1]

            if fi > 0:
                # Fluid generated deeper in the same vertical column is mixed
                # with the local rock. The mixture loses B to the liquid
                # according to the effective B partition coefficient, which is
                # controlled by parameterized phengite abundance.
                f = fi
                old_bulk_phen = k2o_in_phengite * bulk_k
                liquid_mass = f * total_mass
                mass[r, c:] = (1 - f) * total_mass
                phen[r, c:] = 100 * old_bulk_phen * total_mass / mass[r, c]

                phen_h_mod = h2o_in_phengite * (phen[r, c - 1] * mass[r, c - 1] - phen[r, c] * mass[r, c])
                h2o[r, c:] = h2o[r, c:] - phen_h_mod
                if h2o[r, c] < 0:
                    h2o[r, c:] = 0
                h2o_loss[r, c] = h2o[r, c - 1] - h2o[r, c]
                b_kd[r, c:] = 0.011 * (1 - 0.01 * phen[r, c]) + 0.72 * 0.01 * phen[r, c]

                liquid_b = (bulk_b / f) * (1 - (1 - f) ** (1 / b_kd[r, c]))
                residual_b = (bulk_b - f * liquid_b) / (1 - f)
                d11b[r, c] = (bulk_b * bulk_d11b + f * liquid_b * delta_b[r, c]) / (
                    f * liquid_b + residual_b - f * residual_b
                )
                liquid_d11b = d11b[r, c] - delta_b[r, c]
                b[r, c] = np.round(residual_b, 8)
            else:
                b[r, c] = np.round(bulk_b, 8)
                d11b[r, c] = np.round(bulk_d11b, 8)
                k2o[r, c] = np.round(bulk_k, 8)

        inc_liq_mass[c] = liquid_mass
        inc_b[c] = liquid_b
        inc_d11b[c] = liquid_d11b
        inc_h2o[c] = np.sum(h2o_loss[reaction_base_row : reaction_base_row + n_reacting_rows + 1, c]) / liquid_mass if liquid_mass > 0 else 0

    cum_b = cumulative_concentration(inc_b, inc_liq_mass)
    cum_d11b = cumulative_isotope(inc_d11b, inc_b, inc_liq_mass, cum_b)

    # Cooper et al. (2012) H2O/Ce parameterization:
    # H2O/Ce = exp(16.81 - 0.0109 * (T - 2.5 * (-D - 124))).
    # Ce/B is inferred from modeled liquid B and an assumed liquid H2O content.
    # The shallow forearc fluid Ce/B branch is applied until the slab top
    # exceeds 726 C. After that switch, liquid H2O is set to 30 wt% at 726 C
    # and decreases linearly to 15 wt% at 950 C.
    slab_top_depths = ygrid[slab_top_row, :]
    slab_top_temp = tgrid[slab_top_row, :]
    avg_top_km_temp = np.mean(tgrid[slab_top_row - 10 : slab_top_row + 1, :], axis=0)
    inc_b_for_plot = inc_b.copy()
    inc_b_for_plot[inc_b_for_plot == 0] = np.nan
    h2o_ce = np.exp(16.81 - 0.0109 * (avg_top_km_temp - 2.5 * (-slab_top_depths - 124)))
    liquid_h2o_ppm = liquid_h2o_wt_for_ce_b(slab_top_temp) * 10_000
    b_ce = h2o_ce * inc_b_for_plot / liquid_h2o_ppm
    inc_ce_b = 1 / b_ce
    inc_ce_b[: ce_b_transition_col + 1] = 0.045 / inc_b_for_plot[: ce_b_transition_col + 1]
    inc_ce = inc_ce_b * inc_b_for_plot

    cumulative_mass = np.cumsum(np.where(np.isnan(inc_liq_mass), 0.0, inc_liq_mass))
    post_mass = cumulative_mass - cumulative_mass[coupling_col - 1]
    post_b = np.full(n_cols, np.nan)
    post_ce = np.full(n_cols, np.nan)
    post_d11b = np.full(n_cols, np.nan)
    post_b[coupling_col - 1] = 0
    post_ce[coupling_col - 1] = 0

    for c in range(coupling_col, n_cols):
        with np.errstate(invalid="ignore", divide="ignore"):
            post_b[c] = post_b[c - 1] * post_mass[c - 1] / post_mass[c] + inc_b[c] * inc_liq_mass[c] / post_mass[c]
            post_ce[c] = post_ce[c - 1] * post_mass[c - 1] / post_mass[c] + inc_ce[c] * inc_liq_mass[c] / post_mass[c]
        if np.isnan(post_b[c]):
            post_b[c] = post_b[c - 1]
        if np.isnan(post_ce[c]):
            post_ce[c] = post_ce[c - 1]
        if not np.isnan(inc_d11b[c]) and np.isnan(post_d11b[c - 1]):
            post_d11b[c] = inc_d11b[c]
        elif np.isnan(inc_d11b[c]) and not np.isnan(post_d11b[c - 1]):
            post_d11b[c] = post_d11b[c - 1]
        elif not np.isnan(inc_d11b[c]) and not np.isnan(post_d11b[c - 1]):
            post_d11b[c] = (
                (post_mass[c - 1] / post_mass[c]) * post_d11b[c - 1] * post_b[c - 1]
                + (inc_liq_mass[c] / post_mass[c]) * inc_d11b[c] * inc_b[c]
            ) / post_b[c]

    cumulative_b = np.r_[cum_b[: coupling_col + 1], post_b[coupling_col + 1 :]]
    cumulative_ce = np.r_[cumulative_concentration(inc_ce, inc_liq_mass)[: coupling_col + 1], post_ce[coupling_col + 1 :]]
    cumulative_d11b = np.r_[cum_d11b[: coupling_col + 1], post_d11b[coupling_col + 1 :]]
    cumulative_ce_b = np.divide(
        cumulative_ce,
        cumulative_b,
        out=np.full_like(cumulative_ce, np.nan, dtype=float),
        where=np.isfinite(cumulative_ce) & np.isfinite(cumulative_b) & (cumulative_b != 0),
    )

    output = pd.DataFrame(
        {
            "trench_distance_km": x[0, :],
            "slab_top_temp_c": slab_top_temp,
            "slab_top_depth_km": -slab_top_depths,
            "liquid_h2o_for_ce_b_wt": liquid_h2o_wt_for_ce_b(slab_top_temp),
            "incremental_ce_b": inc_ce_b,
            "incremental_b_ppm": inc_b_for_plot,
            "incremental_d11b": inc_d11b,
            "cumulative_ce_b": cumulative_ce_b,
            "cumulative_d11b": cumulative_d11b,
            "cumulative_d11b_all": cum_d11b,
            "cumulative_d11b_post_coupling": post_d11b,
            "cumulative_b_ppm": cumulative_b,
            "incremental_fluid_mass": inc_liq_mass,
            "incremental_fluid_h2o": inc_h2o,
        }
    )

    return ModelResult(
        params=params,
        x=x,
        z=z,
        h2o=h2o,
        coupling_col=coupling_col,
        ce_b_transition_col=ce_b_transition_col,
        slab_top_row=slab_top_row,
        crust_base_row=reaction_base_row,
        incremental_b=inc_b_for_plot,
        incremental_ce_b=inc_ce_b,
        incremental_d11b=inc_d11b,
        slab_top_depths=slab_top_depths,
        cumulative_d11b_all=cum_d11b,
        cumulative_d11b_post_coupling=post_d11b,
        cumulative_ce_b=cumulative_ce_b,
        cumulative_d11b=cumulative_d11b,
        output=output,
    )

