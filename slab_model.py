"""
Slab dehydration and boron isotope model.

Implements the calculation described in the Supplementary Text ("Additional
details of the slab dehydration and boron isotope model"). One call to
run_model() gives everything plotted in Figs. 3c-d, 4, 9 and S2-S4:

  * residual structural H2O, B and d11B in the slab,
  * incremental slab liquids (B, d11B, Ce/B) leaving the slab surface,
  * cumulative forearc and wedge liquids,
  * passive tracers recording which slab layer the B started in.

Grid convention: rows are position relative to the top of the sediment
(z, km; negative into the slab, positive above it) and columns are distance
from the trench. Row index increases upward.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, griddata


DATA_DIR = Path(__file__).resolve().parent / "input_data"

GRID_SPACING_KM = 0.1
COUPLING_DEPTH_KM = 80.0
ECLOGITE_DENSITY = 3.3         # g/cm3, reference density of the mass-scaled depth coordinate
SEDIMENT_BULK_DENSITY = 1.6    # g/cm3

# Layer thicknesses (km) below the sediment; the calculation extends 1.5 km
# into the slab mantle.
EXTRUSIVES_THICKNESS_KM = 0.3  # each of upper and lower extrusives
SHEETED_DIKES_THICKNESS_KM = 1.4
GABBRO_THICKNESS_KM = 5.0
SLAB_MANTLE_THICKNESS_KM = 1.5

# Phengite is parameterized from K2O: 9 wt% K2O and 4 wt% H2O in phengite.
K2O_IN_PHENGITE = 0.09
H2O_IN_PHENGITE = 0.04

# Constant values for the layers that are not age dependent (Jarrard, 2003).
SHEETED_DIKES_K2O = 0.014
GABBRO_K2O = 0.06
SHEETED_DIKES_H2O_MAX = 1.5
GABBRO_H2O_MAX = 0.5
SLAB_MANTLE_H2O_MAX = 3.0

# Bulk B partition coefficients: phengite-free (Kessel et al., 2005) and
# phengite (Marschall et al., 2006).
B_KD_PHENGITE_FREE = 0.011
B_KD_PHENGITE = 0.72

# Ce/B of slab liquids. Above 726 C at the slab top, H2O/Ce follows Cooper et
# al. (2012). Cooler forearc liquids are aqueous fluids with a fixed Ce
# content, from a sediment solid/fluid LREE partition coefficient of 700
# (Spandler et al., 2007).
CE_B_TRANSITION_TEMPERATURE_C = 726.0
FOREARC_FLUID_CE_PPM = 0.045

# Slab layers, from the top down. The same names label the provenance tracers.
LAYERS = ("sediment", "upper_extrusives", "lower_extrusives", "sheeted_dikes", "gabbro", "slab_mantle")

# Initial d11B of each layer (table S1).
TABLE_S1_D11B = {
    "sediment": 0.0,
    "upper_extrusives": 1.2,
    "lower_extrusives": 1.2,
    "sheeted_dikes": 5.0,
    "gabbro": 5.0,
    "slab_mantle": 20.0,
}
SLAB_MANTLE_B_PPM = 10.0


@dataclass(frozen=True)
class Slab:
    """Thermal model file and incoming-plate parameters for one subduction zone."""

    name: str
    path_file: str                      # farbi_2 slab paths of van Keken et al.
    path_sediment_thickness_km: float   # Syracuse et al. (2010); only positions the path levels
    slab_age_ma: float
    dry_sediment_thickness_m: float     # sets the sediment mass in the dehydration grid
    sediment_h2o: float                 # wt%
    sediment_k2o: float                 # wt%
    sediment_b: float                   # ppm


SLABS = {
    "S_Marianas": Slab(
        name="S Marianas",
        path_file="40_S_Marianas_slabpaths.003",
        path_sediment_thickness_km=0.2,
        slab_age_ma=151.6,
        dry_sediment_thickness_m=210.0,
        sediment_h2o=6.79,
        sediment_k2o=1.36,
        sediment_b=37.4,
    ),
    "SC_Chile": Slab(
        name="SC Chile",
        path_file="17_SC_Chile_slabpaths.003",
        path_sediment_thickness_km=1.3,
        slab_age_ma=23.5,
        dry_sediment_thickness_m=200.0,
        sediment_h2o=5.81,
        sediment_k2o=1.76,
        sediment_b=30.0,
    ),
}


@dataclass(frozen=True)
class AlternativeProfile:
    """
    Alternative initial slab composition of Fig. 9b.

    B and d11B are imposed as three uniform intervals of depth beneath the
    slab surface, replacing the layer-by-layer values of table S1.
    """

    upper_depth_km: float = 0.5
    lower_depth_km: float = 2.0
    b_ppm: tuple = (49.0, 10.0, 1.0)
    d11b: tuple = (14.0, -2.0, -7.0)

    def at_depth(self, depth_km):
        intervals = [depth_km < self.upper_depth_km, depth_km < self.lower_depth_km]
        b = np.select(intervals, list(self.b_ppm[:2]), default=self.b_ppm[2])
        d11b = np.select(intervals, list(self.d11b[:2]), default=self.d11b[2])
        return b.astype(float), d11b.astype(float)


@dataclass
class ModelResult:
    slab: Slab
    thermal_path: Slab
    composition: str            # "original" (table S1) or "alternative"
    x_grid: np.ndarray          # distance from trench, km
    z_grid: np.ndarray          # position relative to slab top, km
    slab_top_row: int
    coupling_col: int
    residual_h2o: np.ndarray    # wt%
    residual_b: np.ndarray      # ppm
    residual_d11b: np.ndarray
    residual_b_by_layer: np.ndarray           # (layer, row, column), ppm
    initial_depth_km: np.ndarray              # depth below slab surface of the reacting rows
    initial_b: np.ndarray
    initial_d11b: np.ndarray
    liquids: pd.DataFrame                     # one row per distance column
    cumulative_b_fraction_by_layer: np.ndarray  # (layer, column)

    @property
    def trench_distance_km(self):
        return self.x_grid[0, :]

    @property
    def coupling_distance_km(self):
        return float(self.x_grid[0, self.coupling_col])


def nearest_index(values, target):
    return int(np.nanargmin(np.abs(values - target)))


def grid_axis(start, step, stop):
    """Regularly spaced values from start that do not pass stop."""
    n = int(np.floor((stop - start) / step + 1e-12))
    return start + step * np.arange(n + 1)


def load_slab_paths(path: Slab):
    """
    Read a van Keken et al. slab path file.

    Columns are x, y, T, p, ic, isz, s (km, km, C, GPa). The level identifier
    ic is converted to position relative to the top of the sediment:

      90-97    above the sediment, 1 km apart
      98       top of sediment
      100      top of igneous crust
      101      upper volcanics, 150 m into the crust
      102      lower volcanics, 450 m
      103      dikes, 1.4 km
      104-108  gabbro, 2.5 to 6.5 km
      109-120  slab mantle, 7.5, 8.5, ... km

    Level 99 is not used. Returns columns x, y, T, p, z.
    """
    paths = np.loadtxt(DATA_DIR / path.path_file)
    ic = paths[:, 4]
    sediment = path.path_sediment_thickness_km
    z = np.full(paths.shape[0], np.nan)
    z[ic == 98] = 0.0
    z[ic == 100] = -sediment
    z[ic == 101] = -sediment - 0.150
    z[ic == 102] = -sediment - 0.450
    z[ic == 103] = -sediment - 1.4
    z[ic > 103] = -(ic[ic > 103] - 101.5) - sediment
    z[ic < 98] = -ic[ic < 98] + 98
    keep = np.isfinite(z)
    return np.column_stack((paths[keep, 0], paths[keep, 1], paths[keep, 2], paths[keep, 3], z[keep]))


def build_grids(path_points):
    """
    Interpolate the slab paths onto the regular 100 x 100 m model grid.

    Points within 30 km of the end of the path, or outside -12 < z <= 7 km,
    are not used. Excluded points ahead of the last accepted one are left in
    the point list as zeros, as in the original calculation, so that the
    interpolation is unchanged.
    """
    x, z = path_points[:, 0], path_points[:, 4]
    keep = (x < np.nanmax(x) - 30) & (z <= 7) & (z > -12)
    n = int(np.flatnonzero(keep)[-1]) + 1
    points = np.zeros((n, 5))
    points[keep[:n], :] = path_points[:n, :][keep[:n], :]

    x_grid, z_grid = np.meshgrid(
        grid_axis(30, GRID_SPACING_KM, np.nanmax(points[:, 0])),
        grid_axis(-12, GRID_SPACING_KM, 7),
    )
    xz = points[:, [0, 4]]
    temperature = griddata(xz, points[:, 2], (x_grid, z_grid), method="cubic")
    pressure = griddata(xz, points[:, 3], (x_grid, z_grid), method="cubic")
    depth = griddata(xz, points[:, 1], (x_grid, z_grid), method="cubic")
    return x_grid, z_grid, temperature, pressure, depth


def h2o_capacity(filename, pressure, temperature):
    """
    Maximum structurally bound H2O (wt%) from a P-T lookup table.

    Tables have pressure along the first row and temperature down the first
    column. Values are interpolated linearly, with the nearest tabulated
    value used outside the table.
    """
    table = pd.read_excel(DATA_DIR / filename, header=None).to_numpy(dtype=float)
    axes = (table[0, 1:], table[1:, 0])
    values = table[1:, 1:].T
    linear = RegularGridInterpolator(axes, values, method="linear", bounds_error=False, fill_value=np.nan)
    nearest = RegularGridInterpolator(axes, values, method="nearest", bounds_error=False, fill_value=None)

    points = np.column_stack((pressure.ravel(), temperature.ravel()))
    capacity = linear(points)
    outside = np.isnan(capacity)
    if np.any(outside):
        capacity[outside] = nearest(points[outside])
    return capacity.reshape(pressure.shape)


def altered_crust(slab_age_ma):
    """
    Density, maximum H2O and K2O of altered oceanic crust (Jarrard, 2003).

    Upper and lower extrusives depend on plate age; dikes and gabbro are
    constant. Densities in g/cm3, H2O and K2O in wt%.
    """
    log_age = np.log10(slab_age_ma)
    upper_matrix_density = 3.01 - 0.0631 * log_age
    lower_matrix_density = 3.01 - 0.5 * 0.0631 * log_age
    upper_porosity = 13.01 - 5.625 * log_age
    lower_porosity = upper_porosity * 0.5
    return {
        "upper_density": 0.01 * (upper_porosity + 7.8) * 1.02
        + (1 - 0.01 * (upper_porosity + 7.8)) * upper_matrix_density,
        "lower_density": 0.01 * (lower_porosity + 5.1) * 1.02
        + (1 - 0.01 * (lower_porosity + 5.1)) * lower_matrix_density,
        "dike_density": 0.01 * (2.2 + 0.84) * 1.02 + (1 - 0.01 * (2.2 + 0.84)) * 2.98,
        "gabbro_density": 0.01 * 0.7 * 1.02 + (1 - 0.01 * 0.7) * 2.99,
        "upper_h2o_max": (103.1 - 34 * upper_matrix_density) + (0.17 * (13.01 - upper_porosity)),
        "lower_h2o_max": (103.1 - 34 * lower_matrix_density) + (0.17 * (13.01 - lower_porosity)),
        "upper_k2o": 11.58 - 3.823 * upper_matrix_density,
        "lower_k2o": 11.58 - 3.823 * lower_matrix_density,
    }


def layer_rows(slab: Slab, crust, z):
    """
    Row slices of each slab layer.

    Layer thicknesses are scaled by layer density / eclogite density so that
    equal intervals of z carry equal rock mass. The sediment is the dry
    sediment column at its bulk density.
    """
    sediment_base = (slab.dry_sediment_thickness_m / 1000) * (SEDIMENT_BULK_DENSITY / ECLOGITE_DENSITY)
    upper_base = sediment_base + (crust["upper_density"] / ECLOGITE_DENSITY) * EXTRUSIVES_THICKNESS_KM
    lower_base = upper_base + (crust["lower_density"] / ECLOGITE_DENSITY) * EXTRUSIVES_THICKNESS_KM
    dike_base = lower_base + (crust["dike_density"] / ECLOGITE_DENSITY) * SHEETED_DIKES_THICKNESS_KM
    gabbro_base = dike_base + (crust["gabbro_density"] / ECLOGITE_DENSITY) * GABBRO_THICKNESS_KM
    mantle_base = gabbro_base + SLAB_MANTLE_THICKNESS_KM

    top = nearest_index(z, 0.0)
    boundaries = (sediment_base, upper_base, lower_base, dike_base, gabbro_base, mantle_base)
    bases = [nearest_index(z, -depth) for depth in boundaries]
    rows = {"sediment": slice(bases[0], top + 1)}
    for layer, upper, lower in zip(LAYERS[1:], bases[:-1], bases[1:]):
        rows[layer] = slice(lower, upper)
    return rows


def b_from_k2o(k2o):
    """Linear B-K2O relation of Turner et al. for the igneous crust (ppm, wt%)."""
    return k2o * 41.127 + 2.336


def structural_h2o(slab: Slab, crust, rows, temperature, pressure):
    """
    Structural H2O (wt%), K2O (wt%) and phengite (wt%) of the slab before any
    liquid transport.

    H2O capacity comes from lookup tables: pelite and depleted mantle from
    Perple_X calculations, MORB after Schmidt and Poli (1998) modified for
    high-pressure amphibole after Forneris and Holloway (2003). H2O held in
    phengite is added and each layer is capped at its initial H2O content.
    """
    pelite = h2o_capacity("HackerPelite2.xls", pressure, temperature)
    morb = h2o_capacity("SchmidtMORBMod.xls", pressure, temperature)
    dmm = h2o_capacity("HackerDMM2.xls", pressure, temperature)

    h2o = np.zeros_like(temperature)
    k2o = np.zeros_like(temperature)
    phengite = np.zeros_like(temperature)

    # Sediment K2O falls through the hydrous melting interval to represent
    # phengite consumption (Skora and Blundy, 2010).
    r = rows["sediment"]
    k2o[r] = np.clip((-0.1224 * temperature[r] + 104.04) * 0.09, 0, slab.sediment_k2o)
    phengite[r] = 100 * K2O_IN_PHENGITE * k2o[r]
    h2o[r] = np.minimum(np.maximum(pelite[r] - 1.5, 0) + H2O_IN_PHENGITE * phengite[r], slab.sediment_h2o)

    igneous = {
        "upper_extrusives": (crust["upper_k2o"], crust["upper_h2o_max"]),
        "lower_extrusives": (crust["lower_k2o"], crust["lower_h2o_max"]),
        "sheeted_dikes": (SHEETED_DIKES_K2O, SHEETED_DIKES_H2O_MAX),
        "gabbro": (GABBRO_K2O, GABBRO_H2O_MAX),
    }
    for layer, (layer_k2o, h2o_max) in igneous.items():
        r = rows[layer]
        k2o[r] = layer_k2o
        phengite[r] = 100 * K2O_IN_PHENGITE * layer_k2o
        h2o[r] = np.minimum(np.maximum(morb[r] - 0.08, 0) + H2O_IN_PHENGITE * phengite[r], h2o_max)

    r = rows["slab_mantle"]
    h2o[r] = np.minimum(dmm[r], SLAB_MANTLE_H2O_MAX)

    # H2O can only decrease along the slab path, and decreases smaller than
    # 0.1 wt% are deferred so that interpolation noise is not treated as
    # dehydration.
    for c in range(1, h2o.shape[1]):
        previous = h2o[:, c - 1]
        h2o[:, c] = np.where(h2o[:, c] > previous, previous, h2o[:, c])
        h2o[:, c] = np.where(h2o[:, c] > previous - 0.1, previous, h2o[:, c])

    return h2o, k2o, phengite


def cumulative_liquid(values, liquid_mass, start):
    """
    Running liquid-mass-weighted mean of incremental liquid concentrations,
    accumulated from column `start` onward. `values` may be one series or one
    series per row.
    """
    mass = np.cumsum(np.where(np.isnan(liquid_mass), 0.0, liquid_mass))
    mass = mass - mass[start]
    out = np.full_like(values, np.nan, dtype=float)
    out[..., start] = 0.0
    for c in range(start + 1, values.shape[-1]):
        with np.errstate(invalid="ignore", divide="ignore"):
            out[..., c] = out[..., c - 1] * mass[c - 1] / mass[c] + values[..., c] * liquid_mass[c] / mass[c]
        out[..., c] = np.where(np.isnan(out[..., c]), out[..., c - 1], out[..., c])
    return out


def cumulative_liquid_d11b(d11b, b, liquid_mass, cumulative_b, start):
    """Running B-weighted mean d11B of the incremental liquids from column `start`."""
    mass = np.cumsum(np.where(np.isnan(liquid_mass), 0.0, liquid_mass))
    mass = mass - mass[start]
    out = np.full_like(d11b, np.nan, dtype=float)
    for c in range(start + 1, len(d11b)):
        if np.isnan(d11b[c]):
            out[c] = out[c - 1]
        elif np.isnan(out[c - 1]):
            out[c] = d11b[c]
        else:
            out[c] = (
                (mass[c - 1] / mass[c]) * out[c - 1] * cumulative_b[c - 1]
                + (liquid_mass[c] / mass[c]) * d11b[c] * b[c]
            ) / cumulative_b[c]
    return out


def liquid_h2o_wt(slab_top_temperature):
    """Liquid H2O content: 30 wt% at 726 C falling linearly to 15 wt% at 950 C."""
    return np.interp(slab_top_temperature, [CE_B_TRANSITION_TEMPERATURE_C, 950.0], [30.0, 15.0])


def run_model(slab="S_Marianas", thermal_path=None, composition=None):
    """
    Run the dehydration and B isotope calculation.

    slab          key of SLABS giving the incoming-plate parameters
    thermal_path  key of SLABS giving the P-T path (default: same as slab)
    composition   None for the initial composition of table S1, or an
                  AlternativeProfile
    """
    slab_key = slab
    slab = SLABS[slab_key]
    path = SLABS[thermal_path or slab_key]

    x_grid, z_grid, temperature, pressure, depth = build_grids(load_slab_paths(path))
    n_cols = z_grid.shape[1]
    z = z_grid[:, 0]

    crust = altered_crust(slab.slab_age_ma)
    rows = layer_rows(slab, crust, z)
    top = rows["sediment"].stop - 1
    base = rows["slab_mantle"].start
    coupling_col = nearest_index(depth[top, :], -COUPLING_DEPTH_KM)

    h2o, k2o, phengite = structural_h2o(slab, crust, rows, temperature, pressure)
    solid_mass = np.ones_like(h2o)   # residual solid mass relative to the initial cell

    # Initial B and d11B, with a tracer for the layer each cell's B starts in.
    b = np.zeros_like(h2o)
    d11b = np.zeros_like(h2o)
    b_by_layer = np.zeros((len(LAYERS),) + h2o.shape)
    if composition is None:
        layer_b = {
            "sediment": slab.sediment_b,
            "upper_extrusives": b_from_k2o(crust["upper_k2o"]),
            "lower_extrusives": b_from_k2o(crust["lower_k2o"]),
            "sheeted_dikes": b_from_k2o(SHEETED_DIKES_K2O),
            "gabbro": b_from_k2o(GABBRO_K2O),
            "slab_mantle": SLAB_MANTLE_B_PPM,
        }
        for layer in LAYERS:
            b[rows[layer], 0] = layer_b[layer]
            d11b[rows[layer], 0] = TABLE_S1_D11B[layer]
    else:
        b[base : top + 1, 0], d11b[base : top + 1, 0] = composition.at_depth(-z[base : top + 1])
    for i, layer in enumerate(LAYERS):
        b_by_layer[i, rows[layer], 0] = b[rows[layer], 0]

    initial_depth = -z[base : top + 1].copy()
    initial_b = b[base : top + 1, 0].copy()
    initial_d11b = d11b[base : top + 1, 0].copy()

    # Liquid-solid B isotope fractionation (Wunder et al., 2005) and the bulk
    # B partition coefficient, weighted by phengite mode.
    fractionation = -10.69 * (1000 / (temperature + 273.15)) + 3.88
    b_kd = B_KD_PHENGITE_FREE * (1 - phengite * 0.01) + B_KD_PHENGITE * phengite * 0.01

    incremental_mass = np.full(n_cols, np.nan)
    incremental_b = np.full(n_cols, np.nan)
    incremental_d11b = np.full(n_cols, np.nan)
    incremental_h2o = np.full(n_cols, np.nan)
    incremental_b_by_layer = np.full((len(LAYERS), n_cols), np.nan)

    # Liquid ascent and re-equilibration. Each column is one step along the
    # slab path. Within a column the liquid rises from the base of the modeled
    # slab mantle to the slab surface, equilibrating with every cell it passes.
    for c in range(1, n_cols):
        liquid_mass = 0.0
        liquid_b = 0.0
        liquid_d11b = np.nan
        liquid_b_by_layer = np.zeros(len(LAYERS))
        h2o_released = 0.0

        for r in range(base, top + 1):
            liquid_mass_in = liquid_mass
            liquid_mass += 0.01 * (h2o[r, c - 1] - h2o[r, c])
            total_mass = liquid_mass_in + solid_mass[r, c - 1]
            f_in = liquid_mass_in / total_mass   # liquid arriving from below
            f = liquid_mass / total_mass         # liquid leaving upward

            # Bulk composition of the rock plus the liquid arriving from below.
            if f_in > 0:
                bulk_b = f_in * liquid_b + (1 - f_in) * b[r, c - 1]
                bulk_b_by_layer = f_in * liquid_b_by_layer + (1 - f_in) * b_by_layer[:, r, c - 1]
                bulk_k2o = (1 - f_in) * k2o[r, c - 1]
                if b[r, c - 1] > 0:
                    bulk_d11b = (
                        f_in * liquid_b * liquid_d11b + (1 - f_in) * b[r, c - 1] * d11b[r, c - 1]
                    ) / bulk_b
                else:
                    bulk_d11b = liquid_d11b
            else:
                bulk_b = b[r, c - 1]
                bulk_b_by_layer = b_by_layer[:, r, c - 1].copy()
                bulk_k2o = k2o[r, c - 1]
                bulk_d11b = d11b[r, c - 1]

            if f > 0:
                liquid_mass = f * total_mass
                solid_mass[r, c:] = (1 - f) * total_mass

                # Phengite is conserved in the solid as it loses mass, or
                # consumed where K2O has decreased; H2O bound in consumed
                # phengite joins the liquid.
                phengite[r, c:] = 100 * (K2O_IN_PHENGITE * bulk_k2o) * total_mass / solid_mass[r, c]
                h2o[r, c:] -= H2O_IN_PHENGITE * (
                    phengite[r, c - 1] * solid_mass[r, c - 1] - phengite[r, c] * solid_mass[r, c]
                )
                if h2o[r, c] < 0:
                    h2o[r, c:] = 0
                b_kd[r, c:] = B_KD_PHENGITE_FREE * (1 - 0.01 * phengite[r, c]) + B_KD_PHENGITE * 0.01 * phengite[r, c]

                # Partition B between liquid and residue, then fractionate.
                liquid_b = (bulk_b / f) * (1 - (1 - f) ** (1 / b_kd[r, c]))
                residual_b = (bulk_b - f * liquid_b) / (1 - f)
                d11b[r, c] = (bulk_b * bulk_d11b + f * liquid_b * fractionation[r, c]) / (
                    f * liquid_b + residual_b - f * residual_b
                )
                liquid_d11b = d11b[r, c] - fractionation[r, c]
                b[r, c] = np.round(residual_b, 8)

                # Liquid and residue inherit the layer proportions of the bulk.
                if bulk_b > 0:
                    proportions = bulk_b_by_layer / bulk_b
                    liquid_b_by_layer = proportions * liquid_b
                    b_by_layer[:, r, c] = proportions * residual_b
                else:
                    liquid_b_by_layer[:] = 0.0
                    b_by_layer[:, r, c] = 0.0
            else:
                b[r, c] = np.round(bulk_b, 8)
                b_by_layer[:, r, c] = bulk_b_by_layer
                d11b[r, c] = np.round(bulk_d11b, 8)
                k2o[r, c] = np.round(bulk_k2o, 8)

            h2o_released += h2o[r, c - 1] - h2o[r, c]

        incremental_mass[c] = liquid_mass
        incremental_b[c] = liquid_b
        incremental_d11b[c] = liquid_d11b
        incremental_h2o[c] = h2o_released / liquid_mass if liquid_mass > 0 else 0
        incremental_b_by_layer[:, c] = liquid_b_by_layer

    # Ce/B of the incremental liquids. H2O/Ce follows Cooper et al. (2012),
    # H2O/Ce = exp[16.81 - 0.0109 (T - 2.5 (D - 124))], with T the mean
    # temperature of the top 1 km of the slab and D the slab-top depth.
    slab_top_depth = -depth[top, :]
    slab_top_temperature = temperature[top, :]
    top_km_temperature = np.mean(temperature[top - 10 : top + 1, :], axis=0)
    hot = np.flatnonzero(slab_top_temperature > CE_B_TRANSITION_TEMPERATURE_C)
    transition_col = int(hot[0]) if len(hot) else n_cols - 1

    liquid_b_ppm = incremental_b.copy()
    liquid_b_ppm[liquid_b_ppm == 0] = np.nan   # no liquid released at this column
    with np.errstate(invalid="ignore", divide="ignore"):
        h2o_ce = np.exp(16.81 - 0.0109 * (top_km_temperature - 2.5 * (slab_top_depth - 124)))
        b_ce = h2o_ce * liquid_b_ppm / (liquid_h2o_wt(slab_top_temperature) * 10_000)
        incremental_ce_b = 1 / b_ce
        incremental_ce_b[: transition_col + 1] = FOREARC_FLUID_CE_PPM / liquid_b_ppm[: transition_col + 1]
    incremental_ce = incremental_ce_b * liquid_b_ppm

    # Cumulative liquids. The forearc liquid accumulates from the trench. The
    # wedge liquid is reset at slab-mantle coupling and includes only liquid
    # released farther inboard.
    def accumulate(start):
        cumulative_b = cumulative_liquid(incremental_b, incremental_mass, start)
        return {
            "b": cumulative_b,
            "ce": cumulative_liquid(incremental_ce, incremental_mass, start),
            "d11b": cumulative_liquid_d11b(incremental_d11b, incremental_b, incremental_mass, cumulative_b, start),
            "b_by_layer": cumulative_liquid(incremental_b_by_layer, incremental_mass, start),
        }

    forearc = accumulate(0)
    wedge = accumulate(coupling_col - 1)

    def forearc_then_wedge(key):
        return np.concatenate((forearc[key][..., : coupling_col + 1], wedge[key][..., coupling_col + 1 :]), axis=-1)

    cumulative_b = forearc_then_wedge("b")
    cumulative_ce = forearc_then_wedge("ce")
    cumulative_b_by_layer = forearc_then_wedge("b_by_layer")

    def ratio(numerator, denominator):
        return np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan, dtype=float),
            where=np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0),
        )

    liquids = pd.DataFrame(
        {
            "trench_distance_km": x_grid[0, :],
            "slab_top_depth_km": slab_top_depth,
            "slab_top_temperature_c": slab_top_temperature,
            "liquid_h2o_wt": liquid_h2o_wt(slab_top_temperature),
            "incremental_liquid_mass": incremental_mass,
            "incremental_liquid_h2o": incremental_h2o,
            "incremental_b_ppm": liquid_b_ppm,
            "incremental_d11b": incremental_d11b,
            "incremental_ce_b": incremental_ce_b,
            # Forearc liquid up to the coupling column, wedge liquid beyond it.
            "cumulative_b_ppm": cumulative_b,
            "cumulative_d11b": forearc_then_wedge("d11b"),
            "cumulative_ce_b": ratio(cumulative_ce, cumulative_b),
            # The two accumulations over their full length.
            "forearc_cumulative_d11b": forearc["d11b"],
            "wedge_cumulative_d11b": wedge["d11b"],
        }
    )

    return ModelResult(
        slab=slab,
        thermal_path=path,
        composition="original" if composition is None else "alternative",
        x_grid=x_grid,
        z_grid=z_grid,
        slab_top_row=top,
        coupling_col=coupling_col,
        residual_h2o=h2o,
        residual_b=b,
        residual_d11b=d11b,
        residual_b_by_layer=b_by_layer,
        initial_depth_km=initial_depth,
        initial_b=initial_b,
        initial_d11b=initial_d11b,
        liquids=liquids,
        cumulative_b_fraction_by_layer=ratio(cumulative_b_by_layer, cumulative_b[np.newaxis, :]),
    )


def run_manuscript_cases():
    """
    The four model runs used in the manuscript.

    marianas_original        Figs. 3, 4, 9a, S2a, S3a, S4
    chile_original           Figs. 9a, S2b, S3b
    marianas_alternative     Figs. 9c, S3c
    chile_path_alternative   Figs. 9c, S3d: same slab as marianas_alternative
                             on the SC Chile P-T path
    """
    alternative = AlternativeProfile()
    return {
        "marianas_original": run_model("S_Marianas"),
        "chile_original": run_model("SC_Chile"),
        "marianas_alternative": run_model("S_Marianas", composition=alternative),
        "chile_path_alternative": run_model("S_Marianas", thermal_path="SC_Chile", composition=alternative),
    }
