"""
Run the four model cases once and write every figure and table to outputs/.

    python run_all_figures.py
"""

import matplotlib

matplotlib.use("Agg")

import fig3_slab_liquids_vs_trench_distance as fig3
import fig4_ce_b_d11b_mixing as fig4
import fig9_marianas_chile_comparison as fig9
import figS2_S4_residual_slab_and_provenance as supplementary
from plotting import OUTPUT_DIR
from slab_model import LAYERS, run_manuscript_cases


def write_tables(cases):
    """One CSV of slab liquid compositions per model case, one row per 100 m along the slab."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, result in cases.items():
        table = result.liquids.copy()
        for layer, fraction in zip(LAYERS, result.cumulative_b_fraction_by_layer):
            table[f"cumulative_b_fraction_{layer}"] = fraction
        table.to_csv(OUTPUT_DIR / f"slab_liquids_{name}.csv", index=False, float_format="%.6g")
        print(f"Wrote outputs/slab_liquids_{name}.csv")


def main():
    cases = run_manuscript_cases()
    write_tables(cases)
    fig3.make_figure(cases["marianas_original"])
    fig4.make_figure(cases["marianas_original"])
    fig9.make_figure(cases)
    supplementary.make_figures(cases)


if __name__ == "__main__":
    main()
