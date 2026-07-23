"""Run the final supplement calculations and write the six requested PNGs."""

from OGslab_model import run_model
from make_b_provenance_figures import generate_figures as generate_provenance_figures
from make_d11b_OGslab_ALTslab_comparison import generate_figure as generate_comparison_figure
from make_marianas_model1_ce_b_mixing import generate_figure as generate_mixing_figure
from make_marianas_model1_trench_distance import generate_figure as generate_trench_figure


def main() -> None:
    """Calculate the Marianas OGslab result once for the two Ce/B figures."""
    marianas_OGslab = run_model("40_S_Marianas")
    generate_comparison_figure()
    generate_mixing_figure(marianas_OGslab)
    generate_trench_figure(marianas_OGslab)
    generate_provenance_figures()


if __name__ == "__main__":
    main()
