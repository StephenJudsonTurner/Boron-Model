"""Small helpers shared by the figure scripts."""

from pathlib import Path

import matplotlib.pyplot as plt

try:
    from brokenaxes import brokenaxes
except ImportError as exc:
    raise SystemExit("The brokenaxes package is required: pip install brokenaxes") from exc


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
D11B_LABEL = "$\\delta^{11}$B (‰)"
DEPTH_COLORBAR_LABEL = "Incremental liquid depths (km)"

# Legend text used in Figs. 3 and 4.
FOREARC_PATH_LABEL = "Cumulative forearc liquid path"
WEDGE_PATH_LABEL = "Cumulative wedge liquid path"
FOREARC_FINAL_LABEL = "Final cumulative forearc liquid"
WEDGE_FINAL_LABEL = "Final cumulative wedge liquid"
INCREMENTAL_LABEL = "Incremental slab liquids"


def save_figure(fig, filename, show=False, **savefig_options):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / filename, **savefig_options)
    if show:
        plt.show()
    plt.close(fig)
    print(f"Wrote outputs/{filename}")


def first_artist(artists):
    """brokenaxes returns one artist per sub-axis; legends need just one."""
    if isinstance(artists, (list, tuple)):
        return first_artist(artists[0])
    return artists


def decimal_log_tick(value, position):
    """Log-axis tick labels as short decimals without the leading zero (.2, 2, 20)."""
    if value >= 1:
        return f"{value:g}"
    label = f"{value:.3g}"
    return label[1:] if label.startswith("0") else label
