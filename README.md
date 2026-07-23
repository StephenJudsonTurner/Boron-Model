# Final B model supplement package

This folder is self-contained. It recalculates the slab dehydration model from
the files in `input_data` and writes only the six final PNG figures to
`outputs`.

## Run

Activate a Python environment containing NumPy, pandas, SciPy, Matplotlib,
`xlrd`, `openpyxl`, and `brokenaxes`, then run:

```text
python run_all_figures.py
```

## Model terminology

- `OGslab`: initial slab compositions constrained by core samples.
- `ALTslab`: alternative depth-dependent initial B and d11B composition.

## Output figures

- `d11b_OGslab_ALTslab_comparison.png`
- `marianas_model1_ce_b_d11b_three_panel_mixing.png`
- `marianas_model1_d11b_ce_b_vs_trench_distance.png`
- `cumulative_b_provenance_four_panel.png`
- `b_provenance_tracers_residual_b_provenance_maps.png`
- `residual_h2o_marianas_chile.png`

## Code organization

- `OGslab_model.py` performs the Marianas OGslab dehydration, Ce/B, and B
  isotope calculation used by the two Ce/B figures.
- `make_d11b_OGslab_ALTslab_comparison.py` runs the Marianas and Chile OGslab
  and ALTslab cases and draws their cumulative d11B comparison.
- `make_marianas_model1_ce_b_mixing.py` draws the three-panel Ce/B-d11B and
  mantle-mixing figure.
- `make_marianas_model1_trench_distance.py` draws incremental and cumulative
  d11B and Ce/B against trench distance.
- `make_b_provenance_figures.py` carries the layer-provenance tracers through
  the dehydration calculation and draws the three provenance figures.
- `run_all_figures.py` is the single entry point.


