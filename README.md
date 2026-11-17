# Slab dehydration and boron isotope model

DOI: [10.5281/zenodo.24323624](https://doi.org/10.5281/zenodo.24323624)

Code and input data for the slab model in

> S. J. Turner, I. P. Savov, T. A. Mather, R. F. Katz, D. W. Rees Jones,
> D. M. Pyle, C.-J. De Hoog, S. F. L. Watt, *Deep focusing of slab liquids
> controls volcanic arc structure.*

The model is described in the Supplementary Text of the paper ("Additional
details of the slab dehydration and boron isotope model"). It follows B and
δ¹¹B through a dehydrating slab, with liquids re-equilibrating with each
layer they pass on the way to the slab surface, and calculates the Ce/B of the
liquids that leave it.

## Running it

Python 3 with the packages in `requirements.txt`:

```
pip install -r requirements.txt
python run_all_figures.py
```

This runs the four model cases once (about half a minute) and writes the
figures and tables to `outputs/`. Each figure script can also be run on its
own, for example `python fig9_marianas_chile_comparison.py`.

Tested with Python 3.13, NumPy 2.4, pandas 3.0, SciPy 1.18, Matplotlib 3.11
and brokenaxes 0.6.2.

## What produces what

| Figure in the paper | Script | Output |
| --- | --- | --- |
| Fig. 3c–d | `fig3_slab_liquids_vs_trench_distance.py` | `Fig3cd_slab_liquids_vs_trench_distance.png` |
| Fig. 4 | `fig4_ce_b_d11b_mixing.py` | `Fig4_ce_b_d11b_mixing.png` |
| Fig. 9 | `fig9_marianas_chile_comparison.py` | `Fig9_marianas_chile_comparison.png` |
| Figs. S2, S3, S4 | `figS2_S4_residual_slab_and_provenance.py` | `FigS2_residual_h2o.png`, `FigS3_cumulative_b_provenance.png`, `FigS4_residual_b_provenance.png` |

The published Figs. 3, 4 and 9 were
annotated and assembled by hand from these outputs, so labels and layout
differ slightly; the plotted data are the same.

`slab_model.py` is the model. `run_model()` returns the residual slab
composition, the incremental and cumulative slab liquids, and the layer
provenance of their B. `plotting.py` holds a few helpers shared by the figure
scripts.

`run_all_figures.py` also writes `outputs/slab_liquids_<case>.csv`, one row
per 100 m along the slab, for each case.

## Model cases

| Case | Incoming plate | Thermal path | Initial B and δ¹¹B | Used in |
| --- | --- | --- | --- | --- |
| `marianas_original` | S Marianas | S Marianas | table S1 | Figs. 3, 4, 9a, S2, S3, S4 |
| `chile_original` | SC Chile | SC Chile | table S1 | Figs. 9a, S2, S3 |
| `marianas_alternative` | S Marianas | S Marianas | alternative profile (Fig. 9b) | Figs. 9c, S3 |
| `chile_path_alternative` | S Marianas | SC Chile | alternative profile (Fig. 9b) | Figs. 9c, S3 |

Terms follow the paper: *incremental slab liquid* is the liquid leaving the
slab surface at one position; the *forearc liquid* accumulates from the trench
to slab–mantle coupling (80 km); the *wedge liquid* accumulates from coupling
onward.

## Input data

| File | Contents | Source |
| --- | --- | --- |
| `40_S_Marianas_slabpaths.003`, `17_SC_Chile_slabpaths.003` | farbi_2 slab P–T paths | van Keken et al. (2018), *Geochem. Geophys. Geosyst.* 19, 2934–2961 |
| `SchmidtMORBMod.xls` | H₂O capacity of MORB | after Schmidt and Poli (1998), modified after Forneris and Holloway (2003) |
| `HackerPelite2.xls`, `HackerDMM2.xls` | H₂O capacity of pelite and depleted mantle | Perple_X calculations |
| `MarschallMORBData_forFig.xlsx` | MORB Ce/B and δ¹¹B | Marschall et al. (2017) |
| `Marianas_ForFig.xlsx` | Marianas lavas | Ishikawa and Tera (1999) |
| `Kamchatka_ForFig.xlsx` | Northern Kamchatka | Iveson et al. |
| `Japan_Boron.xls` | Central Honshu | Moriguti et al. (2004) |
| `ElSalvador_ForFig.xlsx` | El Salvador | Tonarini et al. (2007) |

Full references are in the paper.

## License

Creative Commons Attribution 4.0 International (CC BY 4.0); see `LICENSE`.

## Use of AI

The model was originally written in MATLAB by the authors without AI
assistance. An AI coding assistant (Anthropic's Claude) was used to translate
that code to Python and to reorganize and optimize it for release. The Python
code produces the same results as the original MATLAB code. The scientific
content of the model, its parameter choices and the interpretation of its
results are the authors' own.
