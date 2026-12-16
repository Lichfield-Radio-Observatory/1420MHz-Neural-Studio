# Milky Way structure from LRO-H1 (Ptarmigan Array) hydrogen-line drift scans

A physics-informed neural network learns the Milky Way's rotation, mass distribution and HI disc
structure from ezCol drift scans, then symbolic regression turns what it learned into explicit laws.

## Run it

```powershell
python run_all.py                  # everything (reuses up-to-date cached steps)
python run_all.py --plots-only     # redo laws, validation, plot gallery, report only
python run_all.py --data "D:\path\to\ezCol\txt\files" --force   # a new dataset from scratch
python run_all.py --retrain --seeds 4 --steps 3000              # retrain the neural ensemble
```

Needs Python with numpy, scipy, astropy, matplotlib, torch (CPU is fine). Training the 4-member
ensemble takes about 40 minutes on a 4-core laptop; everything else a few minutes.

## Outputs

| Where | What |
|---|---|
| `figures/gallery/` | 26 numbered plots (+ `index.json` with titles and captions) |
| `figures/` | Sun/beam, RFI, l–v diagram, classic analyses, law summary, model-vs-data |
| `cache/laws.json` | every law found, with fitted constants, errors and BIC rankings |
| `cache/relationship_slopes.json` | power-law slopes/correlations between discovered quantities |
| `report/index.html` | full illustrated report (open in a browser) |

## Pipeline

| Script | Step |
|---|---|
| `step1_parse.py` | read ezCol files (rows ending `R` = reference, values are RMS volts → power = value²), pointing (az 163° → 173°), l/b, V_LSR |
| `step0_beam.py`, `fig_sun.py` | beam FWHM (14.7°) and pointing from the solar transit; combined Sun figure |
| `rfi_analysis.py` | RFI characterisation and time–frequency flag mask |
| `step2_calibrate.py` | bandpass template + per-spectrum baseline → T/Tsys on a 2 km/s LSR grid |
| `step3_grid.py` | stack repeated days per declination track in 1° RA bins |
| `step4_classic.py`, `step4b_hvc.py` | cosecant law, intensity calibration, raw terminal velocities, l–v diagram, HVC search |
| `galaxy_model.py` | the neural Galaxy (shared by training and plotting) |
| `step5_galaxy_nn.py` | train one ensemble member (`python step5_galaxy_nn.py SEED STEPS`) |
| `laws_lib.py`, `step6_laws.py` | candidate laws, mass models; symbolic regression and derived physics |
| `step7_validate.py` | model vs data statistics and figure |
| `step9_plots.py` | the plot gallery |
| `step8_report.py` | HTML report |

## Things to know

* HI velocities measure only Ω(R) − Ω0. The absolute rotation speed is set from the Sgr A* proper
  motion (V0 = 30.32 × R0 − 12.24 ≈ 236 km/s, R0 = 8.2 kpc); see `galaxy_model.gauge_fix`.
* The 10 Jan 2024 `_Array_` file is an exact duplicate and is skipped.
* The az-163 tracks actually point at az ≈ 173° (Sun transit + plane-crossing geometry agree);
  the az-17 tracks never cross the plane and are used as recorded.
* Brightness scale is tied to the standard local HI column (Dickey & Lockman 1990), not a load.
