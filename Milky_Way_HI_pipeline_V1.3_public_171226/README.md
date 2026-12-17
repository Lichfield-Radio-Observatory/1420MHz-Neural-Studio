# Milky Way structure from LRO-H1 (Ptarmigan Array) hydrogen-line drift scans

Milky Way HI pipeline V1.3_171226 (17 Dec 2026). New in V1.3: **stacked spectra** (`stacked_spectra.py`).

**Status: experimental machine-learning project, permanent BETA.** The networks learn from limited data (one
small telescope), and the Galaxy model, laws and maps are approximations that can be wrong: not an
authoritative account of the Milky Way, nor a new measurement of it. Amateur-produced, no guarantees, no
liability for any damage or loss, security not guaranteed, use at your own risk. See `DISCLAIMER.txt`.
Please report problems and ideas to contact@astronomy.me.uk.

A physics-informed neural network learns the Milky Way's rotation, mass distribution and HI disc
structure from ezCol drift scans, then symbolic regression turns what it learned into explicit laws.

## Run it

```powershell
python run_all.py                  # everything (reuses up-to-date cached steps)
python run_all.py --plots-only     # redo laws, validation, plot gallery, report only
python run_all.py --data "D:\path\to\ezCol\txt\files" --force   # a new dataset from scratch
python run_all.py --retrain --seeds 4 --steps 3000              # retrain the neural ensemble
python stacked_spectra.py          # only the stacked-spectra views, from the cached results
python stacked_spectra.py --stack-by b --x distance --tilt 0.3 --show-resid   # any other view (see --help)
```

Needs Python with numpy, scipy, astropy, matplotlib, torch (CPU is fine). Training the 4-member
ensemble takes about 40 minutes on a 4-core laptop; everything else a few minutes.

## Outputs

| Where | What |
|---|---|
| `figures/gallery/` | 34 numbered plots (+ `index.json` with titles and captions); 36 when a second map is compared |
| `figures/stacked/` | stacked spectra: PNG + SVG, CSV of every plotted stack, interactive 3D HTML (`stacked_*_3d.html`), animation GIF |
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
| `stacked_spectra.py` | stacked spectra (2D and 3D), used by step 9 and runnable on its own |
| `step8_report.py` | HTML report |
| `step10_docx.py` | Word version of the report |
| `step11_disc_diagram.py`, `step12_arms3d.py`, `step13_surface3d.py` | annotated disc map, 3D arm maps, 3D HI surface (interactive HTML) |

## Things to know

* HI velocities measure only Ω(R) − Ω0. The absolute rotation speed is set from the Sgr A* proper
  motion (V0 = 30.32 × R0 − 12.24 ≈ 236 km/s, R0 = 8.2 kpc); see `galaxy_model.gauge_fix`.
* The 10 Jan 2024 `_Array_` file is an exact duplicate and is skipped.
* The az-163 tracks actually point at az ≈ 173° (Sun transit + plane-crossing geometry agree);
  the az-17 tracks never cross the plane and are used as recorded.
* Brightness scale is tied to the standard local HI column (Dickey & Lockman 1990), not a load.

## Stacked spectra (V1.3)

Many HI spectra drawn one above another, NMR-waterfall style: each trace is offset upwards and hides the ones
behind it, so the spiral arms show as ridges running through the stack. Position in the Galaxy is the stacking
quantity, the brightness temperature the height.

* **Stack by** (`--stack-by`): Galactic longitude `l` (default) | latitude `b` | `drift` (declination track, then RA,
  the order the telescope saw them) | `Rt` (tangent-point radius R0 |sin l|; outer longitudes at the back).
* **x axis** (`--x`): LSR `velocity` (default) | `frequency` | kinematic `distance` (model rotation curve; near and
  far solutions both drawn unless `--near-only`) | Galactocentric radius `R`.
* Observed spectra solid, the neural model dashed, residuals optional (`--show-resid`); bin width, every N-th,
  smoothing, normalising, label spacing, trace spacing, vertical scale and a 2D tilt for the pseudo-3D look.
* Markers: v = 0, the terminal velocity (model curve), and where the arms cross each sight line, in the arm
  colours; peak ridge-lines joined from trace to trace and labelled with the arm; channels the RFI network
  flagged in more than 15% of a trace's spectra shaded light red.
* 3D: interactive HTML (lines, filled ribbons or a surface; colour by position or power; click a trace to open
  that spectrum), plus a still for the reports. Export: PNG, SVG, CSV and an animation GIF.
* `--compare FOLDER` (or env `STACK_COMPARE` for step 9) draws two data sets (e.g. map 1 and map 2) in the same
  bins, overlaid and side by side.

The arms marked are the ones the pipeline assigns (step 11's emission ridges in the l-v diagram, located with
the model); the neural model's own arm term is too smooth to give separate peaks along a sight line.
