# Milky Way structure from LRO-H1 (Ptarmigan Array) hydrogen-line drift scans

Milky Way HI pipeline V1.6_301226 (30 Dec 2026). New in V1.6: no fixed observing site. New in V1.5: the right speeds. Every channel lies at the frequency at which ezCol tuned it. Up to V1.4 the speeds were too low, for LRO-H1 by 1.0 km/s near zero and 1.6 km/s at -70 km/s.

**Status: experimental machine-learning project, permanent BETA.** The networks learn from limited data (one
small telescope), and the Galaxy model and maps are approximations that can be wrong: not an
authoritative account of the Milky Way, nor a new measurement of it. Amateur-produced, no guarantees, no
liability for any damage or loss, security not guaranteed, use at your own risk. See `DISCLAIMER.txt`.
Please report problems and ideas to contact@astronomy.me.uk.

## Read this first: what is not measured

**A good match is not a measurement.** The Galaxy model matches the spectra well, but very different Galaxies match them
about equally well. So the program gives no values for these:

| Not measured | Why not |
|---|---|
| Thickness of the hydrogen layer, and whether it grows outwards | The beam is many times wider than the layer looks at most distances, so thin and thick layers give nearly the same spectra. |
| Rotation curve outside the Sun's orbit | Hydrogen gives a speed along the line of sight, not a distance. A rising curve with one layout of the gas gives nearly the same spectra as a falling curve with another. Independent distances are needed, for example from masers or stars. |
| Oort's constants A and B | They are the slope of the rotation curve at the Sun, where the unmeasured outer curve joins the inner one. |
| Mass beyond the Sun's orbit, and how much of it is dark | It follows from the outer rotation curve. |
| Warp of the disc, and the Sun's height above it | The shifts in latitude are small beside the beam, and other parts of the model can make up for them. |
| Density of matter in the mid-plane | It follows from the thickness of the layer. |
| How the gas thins outwards, and its total mass | Both need the distances that only the rotation curve gives. The amount of gas near the Sun is a published value that sets the brightness scale. |

**Versions up to V1.3 did give values for them. Please don't use or quote those.** The telescope's beam was followed with
only 13 directions, about 8° apart, wider than the distant gas layer looks from here, and each fit was stopped after a set
number of steps, before it had settled. `run_all.py` puts results of those versions aside in `old_results_V1.3` and does
not use them.

What the recordings do show: hydrogen along the tracks, the Outer, Perseus and Local arms and possibly the Sagittarius
arm, the width of the beam, and an error in the recorded azimuth. The speed of the Sun's orbit (236 ± 5 km/s) is adopted
from the motion of Sgr A*. The mass inside the Sun's orbit (1.07 ± 0.05 × 10¹¹ solar masses) follows from it.

## What it does

It turns ezCol drift scans of the 21 cm hydrogen line into calibrated spectra, maps the spiral arms from the velocities,
and matches the spectra with a physics-informed neural model of the Galaxy, seen through the telescope's own beam.

## Run it

```powershell
python run_all.py                  # everything (reuses up-to-date cached steps)
python run_all.py --plots-only     # redo results, validation, plot gallery, report only
python run_all.py --data "D:\path\to\ezCol\txt\files" --force   # a new dataset from scratch
python run_all.py --retrain --seeds 4   # fit the neural Galaxy model again, from four starting points
python held_values.py              # hold the thickness and the outer curve at set values: what can your data tell?
python stacked_spectra.py          # only the stacked-spectra views, from the cached results
python stacked_spectra.py --stack-by b --x distance --tilt 0.3 --show-resid   # any other view (see --help)
```

Needs Python with numpy, scipy, astropy, matplotlib, plotly, pillow, python-docx and torch (CPU is fine). The first run takes
some hours: on a laptop with four cores, busy with other work as well, four free fits took about three hours, and the fits with
held values about two hours more. Everything else takes a few minutes. Progress is in `logs`.

## Outputs

| Where | What |
|---|---|
| `figures/gallery/` | 21 numbered plots (+ `index.json` with titles and captions); two more when a second map is compared |
| `figures/stacked/` | stacked spectra: PNG + SVG, CSV of every plotted stack, interactive 3D HTML (`stacked_*_3d.html`), animation GIF |
| `figures/` | Sun/beam, RFI, l–v diagram, classic analyses, disc map, 3D arms, all fits compared, model against data |
| `cache/results.json` | adopted values, what is not measured and why, and how well each fit matched |
| `report/index.html` | full illustrated report (open in a browser) |

## Pipeline

| Script | Step |
|---|---|
| `channels.py` | the frequency of each channel, from the header of an ezCol file (new in V1.5) |
| `step1_parse.py` | read ezCol files (rows ending `R` = reference, values are RMS volts → power = value²), pointing (az 163° → 173°), l/b, V_LSR |
| `step0_beam.py`, `fig_sun.py` | beam FWHM (14.7°) and pointing from the solar transit; combined Sun figure |
| `rfi_analysis.py` | RFI characterisation and time–frequency flag mask |
| `step2_calibrate.py` | bandpass template + per-spectrum baseline → T/Tsys on a 2 km/s LSR grid |
| `step3_grid.py` | stack repeated days per declination track in 1° RA bins |
| `step4_classic.py`, `step4b_hvc.py` | cosecant law, intensity calibration, raw terminal velocities, l–v diagram, HVC search |
| `galaxy_model.py`, `sky.py` | the neural Galaxy, and the sky as seen through the beam (`python sky.py` tests the beam) |
| `step5_galaxy_nn.py` | one fit, until it settles (`python step5_galaxy_nn.py SEED`) |
| `held_values.py` | fits with one quantity held at a set value |
| `not_measured.py`, `step6_results.py` | what is not measured and why; the results file and the picture of all fits |
| `placement.py` | positions of the gas from its velocity, with a flat rotation curve |
| `step7_validate.py` | model vs data statistics and figure |
| `step9_plots.py` | the plot gallery |
| `stacked_spectra.py` | stacked spectra (2D and 3D), used by step 9 and runnable on its own |
| `step8_report.py` | HTML report |
| `step10_docx.py` | Word version of the report |
| `save_release.py` | copies the report, the maps and these scripts to `Documents\Milky Way HI Neural Network` (run at the end of `run_all.py`; `python save_release.py FOLDER` for another place) |
| `step11_disc_diagram.py`, `step12_arms3d.py` | annotated disc map, 3D arm maps (interactive HTML) |

## How the Galaxy model is fitted (new in V1.4)

1. **The beam.** The sky of the model Galaxy is worked out on a grid of directions: 2° apart in longitude, and 0.25° to 0.5° apart in
   latitude close to the Galactic plane. Each pointing takes its beam's average of that grid. `python sky.py` tests this.
2. **The first fit.** 2400 steps with the Adam method, over all pixels at once.
3. **The exact search.** The L-BFGS method goes on until the misfit falls by less than 0.0001 in 1000 steps. The fit has then settled.
4. **The check.** The finished fit is looked at through a finer, shifted grid, on which it was not fitted. If the misfit differs by
   0.001 or more, the fit has used gaps between the directions. It is marked not sound, and it is left out of the pictures.
5. **More than one fit.** Fits from different starting points show how much the model can vary while the match stays about the same.
   `held_values.py` holds the thickness or the outer curve at a set value and lets everything else change.

Step 4 matters. A trial version with directions 5.9° apart in longitude hid dense gas in the gaps between them. It seemed to match the
spectra better than any other fit, but on a finer grid the match was gone. If you change the grid or the arms, run the check again.

## Things to know

* HI velocities measure only Ω(R) − Ω0. The absolute rotation speed is set from the Sgr A* proper
  motion (V0 = 30.32 × R0 − 12.24 ≈ 236 km/s, R0 = 8.2 kpc); see `galaxy_model.gauge_fix`.
* The 10 Jan 2024 `_Array_` file is an exact duplicate and is skipped.
* The az-163 tracks actually point at az ≈ 173° (Sun transit + plane-crossing geometry agree);
  the az-17 tracks never cross the plane and are used as recorded.
* Brightness scale is tied to the standard local HI column (Dickey & Lockman 1990), not a load.

## Stacked spectra

Many HI spectra drawn one above another, NMR-waterfall style: each trace is offset upwards and hides the ones
behind it, so the spiral arms show as ridges running through the stack. Position in the Galaxy is the stacking
quantity, the brightness temperature the height.

* **Stack by** (`--stack-by`): Galactic longitude `l` (default) | latitude `b` | `drift` (declination track, then RA,
  the order the telescope saw them) | `Rt` (tangent-point radius R0 |sin l|; outer longitudes at the back).
* **x axis** (`--x`): LSR `velocity` (default) | `frequency` | kinematic `distance` (flat rotation curve; near and
  far solutions both drawn unless `--near-only`) | Galactocentric radius `R`.
* Observed spectra solid, the neural model dashed, residuals optional (`--show-resid`); bin width, every N-th,
  smoothing, normalising, label spacing, trace spacing, vertical scale and a 2D tilt for the pseudo-3D look.
* Markers: v = 0, the terminal velocity (flat curve), and where the arms cross each sight line, in the arm
  colours; peak ridge-lines joined from trace to trace and labelled with the arm; channels the RFI network
  flagged in more than 15% of a trace's spectra shaded light red.
* 3D: interactive HTML (lines, filled ribbons or a surface; colour by position or power; click a trace to open
  that spectrum), plus a still for the reports. Export: PNG, SVG, CSV and an animation GIF.
* `--compare FOLDER` (or env `STACK_COMPARE` for step 9) draws two data sets (e.g. map 1 and map 2) in the same
  bins, overlaid and side by side.

The arms marked are the ones the pipeline assigns (step 11's emission ridges in the l-v diagram, placed with
a flat rotation curve); the neural model's own arm term is too smooth to give separate peaks along a sight line.

## Changes

* **V1.6 (30 Dec 2026)** No script has a fixed observing site any more. The scripts that use the Sun take it as seen from the centre of the
  Earth, at most 0.0025 degree from where any telescope sees it. `diag_pointing.py` takes the latitude from the
  header of the recordings. Results made by V1.5 stay valid.
* **V1.5 (29 Dec 2026)** The right speeds. ezCol writes the two edges of its band into its files, shortened to six figures. Earlier versions
  took them for the first and the last channel. Up to V1.4 the speeds were too low, for LRO-H1 by 1.0 km/s near zero and 1.6 km/s at -70 km/s. A project folder made
  by an older version is worked out again from the raw files, with new fits. Cleaned files give the first and the last channel in their
  header, with a comment line that says so: ezCon then shows the right frequencies. The speeds in ezCon and ezGal stay about 1.15 km/s too
  low for recordings of 2.4 MHz in 256 channels, because these programs take the middle between the two as the hydrogen line at rest.
* **V1.4 (28 Dec 2026)** The beam is followed with a fine grid of directions instead of 13, each fit goes on until it settles, and each
  finished fit is tested on a finer grid. Values for the thickness of the layer, the outer rotation curve, Oort's
  constants, masses beyond the Sun's orbit, dark matter, the warp, the mid-plane density and the gas mass are withdrawn, with
  the figures and formulas that came from them and the 3D map of the model's surface. New: `held_values.py`. Distances on all
  maps come from a flat rotation curve.
* **V1.3 (17 Dec 2026)** Stacked spectra.
