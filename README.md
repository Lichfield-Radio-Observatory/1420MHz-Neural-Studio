# 1420MHz Neural Studio

> [!IMPORTANT]
> **Please don't use the Galaxy values from versions up to V1.3.** They gave numbers for the thickness of the hydrogen layer, the outer rotation curve, Oort's constants, masses beyond the Sun's orbit, dark matter and the warp. All of these are withdrawn. The telescope's beam was followed too coarsely, and the fits were stopped too early. V1.4 mended both, and showed that these recordings [do not measure them](#what-is-not-measured).

> [!WARNING]
> **Experimental machine-learning project.** The neural networks here teach themselves from limited data: drift scans from one small telescope, covering part of the sky through a wide beam. Their results (interference flags, the Galaxy model and the 3D maps) are approximations that can be wrong. They are **not** an authoritative account of the structure of the Milky Way, and **not** new measurements of it. For that, see the established all-sky hydrogen surveys (such as HI4PI) and the peer-reviewed literature. Agreement with established results checks the method; disagreement most likely comes from the method or the data, not a discovery. Full wording: [DISCLAIMER.txt](DISCLAIMER.txt).

Neural networks and machine learning for hydrogen-line (21 cm) radio astronomy, built for the **Ptarmigan Array (LRO-H1)** drift scans at Lichfield Radio Observatory (UK) and the ezCol files of [Easy Radio Astronomy (ezRA)](https://github.com/tedcline/ezRA).

Andrew Thornett ([astronomy.me.uk](https://astronomy.me.uk)), with the assistance of Claude AI (Anthropic). Free software, GNU AGPL-3.0. **Permanent beta**: see [DISCLAIMER.txt](DISCLAIMER.txt).

## What it does

- Removes interference (RFI) from any hydrogen-line data (ezCol files, text / CSV tables, single-spectrum files, NumPy and FITS) with a neural network, protecting the hydrogen line itself. The band where Galactic hydrogen can be is worked out for every spectrum from the ezCol header.
- Estimates missing spectra in short gaps, listing every estimate.
- Lets you review what the network found, mark what it got wrong and train it further. Everything it learns is kept in one portable `.hirfi` model file.
- Runs the Milky Way analysis of LRO-H1 drift scans: calibration, maps of the spiral arms from the velocities, and a neural model of the Galaxy seen through the telescope's own beam, with plots and reports.
- Draws **stacked spectra**: hundreds of hydrogen spectra one above another, NMR-waterfall style, ordered by position in the Galaxy (Galactic longitude, latitude, scan order or tangent-point radius), in 2D or a rotatable 3D view, with the neural model's spectra overlaid and the spiral arms traced as ridges across the stack.
- Calibrates ezCol recordings in kelvin (Calibrate tab): with the LAB hydrogen survey, blurred to your telescope's beam, with hot and cold loads, and with a small neural network taught by LAB. It checks for overload, drift, the Sun and wrong pointing. Practice data from a simulated telescope are included.
- Draws **declination scans**: the hydrogen line along any circle of declination, as a drift scan sees it, on one plate with a sky chart, a contour map of right ascension against speed and a 3D surface. From the LAB survey through your beam (any declination), from your recordings, or from their neural model. The same along a circle of right ascension, a circle of elevation for your place and time, or any great circle. The title of a plate can give your observatory, its location, the dates, the author and the equipment.
- Makes 3D maps of the spiral arms, annotated with the Sun, the Galactic centre, the arms and their heights.
- Makes narrated films: a tour of the program, the results of your own recordings, or both, with two synthesised voices.

## What is not measured

A good match is not a measurement. The Galaxy model matches the spectra well, but very different Galaxies match them about equally well. So the program gives no values for these:

| Not measured | Why not |
|---|---|
| Thickness of the hydrogen layer, and whether it grows outwards | The beam is many times wider than the layer looks at most distances, so thin and thick layers give nearly the same spectra. |
| Rotation curve outside the Sun's orbit | Hydrogen gives a speed along the line of sight, not a distance. A rising curve with one layout of the gas gives nearly the same spectra as a falling curve with another. Independent distances are needed, for example from masers or stars. |
| Oort's constants A and B | They are the slope of the rotation curve at the Sun, where the unmeasured outer curve joins the inner one. |
| Mass beyond the Sun's orbit, and how much of it is dark | It follows from the outer rotation curve. |
| Warp of the disc, and the Sun's height above it | The shifts in latitude are small beside the beam, and other parts of the model can make up for them. |
| Density of matter in the mid-plane | It follows from the thickness of the layer. |
| How the gas thins outwards, and its total mass | Both need the distances that only the rotation curve gives. The amount of gas near the Sun is a published value that sets the brightness scale. |

What the recordings do show: hydrogen along the tracks, the Outer, Perseus and Local arms and possibly the Sagittarius arm, and the width of the telescope's beam. The speed of the Sun's orbit (236 ± 5 km/s) is adopted from the motion of Sgr A*, and the mass inside the Sun's orbit follows from it. The program can also hold the thickness or the outer curve at set values, so that you can see for yourself what your data can tell.

## Stacked spectra

Each trace is one hydrogen spectrum; nearer traces hide the ones behind. The x axis can be velocity, frequency, distance along the line of sight or Galactocentric radius. Markers show zero velocity, the terminal velocity and where the spiral arms cross each line of sight, and each arm's peaks are joined into a labelled ridge-line. There are also an animation, a click-to-open single spectrum, a side-by-side comparison of two data sets, shading of the channels the interference network flagged, and export to PNG, SVG, CSV and interactive 3D HTML.

![Stacked HI spectra in 2D, LRO-H1 map 1](docs/stacked_spectra_2D.png)

![Stacked HI spectra in 3D](docs/stacked_spectra_3D.png)

In the data behind these pictures, a weak false signal of the receiver was removed before the spectra were stacked. The pictures were made with V1.4, so their speeds are 1.0 to 1.6 km/s too low.

## Declination scan

A telescope that does not move sees one circle of declination in one turn of the Earth. The Declination scan tab draws the hydrogen line along such a circle for any declination from -90° to +90°. The chart shows the sky round the celestial pole with the circle in red; the pale band is the width of the beam, and the grey clouds are the hydrogen of the whole sky. Below it are right ascension against speed as contours, and the same as a surface.

![Hydrogen line drift scan at declination +41.3 degrees, from recordings of LRO-H1](docs/recordings_Dec41_3.png)

This plate is a measurement: recordings of LRO-H1 at declination +41.3°, made from 26 to 29 June 2024. The circle crosses the Milky Way twice, near 5 h in Auriga and Perseus and near 20.5 h in Cygnus. Its kelvin scale is that of the analysis, set from the hydrogen near the Sun, and is rough. Recordings and their neural model can be drawn for the declinations that you recorded; the LAB survey (Kalberla et al. 2005, in steps of 10 km/s), blurred to your beam, can be drawn for any declination. Stars and constellations are there to find your way.

**Other circles (V2.1).** With *Scan along* the same hydrogen can be cut another way: along one right ascension from pole to pole, once round the sky at one elevation for your latitude, longitude and a time in UTC, or along any great circle at an angle to the celestial equator that you choose. For these the chart is a map of the whole sky. From the LAB survey they work anywhere. Your recordings have only the places within 2° of a drift scan, and nothing is filled in between.

![Hydrogen along the great circle at 62.9 degrees to the equator from right ascension 18 h 52 m, the plane of the Milky Way, from recordings of LRO-H1](docs/recordings_great_circle_Milky_Way.png)

This plate follows the plane of the Milky Way: a great circle at 62.9° to the equator that crosses it at 18.86 h. It is made from recordings of LRO-H1 of 5 June to 4 November 2024. Of the 180 places along the circle, 38 lie within 2° of a drift scan and show it; the others are empty: no drift scan was made there, or that part of the plane never rises for the telescope.

**The curve (V2.3).** A wide plate has a fourth picture between the contour map and the surface: the brightest hydrogen of every place along the circle. From your recordings and their neural model its left axis is in decibels above the noise of your receiver, 10 log10(1 + T/Tsys). The analysis keeps every spectrum as a ratio to that noise, so the decibels need no calibration. The right axis gives the same curve in kelvin on the rough scale of the analysis. Along a circle of right ascension the curve runs against declination. From the LAB survey the curve is in kelvin only. These are the decibels of the brightest speed of each place, not the rise of the total power of the whole band.

![Hydrogen line drift scan at declination +19.8 degrees from recordings of LRO-H1, with the curve of the brightest hydrogen in decibels and kelvin](docs/recordings_Dec19_8_with_curve.png)

This plate is a measurement: recordings of LRO-H1 of 29 September 2024 along declination +19.8°, after the Milky Way analysis. Its kelvin scale is rough.

**Limitations report (V2.2).** The button *Limitations report...* on the Milky Way tab writes down, as a Word document or a web page, what the neural Galaxy model of your project can and cannot tell: the recordings behind it and their gaps, the beam, the interference, the two brightness scales, every fit, how well the model matches, what is not measured, what was adopted and assumed. Every number in it is read from your project folder.

**On the title (V2.0).** Five fields put your observatory, its location, the dates, the author or scientist and the equipment under the title of a plate. They are empty at first, and the program keeps what you type on your computer only.

## Three versions (the same program)

| Folder | How to run |
|---|---|
| `1420MHz_Neural_Studio_V2.3_GRC/` | Open the `.grc` in GNU Radio Companion 3.10+ |
| `1420MHz_Neural_Studio_V2.3_small_blocks_GRC/` | The same, its code split into small blocks (see the Block Guide) |
| `1420MHz_Neural_Studio_Standalone_V2.3/` | No GNU Radio: run `_1_INSTALL_...` once, then `_2_RUN_...` |

All three are in [`1420MHz_Neural_Studio_V2.3_LRO-H1_Complete_311226/`](1420MHz_Neural_Studio_V2.3_LRO-H1_Complete_311226), with the manuals in its `Manuals/` folder (they also open inside the program with F1). `Check_1420MHz_Neural_Studio.bat` in the Standalone folder runs the self-test.

## Milky Way analysis pipeline (command line)

[`Milky_Way_HI_pipeline_V1.6_public_301226/`](Milky_Way_HI_pipeline_V1.6_public_301226) is the Python pipeline behind the Milky Way analysis: it calibrates ezCol drift scans, maps the spiral arms, and matches the spectra with a neural model of the Galaxy seen through the telescope's own beam. Start with its [README](Milky_Way_HI_pipeline_V1.6_public_301226/README.md): `python run_all.py --data "<folder of ezCol files>"`. `stacked_spectra.py` makes the stacked-spectra figures on its own as well.

## Downloads

The [latest release](../../releases/latest) has:

- `1420MHz_Neural_Studio_V2.3_LRO-H1_Complete_311226.zip`: the whole program, all three versions, with the manuals.
- `Milky_Way_HI_pipeline_V1.6_public_301226.zip`: the command-line pipeline.

## The RFI tools on their own

The same neural-network interference cleaning is available on its own (a desktop program, a one-file command-line tool, GNU Radio blocks and a C++ library) in [HI-RFI-Cleaner](https://github.com/Lichfield-Radio-Observatory/HI-RFI-Cleaner).

## Version note

**V2.3 (31 Dec 2026)** adds the curve of the brightest hydrogen, in decibels and kelvin, to wide plates of the Declination scan tab.

**V2.2 (31 Dec 2026, not released here)** added the limitations report of the neural Galaxy model on the Milky Way tab.

**V2.1 (31 Dec 2026)** let the Declination scan tab also scan along a circle of right ascension, a circle of elevation, or any great circle. Scans along a circle of declination are unchanged.

**V2.0 (31 Dec 2026, not released here)** put the observatory, its location, the dates, the author and the equipment on the title of a plate.

**V1.9 (31 Dec 2026)** added the Declination scan tab. The cleaning, the networks, the Milky Way analysis (pipeline V1.6) and the Calibrate tab are unchanged.

**V1.8 (30 Dec 2026)** took the fixed observing site out of the Milky Way analysis (pipeline V1.6). The scripts that use the Sun now take it as seen from the centre of the Earth, at most 0.0025 degree from where any telescope sees it. The width of the beam and the pointing stay the same, and results made by V1.6 and V1.7 stay valid.

**V1.7 (30 Dec 2026)** corrected texts only: what ezCon and ezGal show with the files that this program saves, and the credit for ezRA.

**V1.6 (29 Dec 2026, not released here)** corrects the speeds. Earlier versions placed every channel of an ezCol file up to one channel too high in frequency, half a channel in the middle of the band. The speeds in the Milky Way analysis, its maps and tables were therefore too low, for LRO-H1 by 1.0 km/s near zero and 1.6 km/s at -70 km/s. Results made by earlier versions stay as they are; when you run the analysis again in an old project folder, everything is worked out again from the raw files. The speeds in ezCon and ezGal themselves stay about 1.15 km/s too low for recordings of 2.4 MHz in 256 channels, because these programs take the middle between freqMin and freqMax as the hydrogen line at rest.

**V1.5 (29 Dec 2026, not released here)** added the Calibrate tab. The Milky Way analysis still sets its kelvin scale from the hydrogen near the Sun. Compared with the LAB survey, that scale is about 20% too low for the LRO-H1 recordings of 2024.

**V1.4 (28 Dec 2026)** corrected the Galaxy model. The beam is followed with a fine grid of directions instead of 13, each fit goes on until it settles, and each finished fit is tested on a finer grid. Values that the recordings do not measure were withdrawn, with the 3D surface map and the fly-through film that came from them.

The interference network is unchanged (trained on LRO-H1 data only, flag threshold 0.796). `RELEASE_MANIFEST_SHA256.json` has the checksums of every file.

Feedback: Feedback... in the program, or contact@astronomy.me.uk.
