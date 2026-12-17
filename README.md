# 1420MHz Neural Studio

> [!WARNING]
> **Experimental machine-learning project.** The neural networks here teach themselves from limited data: drift scans from one small telescope, covering part of the sky through a wide beam. Their results (interference flags, the Galaxy model, its laws of rotation, mass and structure, and the 3D maps) are approximations that can be wrong. They are **not** an authoritative account of the structure of the Milky Way, and **not** new measurements of it. For that, see the established all-sky hydrogen surveys (such as HI4PI) and the peer-reviewed literature. Agreement with established results checks the method; disagreement most likely comes from the method or the data, not a discovery. Full wording: [DISCLAIMER.txt](DISCLAIMER.txt).

Neural networks and machine learning for hydrogen-line (21 cm) radio astronomy, built for the **Ptarmigan Array (LRO-H1)** drift scans at Lichfield Radio Observatory (UK) and the ezCol files of Ted Cline's Easy Radio Astronomy (ezRA) suite.

Andrew Thornett ([astronomy.me.uk](https://astronomy.me.uk)), with the assistance of Claude AI (Anthropic). Free software, GNU AGPL-3.0. **Permanent beta**: see [DISCLAIMER.txt](DISCLAIMER.txt).

## What it does

- Removes interference (RFI) from any hydrogen-line data (ezCol files, text / CSV tables, single-spectrum files, NumPy and FITS) with a neural network, protecting the hydrogen line itself. The band where Galactic hydrogen can be is worked out for every spectrum from the ezCol header.
- Estimates missing spectra in short gaps, listing every estimate.
- Lets you review what the network found, mark what it got wrong and train it further. Everything it learns is kept in one portable `.hirfi` model file.
- Runs the Milky Way analysis of LRO-H1 drift scans: calibration, a neural model of the Galaxy's hydrogen disc, and the laws of its rotation, mass and structure, with plots and reports.
- Draws **stacked spectra**: hundreds of hydrogen spectra one above another, NMR-waterfall style, ordered by position in the Galaxy (Galactic longitude, latitude, scan order or tangent-point radius), in 2D or a rotatable 3D view, with the neural model's spectra overlaid and the spiral arms traced as ridges across the stack.
- Makes 3D maps of the spiral arms and of the surface of the Galaxy (warped mid-plane and the edges of the gas layer), with and without extrapolation, annotated with rotation speed and mass, the Sun, the Galactic centre, the arms, the warp and the flaring.

## Stacked spectra (new in V1.2)

Each trace is one hydrogen spectrum; nearer traces hide the ones behind. The x axis can be velocity, frequency, distance along the line of sight or Galactocentric radius. Markers show zero velocity, the terminal velocity and where the model's spiral arms cross each line of sight, and each arm's peaks are joined into a labelled ridge-line. There are also an animation, a click-to-open single spectrum, a side-by-side comparison of two data sets, shading of the channels the interference network flagged, and export to PNG, SVG, CSV and interactive 3D HTML.

![Stacked HI spectra in 2D, LRO-H1 map 1](docs/stacked_spectra_2D.png)

![Stacked HI spectra in 3D](docs/stacked_spectra_3D.png)

## Three versions (the same program)

| Folder | How to run |
|---|---|
| `1420MHz_Neural_Studio_V1.2_GRC/` | Open the `.grc` in GNU Radio Companion 3.10+ |
| `1420MHz_Neural_Studio_V1.2_small_blocks_GRC/` | The same, its code split into small blocks (see the Block Guide) |
| `1420MHz_Neural_Studio_Standalone_V1.2/` | No GNU Radio: run `_1_INSTALL_...` once, then `_2_RUN_...` |

All three are in [`1420MHz_Neural_Studio_V1.2_LRO-H1_Complete_171226/`](1420MHz_Neural_Studio_V1.2_LRO-H1_Complete_171226), with the manuals in its `Manuals/` folder (they also open inside the program with F1). `Check_1420MHz_Neural_Studio.bat` in the Standalone folder runs the self-test.

## Milky Way analysis pipeline (command line)

[`Milky_Way_HI_pipeline_V1.3_public_171226/`](Milky_Way_HI_pipeline_V1.3_public_171226) is the Python pipeline behind the Milky Way analysis: a physics-informed neural network learns the Galaxy's rotation, mass distribution and HI disc structure from ezCol drift scans, and symbolic regression turns what it learned into explicit laws. Start with its [README](Milky_Way_HI_pipeline_V1.3_public_171226/README.md): `python run_all.py --data "<folder of ezCol files>"`. `stacked_spectra.py` makes the stacked-spectra figures on its own as well.

## Downloads

The [latest release](../../releases/latest) has:

- `1420MHz_Neural_Studio_V1.2_LRO-H1_Complete_171226.zip`: the whole program, all three versions, with the manuals.
- `Milky_Way_HI_pipeline_V1.3_public_171226.zip`: the command-line pipeline.
- `Milky_Way_HI_flythrough_V1.3_131226.mp4`: a fly-through of the 3D hydrogen map of the Milky Way made from LRO-H1 data.

## The RFI tools on their own

The same neural-network interference cleaning is available on its own (a desktop program, a one-file command-line tool, GNU Radio blocks and a C++ library) in [HI-RFI-Cleaner](https://github.com/athornett/HI-RFI-Cleaner).

## Version note

V1.2 (17 Dec 2026) adds the stacked-spectra view. Its built-in interference network is the one trained on LRO-H1 data only (flag threshold 0.796). `RELEASE_MANIFEST_SHA256.json` has the checksums of every file.

Feedback: Feedback... in the program, or contact@astronomy.me.uk.
