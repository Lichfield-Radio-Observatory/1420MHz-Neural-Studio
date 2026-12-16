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
- Makes 3D maps of the spiral arms and of the surface of the Galaxy (warped mid-plane and the edges of the gas layer), with and without extrapolation, annotated with rotation speed and mass, the Sun, the Galactic centre, the arms, the warp and the flaring.

## Three versions (the same program)

| Folder | How to run |
|---|---|
| `1420MHz_Neural_Studio_V1.0_GRC/` | Open the `.grc` in GNU Radio Companion 3.10+ |
| `1420MHz_Neural_Studio_V1.0_small_blocks_GRC/` | The same, its code split into small blocks (see the Block Guide) |
| `1420MHz_Neural_Studio_Standalone_V1.0/` | No GNU Radio: run `_1_INSTALL_...` once, then `_2_RUN_...` |

All three are in [`1420MHz_Neural_Studio_V1.0_Complete_161226a/`](1420MHz_Neural_Studio_V1.0_Complete_161226a), with the manuals in its `Manuals/` folder (they also open inside the program with F1). `Check_1420MHz_Neural_Studio.bat` in the Standalone folder runs the self-test.

## Milky Way analysis pipeline (command line)

[`Milky_Way_HI_pipeline_V1.2_public_161226a/`](Milky_Way_HI_pipeline_V1.2_public_161226a) is the Python pipeline behind the Milky Way analysis: a physics-informed neural network learns the Galaxy's rotation, mass distribution and HI disc structure from ezCol drift scans, and symbolic regression turns what it learned into explicit laws. Start with its [README](Milky_Way_HI_pipeline_V1.2_public_161226a/README.md): `python run_all.py --data "<folder of ezCol files>"`.

## Downloads

The [latest release](../../releases/latest) has:

- `1420MHz_Neural_Studio_V1.0_Complete_161226a.zip`: the whole program, all three versions, with the manuals.
- `Milky_Way_HI_pipeline_V1.2_public_161226a.zip`: the command-line pipeline.
- `Milky_Way_HI_flythrough_V1.3_131226.mp4`: a fly-through of the 3D hydrogen map of the Milky Way made from LRO-H1 data.

## The RFI tools on their own

The same neural-network interference cleaning is available on its own (a desktop program, a one-file command-line tool, GNU Radio blocks and a C++ library) in [HI-RFI-Cleaner](https://github.com/athornett/HI-RFI-Cleaner).

## Version note

This V1.0 uses the RFI network trained on LRO-H1 data only.

16 Dec 2026 (161226a): this copy of V1.0 differs from the 12 Dec 2026 build only in its contact address (About box and manuals) and in being marked experimental (About tab, startup banner, the pipeline's reports and `DISCLAIMER.txt`). `RELEASE_MANIFEST_SHA256.json` has the checksums of every file.

Feedback: Feedback... in the program, or contact@astronomy.me.uk.
