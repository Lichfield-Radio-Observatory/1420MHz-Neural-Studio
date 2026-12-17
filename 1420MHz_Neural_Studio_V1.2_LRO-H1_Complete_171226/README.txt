=====  1420MHZ NEURAL STUDIO  V1.2 BETA  (171226)  =====
Neural networks and machine learning for hydrogen-line (21 cm) radio astronomy.
Andrew Thornett (astronomy.me.uk), with the assistance of Claude AI (Anthropic). Free software, GNU AGPL-3.0.

EXPERIMENTAL MACHINE-LEARNING PROJECT. The neural networks here teach themselves from limited data: drift scans
from one small telescope, covering part of the sky through a wide beam. Their results (interference flags, the
Galaxy model, its laws of rotation, mass and structure, the 3D maps and the stacked spectra) are approximations that
can be wrong. They are NOT an authoritative account of the structure of the Milky Way, and NOT new measurements of
it: for that, see the established all-sky hydrogen surveys (such as HI4PI) and the peer-reviewed literature.
Agreement with established results checks the method; disagreement most likely comes from the method or the data,
not a discovery. Full wording: DISCLAIMER.txt.

WHAT IT DOES
  * Removes interference (RFI) from any hydrogen-line data - ezCol files, text / CSV tables, single-spectrum files,
    NumPy and FITS - with a neural network, protecting the hydrogen line itself (the band where Galactic hydrogen
    can be is worked out for every spectrum from the ezCol header). The built-in network was trained on LRO-H1 data
    (the Ptarmigan Array drift scans).
  * Estimates missing spectra in short gaps (and a few at each end), listing every estimate.
  * Lets you review what the network found, mark what it got wrong and train it further; everything it learns is
    kept in one portable .hirfi model file.
  * Runs the Milky Way analysis of LRO-H1 / Ptarmigan Array drift scans: calibration, a neural model of the Galaxy's
    hydrogen disc, and the laws of its rotation, mass and structure, with plots and reports.
  * Makes 3D maps of the spiral arms and of the surface of the Galaxy (warped mid-plane and the edges of the gas
    layer), with and without extrapolation into the parts the data do not reach, annotated with rotation speed and
    mass at several radii, the Sun, the Galactic centre, the arms, the warp and the flaring.
  * Draws stacked spectra (NMR style): many hydrogen spectra one above another, position in the Galaxy against
    power, in 2D and 3D (Stacked spectra tab).

NEW IN V1.2 (17 Dec 2026)
  Stacked spectra tab: the spectra of the Milky Way analysis drawn one above another, each a little higher, with the
  nearer traces hiding the ones behind. Stack by Galactic longitude (default), latitude, drift-scan order or
  tangent-point radius; x axis velocity, frequency, kinematic distance or Galactocentric radius. Observed (solid),
  neural model (dashed) and residuals; markers for v = 0, the terminal velocity and the arm crossings; peak ridge-lines
  labelled with the arms; RFI-flag shading; 2D with a tilt for the pseudo-3D look, a rotatable 3D view in the window
  and an interactive 3D page in the web browser; animation; two data sets compared (map 1 vs map 2, say); click a
  trace to see that spectrum; PNG / SVG / CSV / GIF export. The built-in Milky Way analysis scripts are those of
  pipeline V1.3 (stacked spectra in the gallery and reports). Marked as an experimental machine-learning project.

THREE VERSIONS (the same program)
  1420MHz_Neural_Studio_V1.2_GRC/               open 1420MHz_Neural_Studio_V1.2.grc in GNU Radio Companion (3.10+)
  1420MHz_Neural_Studio_V1.2_small_blocks_GRC/  the same, its code split into small blocks (see the Block Guide)
  1420MHz_Neural_Studio_Standalone_V1.2/        no GNU Radio needed: run _1_INSTALL_... once, then _2_RUN_...
  Manuals/                                      all the manuals (they also open inside the program: F1)

  GNU Radio versions: for training and the Milky Way analysis also install PyTorch, astropy, plotly and python-docx
  into GNU Radio's Python (python -m pip install torch astropy plotly python-docx). Cleaning works without them.

STAND-ALONE TOOLS
  The same cleaning is available on the command line in hline_rfi.py (any format) and hi_rfi_clean.py (ezCol), and
  the .hirfi model files work in both and (as weights) in the C++ library of 1420MHz Drift Scan Studio.

PERMANENT BETA - see DISCLAIMER.txt. Licence: LICENSE.txt and LICENSING.txt.
Feedback: Feedback... in the program, or contact@astronomy.me.uk
