=====  1420MHZ NEURAL STUDIO  V1.0 BETA  (121226)  =====
Neural networks and machine learning for hydrogen-line (21 cm) radio astronomy.
Andrew Thornett (astronomy.me.uk), with the assistance of Claude AI (Anthropic). Free software, GNU AGPL-3.0.

WHAT IT DOES
  * Removes interference (RFI) from any hydrogen-line data - ezCol files, text / CSV tables, single-spectrum files,
    NumPy and FITS - with a neural network, protecting the hydrogen line itself (the band where Galactic hydrogen
    can be is worked out for every spectrum from the ezCol header).
  * Estimates missing spectra in short gaps (and a few at each end), listing every estimate.
  * Lets you review what the network found, mark what it got wrong and train it further; everything it learns is
    kept in one portable .hirfi model file.
  * Runs the Milky Way analysis of LRO-H1 / Ptarmigan Array drift scans: calibration, a neural model of the Galaxy's
    hydrogen disc, and the laws of its rotation, mass and structure, with plots and reports.
  * Makes 3D maps of the spiral arms and of the surface of the Galaxy (warped mid-plane and the edges of the gas
    layer), with and without extrapolation into the parts the data do not reach, annotated with rotation speed and
    mass at several radii, the Sun, the Galactic centre, the arms, the warp and the flaring.

THREE VERSIONS (the same program)
  1420MHz_Neural_Studio_V1.0_GRC/               open 1420MHz_Neural_Studio_V1.0.grc in GNU Radio Companion (3.10+)
  1420MHz_Neural_Studio_V1.0_small_blocks_GRC/  the same, its code split into small blocks (see the Block Guide)
  1420MHz_Neural_Studio_Standalone_V1.0/        no GNU Radio needed: run _1_INSTALL_... once, then _2_RUN_...
  Manuals/                                      all the manuals (they also open inside the program: F1)

  GNU Radio versions: for training and the Milky Way analysis also install PyTorch, astropy, plotly and python-docx
  into GNU Radio's Python (python -m pip install torch astropy plotly python-docx). Cleaning works without them.

STAND-ALONE TOOLS
  The same cleaning is available on the command line in hline_rfi.py (any format) and hi_rfi_clean.py (ezCol), and
  the .hirfi model files work in both and (as weights) in the C++ library of 1420MHz Drift Scan Studio.

PERMANENT BETA - see DISCLAIMER.txt. Licence: LICENSE.txt and LICENSING.txt.
Feedback: Feedback... in the program, or contact@astronomy.me.uk
