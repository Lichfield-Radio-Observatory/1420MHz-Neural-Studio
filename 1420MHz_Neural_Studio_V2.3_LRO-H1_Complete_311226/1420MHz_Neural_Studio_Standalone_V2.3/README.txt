=====  1420MHZ NEURAL STUDIO  V2.3 BETA  (311226)  =====
Neural networks and machine learning for hydrogen-line (21 cm) radio astronomy.
Andrew Thornett (astronomy.me.uk), with the assistance of Claude AI (Anthropic). Free software, GNU AGPL-3.0.

EXPERIMENTAL MACHINE-LEARNING PROJECT. The neural networks here teach themselves from limited data: drift scans
from one small telescope, covering part of the sky through a wide beam. Their results (interference flags, the
Galaxy model, the 3D maps and the stacked spectra) are approximations that
can be wrong. They are NOT an authoritative account of the structure of the Milky Way, and NOT new measurements of
it: for that, see the established all-sky hydrogen surveys (such as HI4PI) and the peer-reviewed literature.
Agreement with established results checks the method; disagreement most likely comes from the method or the data,
not a discovery. Full wording: DISCLAIMER.txt.

READ THIS FIRST: WHAT IS NOT MEASURED
  A good match is not a measurement. Not measured: the thickness of the hydrogen layer, the rotation curve outside
  the Sun's orbit, Oort's constants, the mass beyond the Sun's orbit and how much of it is dark, the warp, the
  density in the mid-plane and the mass of the gas. Very different Galaxies match the recordings about equally
  well, so the program gives no values for these.
  Versions up to 1.3 did give values for them. Please do not use or quote those: the telescope's beam was followed
  with only 13 directions, about 8 degrees apart, and each fit was stopped before it had settled.

WHAT IT DOES
  * Removes interference (RFI) from any hydrogen-line data - ezCol files, text / CSV tables, single-spectrum files,
    NumPy and FITS - with a neural network, protecting the hydrogen line itself (the band where Galactic hydrogen
    can be is worked out for every spectrum from the ezCol header). The built-in network was trained on LRO-H1 data
    (the Ptarmigan Array drift scans).
  * Estimates missing spectra in short gaps (and a few at each end), listing every estimate.
  * Lets you review what the network found, mark what it got wrong and train it further; everything it learns is
    kept in one portable .hirfi model file.
  * Runs the Milky Way analysis of LRO-H1 / Ptarmigan Array drift scans: calibration, maps of the spiral arms from
    the velocities, and a neural model of the Galaxy seen through the telescope's own beam, with plots and reports.
  * Makes 3D maps of the spiral arms, annotated with the Sun, the Galactic centre, the arms and their heights.
  * Calibrates ezCol recordings in kelvin (Calibrate tab): with the LAB hydrogen survey, with hot and cold loads,
    and with a small neural network taught by LAB. Checks for overload, drift, the Sun and wrong pointing. Saves
    the result for ezCon.
  * Draws the hydrogen line along any circle of declination (Declination scan tab): a chart of the sky, a contour
    map of right ascension against speed and a surface in 3D on one plate, from the LAB survey through your beam,
    from your recordings or from their neural model.
  * Draws stacked spectra (NMR style): many hydrogen spectra one above another, position in the Galaxy against
    power, in 2D and 3D (Stacked spectra tab).

NEW IN V2.3 (31 Dec 2026)
  Declination scan tab, wide plates: a new curve between the contour map and the 3D surface shows the brightest
  hydrogen of every place of the scan - against right ascension for a drift scan, against declination for a circle
  of right ascension, against azimuth or the angle along the circle for the others. From your recordings and their
  neural model the left axis is in decibels above the receiver noise, 10 log10(1 + T/Tsys), which needs no
  calibration because the recordings are ratios to that noise; the right axis is kelvin on the rough scale of the
  analysis. From the LAB survey the curve is in kelvin only. Portrait plates and all numbers are unchanged.

NEW IN V2.2 (31 Dec 2026)
  Milky Way tab: the new button "Limitations report..." saves a report of the limits of the neural Galaxy model of
  the project, as a Word document or a web page. It is made from the project itself: which sky was recorded and
  when, the beam, the interference, the two brightness scales, every fit (settled, sound, held back), how well the
  model matches, what is not measured and why, what is adopted and assumed, and what the model can be used for.
  Where a step of the analysis has not run, the report says so. Nothing else is changed.

NEW IN V2.1 (31 Dec 2026)
  Declination scan tab: besides a circle of declination, the hydrogen can be drawn along a circle of right
  ascension (from pole to pole), along a circle of elevation for your latitude, longitude and a time (once round
  the horizon), and along any great circle at an angle that you choose. For these the chart is a map of the whole
  sky. From the LAB survey they work anywhere; from your recordings only the places within 2 degrees of a drift
  scan are drawn, and nothing is filled in between. Scans along a circle of declination are unchanged.

NEW IN V2.0 (31 Dec 2026)
  Declination scan tab: the title of a plate can give the observatory, its location, the dates, the author or
  scientist and the equipment. You type them in five fields; an empty field is left out. The dates can be taken
  from the recordings of the project. The details are also written in the heading of the CSV table and on the 3D
  page, and they are kept with your settings. All calculations are unchanged.

NEW IN V1.9 (31 Dec 2026)
  New tab Declination scan: the hydrogen line along any circle of declination, as a drift scan sees it. One plate
  has three pictures: a chart of the sky with the circle in red, a contour map of right ascension against speed,
  and the same as a surface in 3D. The hydrogen comes from the LAB survey, blurred to your beam, for any
  declination from -90 to +90 degrees, or from your own recordings and their neural model for the declinations that
  you recorded. The plate can be saved as a picture, a table and a 3D page for the web browser. The cleaning, the
  networks, the Milky Way analysis and the Calibrate tab are unchanged.

NEW IN V1.8 (30 Dec 2026)
  The analysis scripts have no fixed observing site any more (pipeline V1.6). Before, step0_beam.py and fig_sun.py
  worked out the place of the Sun for one fixed site. Now they take the Sun as seen from the centre of the Earth,
  at most 0.0025 degree from where any telescope sees it. The width of the beam and the pointing stay the same, and
  results made by V1.6 and V1.7 stay valid. All other calculations and the networks are unchanged.

NEW IN V1.7 (30 Dec 2026)
  Only texts are corrected; the calculations are those of V1.6. V1.6 said that ezCon shows the right speeds with
  the ezRA files that this program saves. Only the frequencies are right there. The speeds in ezCon and ezGal stay
  about 1.15 km/s too low for recordings of 2.4 MHz in 256 channels, because these programs take the middle between
  freqMin and freqMax as the hydrogen line at rest. The speeds in this program, its maps and its tables are not
  affected. Easy Radio Astronomy (ezRA) is credited by its link, https://github.com/tedcline/ezRA.

NEW IN V1.6 (29 Dec 2026)
  The right speeds. Earlier versions placed every channel of an ezCol file up to one channel too high in frequency,
  half a channel in the middle of the band. The speeds in the Milky Way analysis, its maps and the Calibrate tab
  were therefore too low, for LRO-H1 by 1.0 km/s near zero and 1.6 km/s at -70 km/s. Now each channel lies at the
  frequency at which ezCol tuned it. Cleaned files and files in kelvin give the first and the last channel in their
  header, so ezCon shows the right frequencies too. The networks are unchanged.
  Maps, reports and files made by earlier versions stay as they are. When you run the Milky Way analysis again in
  an old project folder, the program works everything out again from the raw files, with new fits of the Galaxy
  model. This takes some hours.

NEW IN V1.5 (29 Dec 2026)
  New tab Calibrate: from ezRA recordings to kelvin. It compares the hydrogen in your recordings with the LAB
  survey, blurred to your telescope's beam. It uses hot and cold loads, if you record them, to measure the receiver
  and to find overload. A small neural network learns from LAB how the system temperature follows the state of the
  receiver. The result can be saved for ezCon, in kelvin. Practice data from a simulated telescope are included.
  The tab is the program 1420MHz HI Calibrator V1.0. The cleaning, the networks and the Milky Way analysis are
  unchanged.
  The Milky Way analysis still sets its kelvin scale from the hydrogen near the Sun, as before. Compared with the
  LAB survey, that scale is about 20 % too low for the LRO-H1 recordings of 2024.

NEW IN V1.4 (28 Dec 2026)
  The Milky Way analysis is corrected (pipeline V1.4). The telescope's beam is followed with a fine grid of
  directions instead of 13, each fit of the Galaxy model goes on until it settles, and each finished fit is tested
  on a finer grid. Values that earlier versions gave for the thickness of the gas layer, the outer rotation curve,
  Oort's constants, masses beyond the Sun's orbit, dark matter, the warp and the gas mass are withdrawn: very
  different Galaxies match the recordings about equally well. The program says so in the Milky Way tab, the report,
  the figures and the films, and does not show results of older versions. The 3D surface map is withdrawn. New:
  fits with held values, to see what your data can tell. Mended: in a new, empty project folder the analysis
  stopped at the picture of the Sun, because a folder was missing. The cleaning and its network are unchanged.

NEW IN V1.3 (25 Dec 2026)
  The program can make a narrated film of itself (a tour), of the results of the data that is loaded, or of both,
  in a length that you choose, with two synthesised voices: button "Make a film...". The words of the results film
  are written from the measurements. No other part of the program has changed.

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
  1420MHz_Neural_Studio_V2.3_GRC/               open 1420MHz_Neural_Studio_V2.3.grc in GNU Radio Companion (3.10+)
  1420MHz_Neural_Studio_V2.3_small_blocks_GRC/  the same, its code split into small blocks (see the Block Guide)
  1420MHz_Neural_Studio_Standalone_V2.3/        no GNU Radio needed: run _1_INSTALL_... once, then _2_RUN_...
  Manuals/                                      all the manuals (they also open inside the program: F1)

  GNU Radio versions: for training and the Milky Way analysis also install PyTorch, astropy, plotly and python-docx
  into GNU Radio's Python (python -m pip install torch astropy plotly python-docx). Cleaning works without them.

FILMS
  They need the voices of Windows 10 or 11 (on Linux: espeak-ng). FFmpeg (ffmpeg.org) is used if it is installed.
  The films are made by LRO Film Maker V1.1 by Andrew Thornett, which is part of this program. It uses NumPy (BSD
  licence) and Pillow (MIT-CMU licence), the voices that belong to Windows, and FFmpeg (LGPL/GPL, ffmpeg.org) if
  that is installed on the computer. FFmpeg is not supplied with this program.

STAND-ALONE TOOLS
  The same cleaning is available on the command line in hline_rfi.py (any format) and hi_rfi_clean.py (ezCol), and
  the .hirfi model files work in both and (as weights) in the C++ library of 1420MHz Drift Scan Studio.

PERMANENT BETA - see DISCLAIMER.txt. Licence: LICENSE.txt and LICENSING.txt.
Feedback: Feedback... in the program, or contact@astronomy.me.uk
