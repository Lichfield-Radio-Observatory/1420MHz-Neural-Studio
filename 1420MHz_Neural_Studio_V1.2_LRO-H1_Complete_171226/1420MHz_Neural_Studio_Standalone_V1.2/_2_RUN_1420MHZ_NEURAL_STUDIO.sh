#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Part of the 1420MHz Neural Studio (engine from RadioScope / 1420MHz Galaxy Studio) - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt.
# Start 1420MHz Neural Studio Standalone on Linux or macOS (V5.5). Install first with: sh _1_INSTALL_1420MHZ_NEURAL_STUDIO.sh
START="$(pwd)"
cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1      # V6.2: Python UTF-8 mode, so names in any language can be saved
export PYTHONNOUSERSITE=1   # V9.3: only 1420MHz Neural Studio's own packages, not ones in ~/.local (other versions)
RT=""
[ -f ra_runtime.txt ] && RT="$(head -n 1 ra_runtime.txt)"
[ -n "$RT" ] || RT="$HOME/.neural_gui/miniforge3"
[ -x "$RT/bin/python" ] || { [ -x "$HOME/.radioscope/miniforge3/bin/python" ] && RT="$HOME/.radioscope/miniforge3"; }  # V1.5: RadioScope Standalone's Python, if installed
if [ -x "$RT/bin/python" ]; then PY="$RT/bin/python"; PATH="$RT/bin:$PATH"; export PATH   # tools such as hackrf_clock
else
  echo "1420MHz Neural Studio is not installed yet: run  sh _1_INSTALL_1420MHZ_NEURAL_STUDIO.sh  first (using ${PYTHON:-python3} for now)."
  PY="${PYTHON:-python3}"
fi
# V5.9: with no argument 1420MHz_Neural_Studio_V1.2.grc is opened; a flowgraph given as the argument is opened instead
# (before, Easy_Radio_Astronomy_GUI_V1.2.grc was always passed as well, so "sh _2_RUN_1420MHZ_NEURAL_STUDIO.sh other.grc" stopped with an error).
if [ $# -eq 0 ]; then exec "$PY" neural_gui/neural_studio.py 1420MHz_Neural_Studio_V1.2.grc; fi
F="$1"; shift
case "$F" in /*|-*) ;; *) F="$START/$F" ;; esac      # a relative path is relative to where you started
exec "$PY" neural_gui/neural_studio.py "$F" "$@"
