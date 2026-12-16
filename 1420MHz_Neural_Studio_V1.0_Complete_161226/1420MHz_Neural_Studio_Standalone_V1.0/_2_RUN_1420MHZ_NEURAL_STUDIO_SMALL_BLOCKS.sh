#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Part of the 1420MHz Neural Studio (engine from RadioScope / 1420MHz Galaxy Studio) - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt.
# Start the small blocks version of 1420MHz Neural Studio Standalone on Linux or macOS (V2.6). Install first with: sh _1_INSTALL_1420MHZ_NEURAL_STUDIO.sh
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
exec "$PY" neural_gui/neural_studio.py --small-blocks "$@"
