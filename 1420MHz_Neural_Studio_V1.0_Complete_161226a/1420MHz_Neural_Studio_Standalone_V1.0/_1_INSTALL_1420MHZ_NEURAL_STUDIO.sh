#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Part of the 1420MHz Neural Studio (engine from RadioScope / 1420MHz Galaxy Studio) - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt.
# ======================================================================
#  1420MHz Neural Studio Standalone - one-time installer for Linux and macOS (new in V5.5)
#  Installs a private Python (Miniforge, conda-forge) with everything 1420MHz Neural Studio needs, including
#  PyTorch (CPU) - the same packages as _1_INSTALL_1420MHZ_NEURAL_STUDIO_RUN_AS_ADMINISTRATOR.bat on Windows. GNU Radio is NOT
#  needed. Nothing is added to your PATH or shell start-up files.
#  Run it from a terminal in this folder:   sh _1_INSTALL_1420MHZ_NEURAL_STUDIO.sh
# ======================================================================
cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1      # V6.2: Python UTF-8 mode, so names in any language can be saved
export PYTHONNOUSERSITE=1   # V9.3: only 1420MHz Neural Studio's own packages, not ones in ~/.local (other versions)
HERE="$(pwd)"
RT="${EZRA_GUI_RUNTIME:-$HOME/.neural_gui/miniforge3}"
[ -x "$RT/bin/python" ] || { [ -x "$HOME/.radioscope/miniforge3/bin/python" ] && RT="$HOME/.radioscope/miniforge3"; }  # V1.5: RadioScope Standalone's Python, if installed
OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS" in
  Linux)  MFOS=Linux ;;
  Darwin) MFOS=MacOSX ;;
  *) echo " This installer is for Linux and macOS. On Windows use _1_INSTALL_1420MHZ_NEURAL_STUDIO_RUN_AS_ADMINISTRATOR.bat."; exit 1 ;;
esac
case "$ARCH" in
  x86_64|amd64) MFARCH=x86_64 ;;
  arm64|aarch64) if [ "$MFOS" = MacOSX ]; then MFARCH=arm64; else MFARCH=aarch64; fi ;;
  *) echo " Unsupported processor: $ARCH"; exit 1 ;;
esac

echo
echo " 1420MHz Neural Studio Standalone installer ($OS, $ARCH)"
echo " ------------------------------------------------"
echo " I will now install the software for the Standalone version of 1420MHz Neural Studio:"
echo " a private copy of Python (Miniforge3, from conda-forge), the Python packages"
echo " 1420MHz Neural Studio uses and PyTorch (CPU). GNU Radio is not needed."
echo
echo " This is quite a lengthy process. The first time it is done on a computer it"
echo " takes several minutes (usually 5-15) and needs an internet connection"
echo " and about 3 GB of disk space. You only need to do it"
echo " once. Please leave this terminal open until it says \"Installation finished\"."
echo " (On Windows, use _1_INSTALL_1420MHZ_NEURAL_STUDIO_RUN_AS_ADMINISTRATOR.bat.)"
echo
echo " Python runtime folder: $RT"
echo

if [ ! -x "$RT/bin/python" ]; then
  MF="${TMPDIR:-/tmp}/Miniforge3-$MFOS-$MFARCH.sh"
  MFVER=25.11.0-0      # a fixed Miniforge release (Python 3.12), so a newer one with an untested Python is not used
  URL="https://github.com/conda-forge/miniforge/releases/download/$MFVER/Miniforge3-$MFOS-$MFARCH.sh"
  echo "[1/4] Downloading Miniforge3 (about 90 MB) - this can take a minute or two..."
  if command -v curl >/dev/null 2>&1; then curl -fsSL -o "$MF" "$URL"; else wget -q -O "$MF" "$URL"; fi
  # 1420MHz Neural Studio V1.0 BETA (audit F21): the installer must be exactly the published Miniforge 25.11.0-0
  case "$MFOS-$MFARCH" in
    Linux-x86_64) MF_SHA=28bc73d1cc37d6db2c5eb3757bc4c79b31803b7bed505bc67ec8141e7e4e2c4e ;;
    Linux-aarch64) MF_SHA=7abb8d7bffa75e12ead6760d090973a7a49ea26b36717717239464b5657c1455 ;;
    MacOSX-arm64) MF_SHA=e661edc406c2e4894e965e4279fdc295650dceb6e1f3a851e38c8768e6312522 ;;
    MacOSX-x86_64) MF_SHA=9c6a6b0ce89348adcb70ef221a6b289442c20173fff27a2c54a8397de02ce496 ;;
    *) MF_SHA= ;;
  esac
  if [ -s "$MF" ] && [ -n "$MF_SHA" ]; then
    if command -v sha256sum >/dev/null 2>&1; then GOT=$(sha256sum "$MF" | cut -d' ' -f1); else GOT=$(shasum -a 256 "$MF" | cut -d' ' -f1); fi
    if [ "$GOT" != "$MF_SHA" ]; then
      echo " The Miniforge3 installer is NOT the published file (SHA-256 differs):"
      echo "    expected $MF_SHA"
      echo "    found    $GOT"
      echo " It may be damaged or replaced and has not been run."
      rm -f "$MF"
      exit 1
    fi
    echo "      SHA-256 checked - this is the published Miniforge3 $MFVER."
  fi
  if [ ! -s "$MF" ]; then
    echo " Could not download Miniforge. Check the internet connection, or download"
    echo " Miniforge3-$MFOS-$MFARCH.sh from https://github.com/conda-forge/miniforge/releases/tag/$MFVER,"
    echo " save it as $MF and run this installer again."
    exit 1
  fi
  echo "[2/4] Installing Miniforge3 into $RT (a few minutes) ..."
  mkdir -p "$(dirname "$RT")"
  sh "$MF" -b -p "$RT" >/dev/null || { echo " Miniforge did not install into $RT. Delete that folder and try again."; exit 1; }
  rm -f "$MF"
fi

CONDA="$RT/bin/conda"
echo "[3/4] Installing Python packages (Qt, numpy, scipy, plotting, astronomy, 3D maps, Word reports)."
echo "      This is the longest step - several minutes, with long pauses between messages."
# Python kept below 3.14 (1420MHz Neural Studio is tested with 3.11 to 3.13)
if ! "$CONDA" install -y -q -c conda-forge "python>=3.10,<3.14" numpy scipy pyqt pyyaml matplotlib \
     astropy plotly python-docx; then
  echo " Package installation reported an error. Trying the essential packages only..."
  "$CONDA" install -y -q -c conda-forge "python>=3.10,<3.14" numpy scipy pyqt pyyaml matplotlib \
    || { echo " The Python packages could not be installed. See the messages above."; exit 1; }
fi
echo "[4/4] Installing PyTorch (CPU version) for training and the Milky Way analysis..."
if [ "$MFOS" = MacOSX ]; then
  "$RT/bin/python" -m pip install -q --no-input torch || echo "   (PyTorch could not be installed - cleaning works without it)"
else
  "$RT/bin/python" -m pip install -q --no-input torch --index-url https://download.pytorch.org/whl/cpu \
    || echo "   (PyTorch could not be installed - cleaning works without it)"
fi

echo "$RT" > "$HERE/ra_runtime.txt"
# V3.2 (audit F21): the exact packages and builds now installed
"$CONDA" list --explicit --md5 > "$HERE/installed_packages_lock.txt" 2>/dev/null
"$RT/bin/python" -m pip freeze >> "$HERE/installed_packages_lock.txt" 2>/dev/null
chmod +x "$HERE/_2_RUN_1420MHZ_NEURAL_STUDIO.sh" "$HERE/Check_1420MHz_Neural_Studio.sh" 2>/dev/null

echo
echo " Checking the installation..."
if "$RT/bin/python" "$HERE/neural_gui/neural_studio.py" --selftest; then
  echo
  echo " ==============================================================="
  echo "  Installation finished. Start 1420MHz Neural Studio with:  sh _2_RUN_1420MHZ_NEURAL_STUDIO.sh"
  echo " ==============================================================="
else
  echo
  echo " ==============================================================="
  echo "  The installation check found a problem (see the lines marked"
  echo "  MISSING or FAILED above). Run this installer again; if the"
  echo "  problem stays, see \"Troubleshooting\" in the manual."
  echo " ==============================================================="
  exit 1
fi
