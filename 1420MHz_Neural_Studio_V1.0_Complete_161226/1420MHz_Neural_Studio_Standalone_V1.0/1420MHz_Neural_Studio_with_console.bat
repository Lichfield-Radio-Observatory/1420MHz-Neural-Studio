@echo off
rem SPDX-License-Identifier: AGPL-3.0-only
rem Part of the 1420MHz Neural Studio (engine from RadioScope / 1420MHz Galaxy Studio) - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt.
rem Start 1420MHz Neural Studio with a console window showing all messages (for troubleshooting).
setlocal
rem RadioScope V6.2: Python UTF-8 mode, so names in any language can be saved in data files
set "PYTHONUTF8=1"
rem RadioScope V9.3: only 1420MHz Neural Studio's own Python packages are used, not ones installed for your user
rem account in %APPDATA%\Python (they could be other versions)
set "PYTHONNOUSERSITE=1"
cd /d "%~dp0"
set "RT="
if exist "%~dp0ra_runtime.txt" set /p RT=<"%~dp0ra_runtime.txt"
if not defined RT set "RT=%LOCALAPPDATA%\EzRA_GUI\miniforge3"
if not exist "%RT%\python.exe" if exist "%LOCALAPPDATA%\RadioScope\miniforge3\python.exe" set "RT=%LOCALAPPDATA%\RadioScope\miniforge3"
if not exist "%RT%\python.exe" if exist "%LOCALAPPDATA%\RA_Suite\miniforge3\python.exe" set "RT=%LOCALAPPDATA%\RA_Suite\miniforge3"
if not exist "%RT%\python.exe" if exist "%SystemDrive%\RA_Suite_runtime\miniforge3\python.exe" set "RT=%SystemDrive%\RA_Suite_runtime\miniforge3"
if not exist "%RT%\python.exe" (
  echo 1420MHz Neural Studio is not installed yet. Run _1_INSTALL_1420MHZ_NEURAL_STUDIO_RUN_AS_ADMINISTRATOR.bat first.
  pause
  exit /b 1
)
call "%RT%\Scripts\activate.bat" "%RT%"
"%RT%\python.exe" "%~dp0neural_gui\neural_studio.py" %*
echo.
echo 1420MHz Neural Studio has closed. The log is in %LOCALAPPDATA%\Neural_Studio\neural_studio.log
pause
