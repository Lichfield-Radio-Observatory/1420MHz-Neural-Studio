1420MHz Neural Studio Standalone V1.2 BETA (171226) - no GNU Radio needed
1. Unzip somewhere you can write (e.g. D:\), not in Program Files.
2. Right-click _1_INSTALL_1420MHZ_NEURAL_STUDIO_RUN_AS_ADMINISTRATOR.bat -> Run as administrator (once). It uses the
   same Python as 1420MHz Drift Scan Studio / Galaxy Studio Standalone (%LOCALAPPDATA%\EzRA_GUI\miniforge3) - if that
   is installed it is found, and only the extra packages (astropy, plotly, python-docx, PyTorch CPU) are added.
   Needs an internet connection and about 3 GB of disk space.
3. Start: _2_RUN_1420MHZ_NEURAL_STUDIO.bat (or ..._SMALL_BLOCKS.bat for the small-blocks flowgraph).
   Check_1420MHz_Neural_Studio.bat tests the installation and the network; 1420MHz_Neural_Studio_with_console.bat
   shows all messages.
Linux / macOS: sh _1_INSTALL_1420MHZ_NEURAL_STUDIO.sh, then sh _2_RUN_1420MHZ_NEURAL_STUDIO.sh
Manual: 1420MHz_Neural_Studio_Standalone_V1.2_Manual_171226.docx (also inside the program: F1).
EXPERIMENTAL machine-learning project; PERMANENT BETA - see DISCLAIMER.txt.
