@echo off
:: ============================================================
:: compile_nvdiffrast_clean.bat
:: Use this to recompile nvdiffrast and flexicubes when needed,
:: without doing a full environment rebuild.
:: Run from ANYWHERE — script navigates to repo root automatically.
:: ============================================================
cd /d "%~dp0.."

call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
call conda activate trellis_clean
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1
set DISTUTILS_USE_SDK=1

python -m pip install git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation
python -m pip install git+https://github.com/microsoft/flexicubes.git

python scripts\example.py
