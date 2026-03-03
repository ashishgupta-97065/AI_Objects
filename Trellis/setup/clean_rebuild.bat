@echo off
:: ============================================================
:: clean_rebuild.bat
:: Builds a clean trellis_clean conda environment from scratch,
:: compiles all CUDA extensions natively on Windows, and runs
:: the example inference script.
::
:: Prerequisites:
::   - NVIDIA CUDA Toolkit 12.1 installed at:
::       C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1
::   - Visual Studio 2022 with C++ Build Tools installed
::   - Anaconda/Miniconda on PATH
:: ============================================================

:: Navigate to repo root (this script lives in setup\ subdir)
cd /d "%~dp0.."

call conda deactivate
call conda remove -n trellis_clean --all -y
call conda create -n trellis_clean python=3.10 -y
call conda activate trellis_clean

:: Step 1: PyTorch + CUDA 12.1 wheels
python -m pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 xformers --index-url https://download.pytorch.org/whl/cu121

:: Step 2: Core Trellis dependencies
python -m pip install pillow imageio imageio-ffmpeg tqdm easydict "opencv-python-headless<4.10" scipy ninja rembg onnxruntime trimesh open3d xatlas pyvista pymeshfix igraph transformers plyfile spconv-cu120 "numpy<2"
python -m pip install onnxscript
python -m pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8

:: Step 3: Kaolin (for flexicubes)
python -m pip install kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html

:: Step 4: Load MSVC + CUDA environment for native compilation
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1
set DISTUTILS_USE_SDK=1

:: Step 5: Compile nvdiffrast natively
python -m pip install git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation

:: Step 6: Compile flexicubes
python -m pip install git+https://github.com/microsoft/flexicubes.git

:: Step 7: Compile diff_gaussian_rasterization from the local submodule
cd mip-splatting\submodules\diff-gaussian-rasterization
python -m pip install -e . --no-build-isolation
cd ..\..\..

:: Step 8: Pin numpy back (some installs above may bump it)
python -m pip install "numpy<2" "opencv-python-headless<4.10"

:: Step 9: Run the example
python scripts\example.py
