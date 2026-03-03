# AI_Objects

AI-powered 3D asset generation pipeline — a self-contained Windows-native toolkit.

## Modules

| Folder | Status | Description |
|---|---|---|
| [`Trellis/`](Trellis/) | ✅ Active | Image/text → 3D mesh (`.glb`), Gaussian splat (`.ply`), and preview videos |
| [`Hunyuan/`](Hunyuan/) | 🔜 Coming soon | Hunyuan3D — alternative 3D generation model |
| [`WebInterface/`](WebInterface/) | 🔜 Coming soon | Web UI for running and previewing all 3D generation pipelines |

## Quick Start

Each module is fully self-contained. Start with Trellis:

```bash
cd Trellis
setup\clean_rebuild.bat       # First time: builds conda env + compiles CUDA extensions
conda activate trellis_clean
python scripts\example.py --image path\to\your_image.jpg
```

Outputs land in `Trellis/outputs/` named after your input file.

## Requirements

- Windows 10/11 x64
- NVIDIA GPU ≥ 12 GB VRAM
- NVIDIA CUDA Toolkit 12.1 (system install)
- Visual Studio 2022 with C++ Build Tools
- Anaconda/Miniconda

See each module's `README.md` for full setup instructions.
