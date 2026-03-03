import os
import sys

# Resolve paths relative to repo root regardless of where script is run from
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)

os.environ['ATTN_BACKEND'] = 'xformers'   # flash-attn not supported on Windows
os.environ['SPCONV_ALGO']  = 'native'     # 'native' = no warmup; 'auto' = benchmarks first

import imageio
from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils

OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load pipeline — available models: text-base (342M), text-large (1.1B), text-xlarge (2B)
# NOTE: image-to-3D via example.py generally gives better quality than text-to-3D.
# Recommended workflow: use a text-to-image model first, then feed that image to example.py.
pipeline = TrellisTextTo3DPipeline.from_pretrained("microsoft/TRELLIS-text-xlarge")
pipeline.cuda()

# Run the pipeline with a text prompt
outputs = pipeline.run(
    "A chair looking like a avocado.",
    seed=1,
    # Optional parameters
    sparse_structure_sampler_params={
        "steps": 12,         # diffusion steps for sparse structure stage
        "cfg_strength": 7.5, # classifier-free guidance (higher = more faithful to prompt)
    },
    slat_sampler_params={
        "steps": 12,         # diffusion steps for SLAT (texture/geometry) stage
        "cfg_strength": 7.5, # guidance for detail stage
    },
)
# outputs keys: 'gaussian', 'radiance_field', 'mesh'

# Render turntable videos
video = render_utils.render_video(outputs['gaussian'][0])['color']
imageio.mimsave(os.path.join(OUTPUT_DIR, "sample_gs.mp4"), video, fps=30)
video = render_utils.render_video(outputs['radiance_field'][0])['color']
imageio.mimsave(os.path.join(OUTPUT_DIR, "sample_rf.mp4"), video, fps=30)
video = render_utils.render_video(outputs['mesh'][0])['normal']
imageio.mimsave(os.path.join(OUTPUT_DIR, "sample_mesh.mp4"), video, fps=30)

# Export textured GLB (requires nvdiffrast + diff_gaussian_rasterization compiled)
glb = postprocessing_utils.to_glb(
    outputs['gaussian'][0],
    outputs['mesh'][0],
    simplify=0.95,      # fraction of triangles to remove (0.95 keeps ~5% → lightweight mesh)
    texture_size=1024,  # texture atlas resolution in pixels (512 / 1024 / 2048)
)
glb.export(os.path.join(OUTPUT_DIR, "sample.glb"))

# Save raw Gaussian splat as PLY
outputs['gaussian'][0].save_ply(os.path.join(OUTPUT_DIR, "sample.ply"))

print(f"\nAll outputs saved to: {OUTPUT_DIR}")
