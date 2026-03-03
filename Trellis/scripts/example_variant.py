import os
import sys

# Resolve paths relative to repo root regardless of where script is run from
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)

os.environ['ATTN_BACKEND'] = 'xformers'   # flash-attn not supported on Windows
os.environ['SPCONV_ALGO']  = 'native'     # 'native' = no warmup; 'auto' = benchmarks first

import imageio
import numpy as np
import open3d as o3d
from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils

OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load pipeline
pipeline = TrellisTextTo3DPipeline.from_pretrained("microsoft/TRELLIS-text-xlarge")
pipeline.cuda()

# Load an existing mesh to restyle — geometry is kept, only texture/appearance changes.
# Swap "assets/T.ply" for any .ply mesh you want to apply a new look to.
base_mesh = o3d.io.read_triangle_mesh(os.path.join(ROOT_DIR, "assets", "T.ply"))

# Run variant generation with a style prompt
outputs = pipeline.run_variant(
    base_mesh,
    "Rugged, metallic texture with orange and white paint finish, suggesting a durable, industrial feel.",
    seed=1,
    # Optional parameters
    slat_sampler_params={
        "steps": 12,         # diffusion steps for SLAT (texture/appearance) stage
        "cfg_strength": 7.5, # guidance strength (higher = closer to prompt)
    },
    # Note: sparse_structure_sampler_params is NOT used here — geometry is fixed from base_mesh
)
# outputs keys: 'gaussian', 'radiance_field', 'mesh'

# Save side-by-side Gaussian + Mesh video
video_gs   = render_utils.render_video(outputs['gaussian'][0])['color']
video_mesh = render_utils.render_video(outputs['mesh'][0])['normal']
video = [np.concatenate([frame_gs, frame_mesh], axis=1) for frame_gs, frame_mesh in zip(video_gs, video_mesh)]
imageio.mimsave(os.path.join(OUTPUT_DIR, "sample_variant.mp4"), video, fps=30)

print(f"\nAll outputs saved to: {OUTPUT_DIR}")
