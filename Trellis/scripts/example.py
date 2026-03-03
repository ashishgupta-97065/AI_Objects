import os
import sys
import argparse

# Resolve paths relative to repo root regardless of where script is run from
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)

os.environ['ATTN_BACKEND'] = 'xformers'   # flash-attn not supported on Windows
os.environ['SPCONV_ALGO']  = 'native'     # 'native' = no warmup; 'auto' = benchmarks first

import imageio
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils

# ── CLI arguments ─────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Trellis Image-to-3D pipeline")
parser.add_argument(
    "--image", "-i",
    default=os.path.join(ROOT_DIR, "assets", "example_image", "T.png"),
    help="Path to input image (default: assets/example_image/T.png)"
)
parser.add_argument(
    "--seed", "-s",
    type=int, default=1,
    help="Random seed (default: 1)"
)
parser.add_argument(
    "--steps", type=int, default=25,
    help="Diffusion steps for both stages (default: 25 for max quality)"
)
parser.add_argument(
    "--cfg-sparse", type=float, default=7.5,
    help="CFG guidance for sparse structure stage (default: 7.5)"
)
parser.add_argument(
    "--cfg-slat", type=float, default=3.0,
    help="CFG guidance for SLAT/texture stage (default: 3.0)"
)
parser.add_argument(
    "--simplify", type=float, default=0.95,
    help="Mesh simplification ratio for GLB export 0.0-1.0 (default: 0.95)"
)
parser.add_argument(
    "--texture-size", type=int, default=2048,
    help="Texture atlas size in pixels for GLB (default: 2048 for max quality)"
)
args = parser.parse_args()

# ── Derive output prefix from input filename ─────────────────────────────────
image_name = os.path.splitext(os.path.basename(args.image))[0]   # e.g. "snapdeal_Cozy-Wear-Black-Men"
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def out(suffix):
    """Return output path: outputs/<image_name>_<suffix>"""
    return os.path.join(OUTPUT_DIR, f"{image_name}_{suffix}")

print(f"\n{'='*60}")
print(f"  Input  : {args.image}")
print(f"  Output : {OUTPUT_DIR}/{image_name}_*")
print(f"  Steps  : {args.steps}  |  texture: {args.texture_size}px  |  seed: {args.seed}")
print(f"{'='*60}\n")

# ── Load pipeline ─────────────────────────────────────────────────────────────
pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
pipeline.cuda()

# ── Load image ────────────────────────────────────────────────────────────────
image = Image.open(args.image)

# ── Run pipeline at highest quality ──────────────────────────────────────────
outputs = pipeline.run(
    image,
    seed=args.seed,
    sparse_structure_sampler_params={
        "steps":        args.steps,
        "cfg_strength": args.cfg_sparse,
    },
    slat_sampler_params={
        "steps":        args.steps,
        "cfg_strength": args.cfg_slat,
    },
)
# outputs keys: 'gaussian', 'radiance_field', 'mesh'

# ── Render video previews ─────────────────────────────────────────────────────
print("Rendering Gaussian video...")
video = render_utils.render_video(outputs['gaussian'][0], bg_color=(1, 1, 1))['color']
imageio.mimsave(out("gs.mp4"), video, fps=30)

print("Rendering Radiance Field video...")
video = render_utils.render_video(outputs['radiance_field'][0], bg_color=(1, 1, 1))['color']
imageio.mimsave(out("rf.mp4"), video, fps=30)

print("Rendering Mesh video...")
video = render_utils.render_video(outputs['mesh'][0], bg_color=(1, 1, 1))['normal']
imageio.mimsave(out("mesh.mp4"), video, fps=30)

# ── Export GLB (textured mesh) ────────────────────────────────────────────────
print(f"Baking textures at {args.texture_size}px and exporting GLB...")
glb = postprocessing_utils.to_glb(
    outputs['gaussian'][0],
    outputs['mesh'][0],
    simplify=args.simplify,
    texture_size=args.texture_size,
)
glb.export(out("model.glb"))

# ── Save raw Gaussian PLY ─────────────────────────────────────────────────────
print("Saving Gaussian PLY...")
outputs['gaussian'][0].save_ply(out("gaussians.ply"))

print(f"\n✅ Done! All outputs saved to: {OUTPUT_DIR}")
print(f"   {image_name}_gs.mp4")
print(f"   {image_name}_rf.mp4")
print(f"   {image_name}_mesh.mp4")
print(f"   {image_name}_model.glb")
print(f"   {image_name}_gaussians.ply")
