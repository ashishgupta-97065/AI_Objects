import os
import sys
import argparse
import glob

# Resolve paths relative to repo root regardless of where script is run from
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)

os.environ['ATTN_BACKEND'] = 'xformers'   # flash-attn not supported on Windows
os.environ['SPCONV_ALGO']  = 'native'     # 'native' = no warmup; 'auto' = benchmarks first

import numpy as np
import imageio
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils

# ── CLI arguments ─────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Trellis Multi-Image-to-3D pipeline")
parser.add_argument(
    "--images", "-i", nargs="+",
    default=None,
    help="Paths to 2+ input images of the same object. If omitted, uses assets/example_multi_image/"
)
parser.add_argument(
    "--name", "-n", default=None,
    help="Output file prefix (default: derived from first image filename)"
)
parser.add_argument(
    "--seed", "-s", type=int, default=1,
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
    "--texture-size", type=int, default=1024,
    help="Texture atlas size in pixels for GLB (default: 1024)"
)
args = parser.parse_args()

# ── Resolve image list ─────────────────────────────────────────────────────────
if args.images:
    image_paths = args.images
else:
    # Default: all images in assets/example_multi_image/, sorted
    default_dir = os.path.join(ROOT_DIR, "assets", "example_multi_image")
    image_paths = sorted(
        glob.glob(os.path.join(default_dir, "*.png")) +
        glob.glob(os.path.join(default_dir, "*.jpg")) +
        glob.glob(os.path.join(default_dir, "*.webp"))
    )
    if not image_paths:
        print(f"ERROR: No images found in {default_dir}")
        sys.exit(1)

print(f"  Using {len(image_paths)} images:")
for p in image_paths: print(f"    {p}")

# ── Derive output prefix ───────────────────────────────────────────────────────
if args.name:
    prefix = args.name
else:
    # Strip the trailing _1 / _2 / _3 suffix from first filename, add _multi
    first_stem = os.path.splitext(os.path.basename(image_paths[0]))[0]  # e.g. "snapdeal_..._1"
    # Remove trailing _<digit> if present
    import re
    prefix = re.sub(r'_\d+$', '', first_stem) + "_multi"               # e.g. "snapdeal_..._multi"

OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def out(suffix):
    return os.path.join(OUTPUT_DIR, f"{prefix}_{suffix}")

print(f"\n{'='*60}")
print(f"  Images : {len(image_paths)} files")
print(f"  Output : {OUTPUT_DIR}/{prefix}_*")
print(f"  Steps  : {args.steps}  |  texture: {args.texture_size}px  |  seed: {args.seed}")
print(f"{'='*60}\n")

# ── Load pipeline ─────────────────────────────────────────────────────────────
pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
pipeline.cuda()

# ── Load images ───────────────────────────────────────────────────────────────
images = [Image.open(p) for p in image_paths]

# ── Run multi-image consensus pipeline ───────────────────────────────────────
outputs = pipeline.run_multi_image(
    images,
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

# ── Render videos ─────────────────────────────────────────────────────────────
print("Rendering Gaussian video...")
video = render_utils.render_video(outputs['gaussian'][0], bg_color=(1, 1, 1))['color']
imageio.mimsave(out("gs.mp4"), video, fps=30)

print("Rendering Radiance Field video...")
video = render_utils.render_video(outputs['radiance_field'][0], bg_color=(1, 1, 1))['color']
imageio.mimsave(out("rf.mp4"), video, fps=30)

print("Rendering Mesh video...")
video = render_utils.render_video(outputs['mesh'][0], bg_color=(1, 1, 1))['normal']
imageio.mimsave(out("mesh.mp4"), video, fps=30)

# ── Side-by-side Gaussian + Mesh video ───────────────────────────────────────
print("Rendering side-by-side comparison video...")
video_gs   = render_utils.render_video(outputs['gaussian'][0], bg_color=(1, 1, 1))['color']
video_mesh = render_utils.render_video(outputs['mesh'][0], bg_color=(1, 1, 1))['normal']
video = [np.concatenate([gs, mesh], axis=1) for gs, mesh in zip(video_gs, video_mesh)]
imageio.mimsave(out("compare.mp4"), video, fps=30)

# ── Export GLB ────────────────────────────────────────────────────────────────
print(f"Baking textures at {args.texture_size}px and exporting GLB...")
glb = postprocessing_utils.to_glb(
    outputs['gaussian'][0],
    outputs['mesh'][0],
    simplify=args.simplify,
    texture_size=args.texture_size,
)
glb.export(out("model.glb"))

# ── Save raw PLY ──────────────────────────────────────────────────────────────
print("Saving Gaussian PLY...")
outputs['gaussian'][0].save_ply(out("gaussians.ply"))

print(f"\n✅ Done! All outputs saved to: {OUTPUT_DIR}")
print(f"   {prefix}_gs.mp4")
print(f"   {prefix}_rf.mp4")
print(f"   {prefix}_mesh.mp4")
print(f"   {prefix}_compare.mp4")
print(f"   {prefix}_model.glb")
print(f"   {prefix}_gaussians.ply")
