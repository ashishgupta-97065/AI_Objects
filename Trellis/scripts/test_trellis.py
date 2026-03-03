import sys
import os
os.environ['SPCONV_ALGO'] = 'native'

print("Testing environment...")
try:
    import torch
    print("PyTorch version:", torch.__version__)
    print("CUDA Available:", torch.cuda.is_available())
except ImportError as e:
    print("PyTorch error:", e)

try:
    import spconv
    print("spconv installed successfully")
except ImportError as e:
    print("spconv error:", e)

try:
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import render_utils, postprocessing_utils
    print("Trellis imported successfully")
except ImportError as e:
    print("Trellis error:", e)

print("Test complete.")
