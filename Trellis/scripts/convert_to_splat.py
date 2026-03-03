import struct
from plyfile import PlyData
import numpy as np

def convert_ply_to_splat(ply_file, splat_file):
    print(f"Reading {ply_file}...")
    plydata = PlyData.read(ply_file)
    vertex = plydata['vertex']
    
    num_pts = len(vertex)
    print(f"Number of splats: {num_pts}")
    
    # Pre-allocate array for Splat data (32 bytes per splat)
    # format:
    # position: 3x float32 (12 bytes)
    # scale: 3x float32 (12 bytes)
    # color: 4x uint8 (4 bytes) - derived from f_dc (SH0)
    # rotation: 4x uint8 (4 bytes) - derived from quaternions
    
    buffer = bytearray(num_pts * 32)
    
    # Calculate colors from SH0
    # SH0 = 0.28209479177387814
    sh_c0 = 0.28209479177387814
    
    for i in range(num_pts):
        v = vertex[i]
        
        # Position (x, y, z)
        struct.pack_into('<3f', buffer, i * 32, v['x'], v['y'], v['z'])
        
        # Scale (scale_0, scale_1, scale_2) -> take exp() to get actual scale
        sx = np.exp(v['scale_0'])
        sy = np.exp(v['scale_1'])
        sz = np.exp(v['scale_2'])
        struct.pack_into('<3f', buffer, i * 32 + 12, sx, sy, sz)
        
        # Color (r, g, b, a)
        # Convert SH0 back to RGB. formula: RGB = SH0 * 0.28209... + 0.5
        r = max(0.0, min(1.0, v['f_dc_0'] * sh_c0 + 0.5))
        g = max(0.0, min(1.0, v['f_dc_1'] * sh_c0 + 0.5))
        b = max(0.0, min(1.0, v['f_dc_2'] * sh_c0 + 0.5))
        
        # Opacity -> Sigmoid
        alpha = 1.0 / (1.0 + np.exp(-v['opacity']))
        
        struct.pack_into('<4B', buffer, i * 32 + 24, 
                        int(r * 255), int(g * 255), int(b * 255), int(alpha * 255))
        
        # Rotation (q0, q1, q2, q3) -> normalized to 0-255
        q = np.array([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']])
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm
        
        # Map [-1, 1] to [0, 255]
        q_bytes = np.clip((q * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)
        struct.pack_into('<4B', buffer, i * 32 + 28, q_bytes[0], q_bytes[1], q_bytes[2], q_bytes[3])
        
    print(f"Writing {splat_file}...")
    with open(splat_file, "wb") as f:
        f.write(buffer)
        
    print("Done!")

if __name__ == "__main__":
    import os
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "outputs")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    convert_ply_to_splat(
        os.path.join(OUTPUT_DIR, "sample.ply"),
        os.path.join(OUTPUT_DIR, "sample.splat")
    )

