import spectral
import numpy as np

def load_hsi(hdr_path, raw_path, dtype=np.uint16):
    """
    Loads a hyperspectral image from ENVI format and normalizes it.
    """
    img = spectral.open_image(hdr_path)
    cube = img.load()                       # shape: (H, W, B), float32
    # Normalize to target dtype range
    cube_min = cube.min()
    cube_max = cube.max()
    scale = np.iinfo(dtype).max
    cube_norm = ((cube - cube_min) / (cube_max - cube_min) * scale)
    return cube_norm.astype(dtype)          # uint16: values 0-65535
