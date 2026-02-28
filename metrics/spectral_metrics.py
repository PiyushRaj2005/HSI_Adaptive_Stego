import numpy as np

def spectral_angle_mapper(cover_cube: np.ndarray,
                          stego_cube: np.ndarray) -> float:
    """
    SAM per pixel, averaged over the image.
    cover_cube, stego_cube: (H, W, B)
    Returns mean SAM in radians.
    """
    H, W, B = cover_cube.shape
    c = cover_cube.reshape(-1, B).astype(np.float64)
    s = stego_cube.reshape(-1, B).astype(np.float64)
    dot   = np.sum(c * s, axis=1)
    norm_c = np.linalg.norm(c, axis=1)
    norm_s = np.linalg.norm(s, axis=1)
    cos_theta = np.clip(dot / (norm_c * norm_s + 1e-12), -1, 1)
    sam_per_pixel = np.arccos(cos_theta)
    return float(np.mean(sam_per_pixel))

def mean_absolute_spectral_error(cover_cube: np.ndarray,
                                  stego_cube: np.ndarray) -> float:
    return float(np.mean(np.abs(cover_cube.astype(np.float64)
                              - stego_cube.astype(np.float64))))
