import numpy as np
from scipy.special import rel_entr

def kl_divergence(cover_band: np.ndarray,
                   stego_band: np.ndarray,
                   n_bins: int = 256) -> float:
    """
    Compute D_KL(P_cover || P_stego).
    Lower values indicate less statistical deviation from cover.
    """
    eps = 1e-10
    flat_c = (cover_band.ravel() >> 8).astype(np.uint8)
    flat_s = (stego_band.ravel() >> 8).astype(np.uint8)

    hist_c = np.bincount(flat_c, minlength=256).astype(float) + eps
    hist_s = np.bincount(flat_s, minlength=256).astype(float) + eps

    P_c = hist_c / hist_c.sum()
    P_s = hist_s / hist_s.sum()

    kl = float(np.sum(rel_entr(P_c, P_s)))  # sum of P_c * log(P_c/P_s)
    return kl
