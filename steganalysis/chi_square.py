import numpy as np
from scipy.stats import chi2

def chi_square_attack(band: np.ndarray, n_bins: int = 256) -> dict:
    """
    Test for even/odd value pairing induced by LSB substitution.
    p > 0.05 -> fail to detect (embedding not confirmed).
    """
    flat = band.ravel()
    # Scale to 8-bit range for histogram (256 bins)
    flat_8bit = (flat >> 8).astype(np.uint8)   # take top 8 bits
    hist = np.bincount(flat_8bit, minlength=256).astype(float)

    chi_stat = 0.0
    k = 0
    for i in range(0, 256, 2):
        n_even = hist[i]
        n_odd  = hist[i + 1] if i + 1 < 256 else 0
        expected = (n_even + n_odd) / 2.0
        if expected > 0:
            chi_stat += ((n_even - expected)**2 + (n_odd - expected)**2) / expected
            k += 1

    dof = k - 1
    p_value = 1 - chi2.cdf(chi_stat, dof)
    return {'chi_statistic': chi_stat, 'dof': dof,
            'p_value': p_value, 'detected': p_value < 0.05}
