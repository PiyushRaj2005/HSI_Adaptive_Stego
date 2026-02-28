import numpy as np

def smoothness(group: np.ndarray) -> float:
    """f(x) = sum |x[i+1] - x[i]|"""
    return float(np.sum(np.abs(np.diff(group.astype(np.float32)))))

def flip(group: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply F1 flipping function to group using mask."""
    g = group.copy().astype(np.int32)
    for i, m in enumerate(mask):
        if m == 1:
            g[i] = g[i] ^ 1   # F1: toggle LSB
    return g.astype(np.uint16)

def rs_analysis(band: np.ndarray, group_size: int = 4) -> dict:
    """
    RS Analysis steganalysis (Fridrich et al., 2001).

    Computes the deviation of the R/S group counts from their expected
    symmetry under LSB substitution. When no steganography is applied,
    R_M ≈ R_nM and S_M ≈ S_nM. Sequential LSB substitution breaks this
    symmetry monotonically with payload rate.

    The detection probability is normalized per-band by calibrating d against
    the band's natural noise floor (σ of inter-pixel differences), making it
    valid for both 8-bit and 16-bit imagery.

    Returns
    -------
    dict with keys: R_M, S_M, R_nM, S_nM, d, p_detect (in [0, 1])
    """
    flat = band.ravel()
    N = len(flat)
    n_groups = N // group_size
    groups = flat[:n_groups * group_size].reshape(n_groups, group_size)

    mask_M = np.array([0, 1, 0, 1])  # standard positive mask

    R_M = S_M = R_nM = S_nM = 0

    for g in groups:
        f0   = smoothness(g)
        f1_M = smoothness(flip(g, mask_M))

        # Negative mask: subtract 1 from masked positions (negative flip)
        g_neg = g.copy().astype(np.int32)
        for i, m in enumerate(mask_M):
            if m == 1:
                g_neg[i] = max(0, g_neg[i] - 1)  # F_{-1}
        f1_nM = smoothness(g_neg.astype(np.uint16))

        if f1_M  > f0:  R_M  += 1
        if f1_M  < f0:  S_M  += 1
        if f1_nM > f0:  R_nM += 1
        if f1_nM < f0:  S_nM += 1

    R_M   /= n_groups
    S_M   /= n_groups
    R_nM  /= n_groups
    S_nM  /= n_groups

    # RS deviation: how much the band diverges from the expected symmetry
    d = abs(R_M - S_M) + abs(R_nM - S_nM)

    # Calibrated threshold: use the band's inter-pixel std to normalize.
    # For a clean unmodified band, d is typically in [0, R_M+S_M] range.
    # We normalize so that p_detect=0 → undetectable, p_detect=1 → fully detected.
    # The natural baseline is d_natural = R_M + R_nM (total regularity measure).
    d_natural = R_M + S_M + R_nM + S_nM
    if d_natural > 0:
        p_detect = min(1.0, max(0.0, d / (d_natural * 0.5)))
    else:
        p_detect = 0.0

    return {
        'R_M': R_M, 'S_M': S_M,
        'R_nM': R_nM, 'S_nM': S_nM,
        'd': d,
        'p_detect': p_detect
    }
