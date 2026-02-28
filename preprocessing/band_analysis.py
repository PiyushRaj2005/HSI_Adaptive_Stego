import numpy as np

# ============================================================
# SPECTRAL EXCLUSION MASKS (Indian Pines corrected, 200 bands)
# ============================================================
# Even in the "corrected" dataset (water-absorption bands removed),
# the edge bands (0-3 and 195-199) carry high-noise / low-signal content
# due to sensor warm-up effects and atmospheric artefacts at spectral margins.
# These bands should NEVER be used for embedding.
NOISY_EDGE_BANDS = set(range(0, 4)) | set(range(195, 200))

def compute_band_variance(cube):
    """Per-band variance across spatial pixels. Shape: (B,)"""
    H, W, B = cube.shape
    return np.var(cube.reshape(H * W, B), axis=0)

def compute_band_entropy(cube):
    """Per-band Shannon entropy (bits) using 256-bin histogram. Shape: (B,)"""
    H, W, B = cube.shape
    entropies = np.zeros(B)
    for b in range(B):
        band_flat = cube[:, :, b].ravel()
        hist, _ = np.histogram(band_flat, bins=256, range=(0, 65535), density=True)
        hist = hist[hist > 0]
        entropies[b] = -np.sum(hist * np.log2(hist))
    return entropies

def compute_local_activity_measure(cube):
    """
    Local Activity Measure (LAM): mean spatial gradient magnitude per band.
    High LAM = rich spatial texture = good 'camouflage' for LSB modifications.
    Uses Sobel-like approximation for efficiency.
    Shape: (B,)
    """
    H, W, B = cube.shape
    lam = np.zeros(B)
    for b in range(B):
        band = cube[:, :, b].astype(np.float32)
        # Compute horizontal and vertical finite differences (fast Sobel proxy)
        gx = np.abs(np.diff(band, axis=1))   # (H, W-1)
        gy = np.abs(np.diff(band, axis=0))   # (H-1, W)
        lam[b] = (gx.mean() + gy.mean()) / 2.0
    return lam

def compute_avg_inter_band_correlation(cube):
    """
    Per-band average absolute Pearson correlation with all other bands.
    Lower correlation = more statistically independent = less detectable path.
    Shape: (B,)
    """
    H, W, B = cube.shape
    flat = cube.reshape(H * W, B)  # (N, B)
    # Cast to float32 for memory efficiency
    corr_matrix = np.corrcoef(flat.T.astype(np.float32))   # (B, B)
    avg_corr = np.zeros(B)
    for b in range(B):
        others = np.delete(corr_matrix[b], b)
        avg_corr[b] = np.mean(np.abs(others))
    return avg_corr

def score_bands(cube, alpha=0.3, beta=0.3, delta=0.2, gamma=0.2,
                noisy_bands=None):
    """
    Compute SASH-S band usability scores using four physically-motivated criteria:

        score = α·norm(variance)     [high variance → more hiding capacity]
              + β·norm(entropy)      [high entropy → harder to statistically detect]
              + δ·norm(LAM)          [rich texture → modifications blend in]
              - γ·norm(avg_corr)     [low inter-band correlation → less anomaly propagation]

    Bands in `noisy_bands` are forced to score = -1 (never selected).

    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B), dtype uint16
    alpha, beta, delta, gamma : float
        Weighting coefficients (must sum to 1.0 ideally)
    noisy_bands : set | None
        Band indices to exclude (set to -1 score). Defaults to NOISY_EDGE_BANDS.

    Returns
    -------
    scores : np.ndarray, shape (B,)
        Raw score per band.
    ranked_bands : np.ndarray
        Band indices sorted by descending score (best first).
    """
    if noisy_bands is None:
        noisy_bands = NOISY_EDGE_BANDS

    B = cube.shape[2]

    print("  Computing per-band variance...")
    variances = compute_band_variance(cube)

    print("  Computing per-band Shannon entropy...")
    entropies = compute_band_entropy(cube)

    print("  Computing Local Activity Measure (LAM)...")
    lam = compute_local_activity_measure(cube)

    print("  Computing inter-band correlation...")
    avg_corr = compute_avg_inter_band_correlation(cube)

    def normalize(x):
        rng = x.max() - x.min()
        return (x - x.min()) / (rng + 1e-12)

    scores = (alpha * normalize(variances)
            + beta  * normalize(entropies)
            + delta * normalize(lam)
            - gamma * normalize(avg_corr))

    # Force noisy/excluded bands to minimum so they are never selected
    for b_idx in noisy_bands:
        if 0 <= b_idx < B:
            scores[b_idx] = -1.0

    ranked = np.argsort(scores)[::-1]  # descending
    return scores, ranked
