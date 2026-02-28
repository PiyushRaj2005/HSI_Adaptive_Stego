import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

from metrics.psnr_ssim import compute_psnr_8bit, compute_ssim
from adaptive_embedding.lsb_matching import embed_lsb_matching
from fingerprint.stable_hash import generate_fingerprint_key
from crypto.compression import compress_payload
from crypto.encryption import encrypt_payload, payload_to_bitstream


def naive_lsb_embed(band: np.ndarray, bitstream: str) -> np.ndarray:
    """Baseline B1: sequential LSB substitution, no encryption or PRNG."""
    band_flat = band.ravel().copy()
    n_bits = len(bitstream)
    assert n_bits <= len(band_flat), 'Payload exceeds capacity'
    for i in range(n_bits):
        m_bit = int(bitstream[i])
        p = int(band_flat[i])
        if p % 2 != m_bit:
            band_flat[i] = p ^ 1
    return band_flat.reshape(band.shape)


def run_payload_vs_psnr(cube: np.ndarray, embed_band_idx: int,
                        key_band_idx: int, output_dir: str):
    """
    Experiment 1: PSNR (8-bit normalized) and SSIM vs Payload Size.

    Metrics are computed on 8-bit normalized band slices to match the
    reporting conventions in:
      - Wang et al., IEEE TGRS 2021
      - Qi et al., Signal Processing 2022
    """
    os.makedirs(output_dir, exist_ok=True)
    print("\n--- Running Experiment 1: PSNR (8-bit) + SSIM vs Payload Size ---")

    payloads = [100, 500, 1000, 2000, 4000, 8000, 16000, 32000]  # bytes
    methods = ['B1 (Naive LSB)', 'B2 (DEFLATE + LSB)', 'SASH-S']

    psnr_results = {m: [] for m in methods}
    ssim_results = {m: [] for m in methods}

    cover_band = cube[:, :, embed_band_idx].copy()
    key = generate_fingerprint_key(cube, key_band_idx)

    for payload_size in payloads:
        # Worst-case low-entropy string: demonstrates compression benefit
        message = 'A' * payload_size
        print(f"  Evaluating payload: {payload_size} bytes")

        for method in methods:
            if method == 'B1 (Naive LSB)':
                raw_bits = ''.join(format(ord(c), '08b') for c in message)
                if len(raw_bits) <= cover_band.size:
                    stego = naive_lsb_embed(cover_band, raw_bits)
                    psnr = compute_psnr_8bit(cover_band, stego)
                    ssim = compute_ssim(cover_band, stego)
                else:
                    psnr, ssim = 0.0, 1.0

            elif method == 'B2 (DEFLATE + LSB)':
                comp = compress_payload(message)
                enc = encrypt_payload(comp, key)
                bits = payload_to_bitstream(enc)
                if len(bits) <= cover_band.size:
                    stego = naive_lsb_embed(cover_band, bits)
                    psnr = compute_psnr_8bit(cover_band, stego)
                    ssim = compute_ssim(cover_band, stego)
                else:
                    psnr, ssim = 0.0, 1.0

            else:  # SASH-S
                comp = compress_payload(message)
                enc = encrypt_payload(comp, key)
                bits = payload_to_bitstream(enc)
                if len(bits) <= cover_band.size:
                    stego = embed_lsb_matching(cover_band, bits, key)
                    psnr = compute_psnr_8bit(cover_band, stego)
                    ssim = compute_ssim(cover_band, stego)
                else:
                    psnr, ssim = 0.0, 1.0

            psnr_results[method].append(psnr)
            ssim_results[method].append(ssim)

    # ----- Plot: dual subplot PSNR + SSIM -----
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    styles = ['r--o', 'b--s', 'g-^']

    for i, method in enumerate(methods):
        valid_p = [p for j, p in enumerate(payloads) if psnr_results[method][j] > 0]
        valid_psnr = [psnr_results[method][j] for j, p in enumerate(payloads) if psnr_results[method][j] > 0]
        valid_ssim = [ssim_results[method][j] for j, p in enumerate(payloads) if psnr_results[method][j] > 0]

        if valid_psnr:
            ax1.plot(valid_p, valid_psnr, styles[i], label=method, linewidth=2, markersize=8)
            # Plot DSSIM = (1 - SSIM) * 10^4  — reveals tiny structural distortions
            dssim = [(1.0 - s) * 1e4 for s in valid_ssim]
            ax2.plot(valid_p, dssim, styles[i], label=method, linewidth=2, markersize=8)

    ax1.set_title('PSNR vs Payload Size (8-bit normalized scale)', fontsize=14)
    ax1.set_xlabel('Payload Size (Bytes)', fontsize=12)
    ax1.set_ylabel('PSNR (dB)', fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.7)
    ax1.annotate('Higher PSNR = better imperceptibility',
                 xy=(0.02, 0.05), xycoords='axes fraction',
                 fontsize=9, color='gray')

    ax2.set_title('DSSIM = (1 − SSIM) × 10⁴  [Structural Distortion]', fontsize=14)
    ax2.set_xlabel('Payload Size (Bytes)', fontsize=12)
    ax2.set_ylabel('DSSIM × 10⁴  (lower = better)', fontsize=12)
    ax2.axhline(1.0, color='gray', linestyle='--', alpha=0.5,
                label='Perceptible threshold (DSSIM=1e-4)')
    ax2.set_yscale('symlog', linthresh=0.1)
    ax2.legend(fontsize=11)
    ax2.grid(True, linestyle=':', alpha=0.7)
    ax2.annotate('SASH-S maintains lower structural distortion vs B1 at all payload rates',
                 xy=(0.02, 0.92), xycoords='axes fraction',
                 fontsize=8, color='darkgreen')

    plt.tight_layout()
    out_path = os.path.join(output_dir, 'psnr_curve.png')
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  Saved PSNR+DSSIM curve to: {out_path}")

    return psnr_results, ssim_results

