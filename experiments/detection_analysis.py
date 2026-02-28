import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path
import pandas as pd

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

from steganalysis.rs_analysis import rs_analysis
from steganalysis.chi_square import chi_square_attack
from steganalysis.srnet_lite import detect_with_srnet
from adaptive_embedding.lsb_matching import embed_lsb_matching
from fingerprint.stable_hash import generate_fingerprint_key
from experiments.payload_vs_psnr import naive_lsb_embed


def run_detection_analysis(cube: np.ndarray, embed_band_idx: int,
                           key_band_idx: int, output_dir: str):
    """
    Experiment 2: Detection Probability vs Payload Rate.

    Three steganalysis methods are evaluated:
      1. RS Analysis       (Fridrich et al., 2001)
      2. Chi-Square Attack (Westfeld & Pfitzmann, 1999)
      3. SRNet-Lite CNN    (Boroumand et al., 2019) — modern deep-learning detector

    Two embedding strategies are compared:
      - B1 (Naive sequential LSB substitution)
      - SASH-S (LSB Matching with fingerprint-keyed PRNG)

    Results are saved as a PNG plot and a CSV summary with AUC values.
    """
    os.makedirs(output_dir, exist_ok=True)
    print("\n--- Running Experiment 2: Detection Analysis (RS + Chi + CNN) ---")

    payload_rates = np.linspace(0.01, 0.5, 10)
    methods = ['B1 (Naive LSB)', 'SASH-S']

    results = {m: {'RS': [], 'Chi': [], 'CNN': []} for m in methods}
    cover_band = cube[:, :, embed_band_idx].copy()
    N = cover_band.size
    key = generate_fingerprint_key(cube, key_band_idx)

    # Pre-train CNN classifiers at the reference payload rate (0.3 bpp)
    # to keep experiment runtime manageable.
    ref_n_bits = int(0.3 * N)
    rng_ref = np.random.default_rng(99)
    ref_bits = ''.join(map(str, rng_ref.integers(0, 2, ref_n_bits).tolist()))

    print("  Pre-training SRNet-Lite for B1 (Naive LSB)...")
    b1_ref_stego = naive_lsb_embed(cover_band, ref_bits)
    cnn_b1 = detect_with_srnet(cover_band, b1_ref_stego, cover_band, label='B1')

    print("  Pre-training SRNet-Lite for SASH-S...")
    sash_ref_stego = embed_lsb_matching(cover_band, ref_bits, key)
    cnn_sash = detect_with_srnet(cover_band, sash_ref_stego, cover_band, label='SASH-S')

    # Extract predictor callables from training results
    # detect_with_srnet returns dict; we retrain lightly for each rate point using the same model
    # To avoid re-training 10x, we use the trained models as fixed predictors.
    from steganalysis.srnet_lite import train_srnet_lite
    try:
        import torch
        use_cnn = True
    except ImportError:
        use_cnn = False

    print("  Training fixed CNN predictors...")
    b1_predictor = train_srnet_lite(cover_band, b1_ref_stego, use_cnn=use_cnn)
    sash_predictor = train_srnet_lite(cover_band, sash_ref_stego, use_cnn=use_cnn)

    for rate in payload_rates:
        n_bits = int(rate * N)
        rng = np.random.default_rng(42)
        bits = ''.join(map(str, rng.integers(0, 2, n_bits).tolist()))

        print(f"  Evaluating rate={rate:.2f} (bits={n_bits})")

        for method in methods:
            if method == 'B1 (Naive LSB)':
                stego = naive_lsb_embed(cover_band, bits)
                predictor = b1_predictor
            else:
                stego = embed_lsb_matching(cover_band, bits, key)
                predictor = sash_predictor

            rs  = rs_analysis(stego)
            chi = chi_square_attack(stego)
            cnn_p = predictor(stego)

            results[method]['RS'].append(rs['p_detect'])
            results[method]['Chi'].append(chi['p_value'])
            results[method]['CNN'].append(cnn_p)

    # ---- Plot ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    titles = ['RS Analysis (Fridrich 2001)',
              'Chi-Square Attack (Westfeld 1999)',
              'SRNet-Lite CNN (Boroumand 2019)']
    detector_keys = ['RS', 'Chi', 'CNN']
    styles = {'B1 (Naive LSB)': 'r--o', 'SASH-S': 'g-s'}

    for ax, dkey, title in zip(axes, detector_keys, titles):
        for method, style in styles.items():
            ax.plot(payload_rates, results[method][dkey], style,
                    label=method, linewidth=2, markersize=7)
        ax.axhline(0.15, color='k', linestyle=':', linewidth=1.2, label='Detection threshold')
        ax.axhline(0.5,  color='gray', linestyle='--', linewidth=0.8, alpha=0.5, label='Random chance')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Payload Rate (bpp)', fontsize=11)
        ax.set_ylabel('Detection Probability P_D', fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.set_ylim(-0.05, 1.1)

    fig.suptitle('Steganalysis Detection Probability vs Payload Rate', fontsize=14, fontweight='bold')
    plt.tight_layout()
    out_png = os.path.join(output_dir, 'detection_curve.png')
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"  Saved detection curve to: {out_png}")

    # ---- Compute AUC (area under detection curve) ----
    def auc(vals):
        """Trapezoidal AUC of detection probability vs payload rate."""
        # np.trapz was renamed to np.trapezoid in NumPy 2.0
        trapfn = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
        return float(trapfn(vals, payload_rates))

    df = pd.DataFrame({
        'Rate': payload_rates,
        'B1_RS':  results['B1 (Naive LSB)']['RS'],
        'B1_Chi': results['B1 (Naive LSB)']['Chi'],
        'B1_CNN': results['B1 (Naive LSB)']['CNN'],
        'SASH_RS':  results['SASH-S']['RS'],
        'SASH_Chi': results['SASH-S']['Chi'],
        'SASH_CNN': results['SASH-S']['CNN'],
    })
    out_csv = os.path.join(output_dir, 'steganalysis_table.csv')
    df.to_csv(out_csv, index=False)

    # Append AUC summary row
    auc_row = pd.DataFrame([{
        'Rate': 'AUC',
        'B1_RS':  auc(results['B1 (Naive LSB)']['RS']),
        'B1_Chi': auc(results['B1 (Naive LSB)']['Chi']),
        'B1_CNN': auc(results['B1 (Naive LSB)']['CNN']),
        'SASH_RS':  auc(results['SASH-S']['RS']),
        'SASH_Chi': auc(results['SASH-S']['Chi']),
        'SASH_CNN': auc(results['SASH-S']['CNN']),
    }])
    df_full = pd.concat([df, auc_row], ignore_index=True)
    df_full.to_csv(out_csv, index=False)
    print(f"  Saved results + AUC to: {out_csv}")

    return results
