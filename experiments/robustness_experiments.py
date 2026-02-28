import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

from adaptive_embedding.lsb_matching import embed_lsb_matching, extract_lsb_matching
from fingerprint.stable_hash import generate_fingerprint_key
from crypto.compression import compress_payload, decompress_payload
from crypto.encryption import encrypt_payload, decrypt_payload, payload_to_bitstream, bitstream_to_payload

def run_robustness_analysis(cube: np.ndarray, embed_band_idx: int, key_band_idx: int, output_dir: str):
    """
    Experiment 3: Validation of key fingerprint robustness under gaussian noise.
    Demonstrates the limits of MSB-based hashing.
    """
    os.makedirs(output_dir, exist_ok=True)
    print("\n--- Running Experiment 3: Robustness Analysis ---")
    
    sigma_values = [0.0, 0.5, 1.0, 2.0, 5.0]
    success_rates = []
    
    cover_band = cube[:,:,embed_band_idx].copy()
    original_key = generate_fingerprint_key(cube, key_band_idx)
    
    message = "This is a secret payload testing robustness recovery!"
    comp = compress_payload(message)
    enc = encrypt_payload(comp, original_key)
    bits = payload_to_bitstream(enc)
    
    stego_band = embed_lsb_matching(cover_band, bits, original_key)
    stego_cube = cube.copy()
    stego_cube[:,:,embed_band_idx] = stego_band
    
    for sigma in sigma_values:
        if sigma > 0:
            noise = np.random.normal(0, sigma, stego_cube.shape)
            noisy_stego = np.clip(stego_cube.astype(np.float32) + noise, 0, 65535).astype(np.uint16)
        else:
            noisy_stego = stego_cube.copy()
            
        try:
            # Try to regenerate key from degraded image
            recovered_key = generate_fingerprint_key(noisy_stego, key_band_idx)
            
            if recovered_key != original_key:
                print(f"Sigma {sigma}: Key regeneration failed (Avalanche effect!).")
                success_rates.append(0.0)
                continue
                
            # If key matches, attempt extract
            extracted_bits = extract_lsb_matching(noisy_stego[:,:,embed_band_idx], len(bits), recovered_key)
            extracted_enc = bitstream_to_payload(extracted_bits)
            extracted_comp = decrypt_payload(extracted_enc, recovered_key)
            recovered_msg = decompress_payload(extracted_comp)
            
            if recovered_msg == message:
                print(f"Sigma {sigma}: Full payload recovery SUCCESS.")
                success_rates.append(1.0)
            else:
                print(f"Sigma {sigma}: BER too high or extraction corrupt.")
                success_rates.append(0.0)
        except Exception as e:
            print(f"Sigma {sigma}: Exception during extraction ({e})")
            success_rates.append(0.0)
            
    # Plot
    plt.figure(figsize=(8, 5))
    plt.bar([str(s) for s in sigma_values], success_rates, color=['green', 'orange', 'red', 'darkred', 'black'])
    plt.title('Extraction Success Rate under Gaussian Noise')
    plt.xlabel('Noise Sigma (Std Dev)')
    plt.ylabel('Success Rate')
    plt.ylim(0, 1.1)
    
    out_png = os.path.join(output_dir, 'robustness_plot.png')
    plt.savefig(out_png, dpi=300)
    print(f"Saved robustness plot to: {out_png}")
