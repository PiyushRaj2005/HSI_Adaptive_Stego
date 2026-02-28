import argparse
import os
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from preprocessing.load_hsi import load_hsi
from preprocessing.band_analysis import score_bands
from experiments.payload_vs_psnr import run_payload_vs_psnr
from experiments.detection_analysis import run_detection_analysis
from experiments.robustness_experiments import run_robustness_analysis

def create_dummy_data(data_dir: str):
    """
    Generates an empty Indian Pines array file to run scripts safely. 
    Normally users download the multi-hundred MB ENVI files themselves.
    """
    hdr_path = os.path.join(data_dir, 'indian_pines', 'indian_pines.hdr')
    os.makedirs(os.path.dirname(hdr_path), exist_ok=True)
    
    # Write dummy header
    if not os.path.exists(hdr_path):
        with open(hdr_path, 'w') as f:
            f.write("ENVI\n")
            f.write("samples = 145\n")
            f.write("lines   = 145\n")
            f.write("bands   = 200\n")
            f.write("header offset = 0\n")
            f.write("file type = ENVI Standard\n")
            f.write("data type = 12\n") # uint16
            f.write("interleave = bsq\n")
            f.write("byte order = 0\n")
    
    # Write dummy raw data with synthetic variance
    raw_path = os.path.join(data_dir, 'indian_pines', 'indian_pines.raw')
    if not os.path.exists(raw_path):
        print("Generating synthetic test cube (145x145x200 uint16) since original dataset is missing...")
        cube = np.random.randint(0, 50000, size=(145, 145, 200), dtype=np.uint16)
        # Give band 50 artificially high variance to test the selector
        cube[:,:,50] = np.random.randint(10000, 60000, size=(145,145))
        # Write BSQ format
        # spectral library expect band sequential format when saving 
        with open(raw_path, 'wb') as f:
            for b in range(200):
                f.write(cube[:,:,b].tobytes())

def main():
    parser = argparse.ArgumentParser(description="SASH-S Pipeline Runner")
    parser.add_argument('--mode', choices=['embed', 'extract', 'evaluate', 'experiment'], help="Operation mode")
    parser.add_argument('--hdr', help="Path to .hdr ENVI file")
    parser.add_argument('--raw', help="Path to .raw ENVI file")
    parser.add_argument('--all', action='store_true', help="Run all experiments (Mode: experiment)")
    parser.add_argument('--payload', help="Secret text message to embed (Mode: embed)")
    parser.add_argument('--stego', help="Path to stego numpy array (Mode: extract/evaluate)")
    parser.add_argument('--output', default='outputs', help="Output directory")
    parser.add_argument('--use-real', action='store_true', dest='use_real',
                        help="Use the real Indian Pines dataset instead of synthetic data")
    args = parser.parse_args()
    
    # If output is a file path ending in .npy, only create its parent directory
    if args.output.endswith('.npy'):
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    else:
        os.makedirs(args.output, exist_ok=True)
    
    if not args.hdr or not args.raw:
        real_npy = 'data/indian_pines/indian_pines_real.npy'
        if args.use_real and os.path.exists(real_npy):
            print("INFO: Loading real Indian Pines dataset from .npy file...")
            cube = np.load(real_npy)
            print(f"Loaded real cube: {cube.shape}, dtype: {cube.dtype}")
        else:
            if args.use_real:
                print("WARNING: Real dataset not found. Run 'python download_dataset.py' first.")
                print("         Falling back to synthetic data.")
            else:
                print("INFO: No dataset provided. Generating synthetic test data for demonstration.")
            create_dummy_data('data')
            args.hdr = 'data/indian_pines/indian_pines.hdr'
            args.raw = 'data/indian_pines/indian_pines.raw'

    if not hasattr(args, 'cube_loaded') and (args.hdr and args.raw):
        # Load HSI from ENVI
        print("Loading HSI Cube...")
        cube = load_hsi(args.hdr, args.raw)
        print(f"Loaded cube: {cube.shape}, dtype: {cube.dtype}")
    

    # Band Selection
    print("Scoring bands...")
    scores, ranked_bands = score_bands(cube)
    
    best_band = ranked_bands[0]
    embed_band_idx = int(best_band)
    key_band_idx = int(ranked_bands[1]) if len(ranked_bands) > 1 else int(best_band)
    
    print(f"Selected Band {best_band} for embedding with score {scores[best_band]:.3f}")
    
    if args.mode == 'experiment' and args.all:
        # Plot Score Map
        plt.figure(figsize=(10,4))
        plt.bar(range(len(scores)), scores, color='purple')
        plt.title("Spectral Band Usability Scores")
        plt.xlabel("Band Index")
        plt.ylabel("SASH-S Score")
        plt.savefig(os.path.join(args.output, 'band_score_heatmap.png'))
        
        run_payload_vs_psnr(cube, embed_band_idx, key_band_idx, args.output)
        run_detection_analysis(cube, embed_band_idx, key_band_idx, args.output)
        run_robustness_analysis(cube, embed_band_idx, key_band_idx, args.output)
        print("\nAll experiments completed. Check the outputs folder.")
        
        # Optional: Save a difference map for the report
        dummy_bits = '1010' * 1000
        from adaptive_embedding.lsb_matching import embed_lsb_matching
        from fingerprint.stable_hash import generate_fingerprint_key
        k = generate_fingerprint_key(cube, key_band_idx)
        stego_b = embed_lsb_matching(cube[:,:,embed_band_idx].copy(), dummy_bits, k)
        diff = np.abs(cube[:,:,embed_band_idx].astype(np.int32) - stego_b.astype(np.int32))
        plt.figure(figsize=(6,6))
        plt.imshow(diff, cmap='hot', vmin=0, vmax=2)
        plt.title("Amplified Difference Map")
        plt.colorbar()
        plt.savefig(os.path.join(args.output, 'difference_map.png'))
    elif args.mode == 'embed':
        if not args.payload:
            print("ERROR: Please provide a --payload string to embed.")
            return
            
        from adaptive_embedding.lsb_matching import embed_lsb_matching
        from fingerprint.stable_hash import generate_fingerprint_key
        from crypto.compression import compress_payload
        from crypto.encryption import encrypt_payload, payload_to_bitstream
        
        print(f"Generating fingerprint key from band {key_band_idx}...")
        key = generate_fingerprint_key(cube, key_band_idx)
        
        print("Compressing and encrypting payload...")
        comp = compress_payload(args.payload)
        enc = encrypt_payload(comp, key)
        bits = payload_to_bitstream(enc)
        
        # Prepend 32-bit length header so the extractor knows exactly how many bits to read
        header_bits = format(len(bits), '032b')
        full_bits = header_bits + bits
        
        print(f"Embedding {len(bits)} data bits (+ 32 header bits) into band {embed_band_idx}...")
        stego_band = embed_lsb_matching(cube[:,:,embed_band_idx].copy(), full_bits, key)
        
        stego_cube = cube.copy()
        stego_cube[:,:,embed_band_idx] = stego_band
        
        out_path = args.output if args.output.endswith('.npy') else os.path.join(args.output, 'stego_output.npy')
        np.save(out_path, stego_cube)
        print(f"SUCCESS: Stego object saved to {out_path}")
        
    elif args.mode == 'extract':
        if not args.stego:
            print("ERROR: Please provide the stego object path via --stego")
            return
            
        from adaptive_embedding.lsb_matching import extract_lsb_matching
        from fingerprint.stable_hash import generate_fingerprint_key
        from crypto.compression import decompress_payload
        from crypto.encryption import decrypt_payload, bitstream_to_payload
        
        print(f"Loading stego object from {args.stego}...")
        stego_cube = np.load(args.stego)
        
        print(f"Regenerating fingerprint key from band {key_band_idx}...")
        key = generate_fingerprint_key(stego_cube, key_band_idx)
        
        print(f"Reading bitstream length header from band {embed_band_idx}...")
        header_bits = extract_lsb_matching(stego_cube[:,:,embed_band_idx], 32, key)
        payload_len = int(header_bits, 2)
        print(f"Detected payload length: {payload_len} bits.")
        
        try:
            total_bits = 32 + payload_len
            full_bits = extract_lsb_matching(stego_cube[:,:,embed_band_idx], total_bits, key)
            bits = full_bits[32:] # Strip length header
            
            enc_payload = bitstream_to_payload(bits)
            
            print("Decrypting and decompressing...")
            dec = decrypt_payload(enc_payload, key)
            msg = decompress_payload(dec)
            print("-" * 50)
            print(f"RECOVERED SECRET PAYLOAD:\n{msg}")
            print("-" * 50)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"\nFailed to extract or decrypt payload: {e}")
            print("This usually means the wrong image/key was used, or the stego object was corrupted.")

    else:
        print("Please specify --mode experiment --all to run the paper replication steps.")

if __name__ == '__main__':
    main()
