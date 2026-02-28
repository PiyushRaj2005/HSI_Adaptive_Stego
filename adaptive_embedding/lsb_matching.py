import numpy as np
import hashlib

def embed_lsb_matching(band: np.ndarray, bitstream: str, key: bytes) -> np.ndarray:
    """
    Embed bitstream into band using LSB Matching.
    Pixel positions selected via PRNG seeded with key hash.
    band: (H, W) uint16 array
    bitstream: binary string of bits to embed
    key: Fernet key bytes (used as PRNG seed)
    """
    seed_int = int.from_bytes(hashlib.sha256(key).digest()[:4], 'big')
    rng = np.random.default_rng(seed_int)

    band_flat = band.ravel().copy().astype(np.int32)  # avoid overflow
    N = len(band_flat)
    n_bits = len(bitstream)
    assert n_bits <= N, 'Payload exceeds band capacity'

    # PRNG-selected pixel positions (no replacement)
    # Shuffle full array to guarantee sequence prefix determinism regardless of sample size
    positions = np.arange(N)
    rng.shuffle(positions)
    positions = positions[:n_bits]

    for i, pos in enumerate(positions):
        m_bit = int(bitstream[i])
        p = band_flat[pos]
        if (p % 2) == m_bit:
            pass                                # no modification needed
        else:
            # Randomly +1 or -1
            delta = rng.choice([-1, 1])
            # Boundary handling
            if p + delta < 0:      delta = 1
            if p + delta > 65535:  delta = -1
            band_flat[pos] = p + delta

    return band_flat.reshape(band.shape).astype(np.uint16)

def extract_lsb_matching(stego_band: np.ndarray, n_bits: int, key: bytes) -> str:
    seed_int = int.from_bytes(hashlib.sha256(key).digest()[:4], 'big')
    rng = np.random.default_rng(seed_int)

    band_flat = stego_band.ravel()
    N = len(band_flat)
    # Shuffle full array to guarantee sequence determinism
    positions = np.arange(N)
    rng.shuffle(positions)
    positions = positions[:n_bits]

    bits = ''.join(str(int(band_flat[pos]) % 2) for pos in positions)
    return bits
