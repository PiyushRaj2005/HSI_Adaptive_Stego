import numpy as np
import hashlib
import base64

def generate_fingerprint_key(cube, key_band_index):
    """
    Derive Fernet-compatible key from MSBs of selected band.
    Stable under LSB-only embedding modifications.
    """
    band = cube[:, :, key_band_index].copy()  # shape (H, W)
    # Clear LSB: for uint16, mask 0xFFFE preserves bits 15..1
    masked = (band & 0xFFFE).astype(np.uint16)
    byte_array = masked.tobytes()             # deterministic serialization
    sha256_hash = hashlib.sha256(byte_array).digest()  # 32 bytes
    # Fernet requires 32-byte URL-safe base64 key
    fernet_key = base64.urlsafe_b64encode(sha256_hash)  # 44 chars
    return fernet_key
