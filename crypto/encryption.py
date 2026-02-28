from cryptography.fernet import Fernet

def encrypt_payload(compressed_bytes: bytes, key: bytes) -> bytes:
    f = Fernet(key)
    return f.encrypt(compressed_bytes)   # auto-generates random IV

def decrypt_payload(ciphertext: bytes, key: bytes) -> bytes:
    f = Fernet(key)
    return f.decrypt(ciphertext)

def payload_to_bitstream(ciphertext: bytes) -> str:
    L = len(ciphertext)
    # 32-bit length header (big-endian)
    header = format(L, '032b')
    payload_bits = ''.join(format(byte, '08b') for byte in ciphertext)
    return header + payload_bits

def bitstream_to_payload(bits: str) -> bytes:
    L = int(bits[:32], 2)
    payload_bits = bits[32 : 32 + L*8]
    return bytes(int(payload_bits[i:i+8], 2)
                 for i in range(0, len(payload_bits), 8))
