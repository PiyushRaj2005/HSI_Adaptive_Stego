import zlib

def compress_payload(plaintext: str) -> bytes:
    raw_bytes = plaintext.encode('utf-8')
    compressed = zlib.compress(raw_bytes, level=9)  # max compression
    ratio = len(raw_bytes) / len(compressed)
    print(f'Compression ratio: {ratio:.2f}x  '
          f'({len(raw_bytes)} -> {len(compressed)} bytes)')
    return compressed

def decompress_payload(compressed: bytes) -> str:
    return zlib.decompress(compressed).decode('utf-8')
