"""
Downloads the real Indian Pines hyperspectral dataset from
the University of Pavia mirror (original Purdue source).

Indian Pines corrected:
  - 145x145 spatial, 200 spectral bands (16 water-absorption bands removed = 200 bands)
  - Actually the full version has 220 bands, corrected has 200

We'll download the .mat file, extract the cube, and save it as a numpy .npy
that the pipeline can work with directly.
"""
import os
import urllib.request
import scipy.io
import numpy as np

DATA_DIR = "data/indian_pines"

# Primary download URL (University of Pavia / EHU mirror)
URLS = [
    "http://www.ehu.eus/ccwintco/uploads/2/22/Indian_pines_corrected.mat",
    "https://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines.mat",
]

os.makedirs(DATA_DIR, exist_ok=True)
mat_path = os.path.join(DATA_DIR, "indian_pines.mat")

# Try to download
downloaded = False
for url in URLS:
    try:
        print(f"Trying to download from: {url}")
        urllib.request.urlretrieve(url, mat_path)
        print(f"Downloaded successfully to {mat_path}")
        downloaded = True
        break
    except Exception as e:
        print(f"  Failed: {e}")

if not downloaded:
    print("\nERROR: Could not download the dataset. Please manually download from:")
    print("  https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes")
    print("  Filename: Indian_pines_corrected.mat")
    print(f"  Place it at: {os.path.abspath(mat_path)}")
    exit(1)

# Load the .mat file
print("Loading .mat file...")
mat = scipy.io.loadmat(mat_path)

# Find the cube key (varies by file version)
cube_key = None
for key in mat.keys():
    if not key.startswith('_'):
        arr = mat[key]
        if isinstance(arr, np.ndarray) and arr.ndim == 3:
            cube_key = key
            print(f"Found cube under key: '{key}', shape: {arr.shape}")
            break

if cube_key is None:
    print("Available keys:", [k for k in mat.keys() if not k.startswith('_')])
    raise ValueError("Could not find 3D array in .mat file. Keys listed above.")

cube = mat[cube_key]  # shape (H, W, B) or (B, H, W)

# Ensure (H, W, B) orientation
if cube.shape[0] < cube.shape[2]:
    cube = np.transpose(cube, (1, 2, 0))
    print(f"Transposed to (H, W, B): {cube.shape}")

print(f"Cube shape: {cube.shape}, dtype: {cube.dtype}, min: {cube.min()}, max: {cube.max()}")

# Normalize to uint16 for consistency with the rest of the pipeline
cube_f = cube.astype(np.float32)
cube_min = cube_f.min()
cube_max = cube_f.max()
cube_norm = ((cube_f - cube_min) / (cube_max - cube_min) * 65535).astype(np.uint16)

# Save as .npy for loading
npy_path = os.path.join(DATA_DIR, "indian_pines_real.npy")
np.save(npy_path, cube_norm)
print(f"Saved as numpy array to: {npy_path}")
print(f"Shape: {cube_norm.shape}, dtype: {cube_norm.dtype}")
print("\nDataset ready! You can now run:")
print("  python main.py --mode experiment --all --use-real")
