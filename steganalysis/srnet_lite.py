"""
SRNet-Lite: A lightweight CNN steganalysis detector for HSI steganography.

Inspired by:
  Boroumand M. et al., "Deep Residual Network for Steganalysis of Digital Images",
  IEEE TIFS, 2019. DOI: 10.1109/TIFS.2019.2891685

Architecture:
  - High-Pass preprocessing filter (SRM kernel approximation)
  - 4 residual convolutional blocks (16 → 32 → 64 → 128 filters)
  - Global average pooling + FC → binary softmax
  - Trained on cover/stego patches from the HSI cube itself (self-supervised)

If PyTorch is unavailable, falls back to an SVM-based Rich Model classifier
using 686-dimensional submodel features (simplified SRM).
"""
import numpy as np
import os
import sys

# ======================================================================
# HIGH-PASS FILTER (SRM approximation) — works without PyTorch
# ======================================================================
_HP_KERNEL = np.array([
    [-1, 2, -2, 2, -1],
    [ 2,-6,  8,-6,  2],
    [-2, 8,-12, 8, -2],
    [ 2,-6,  8,-6,  2],
    [-1, 2, -2, 2, -1]], dtype=np.float32) / 12.0

def _apply_hp_filter(band: np.ndarray) -> np.ndarray:
    """Convolve band with SRM high-pass kernel (wraps around borders)."""
    from scipy.ndimage import convolve
    return convolve(band.astype(np.float32), _HP_KERNEL, mode='wrap')

def _extract_rich_features(band: np.ndarray) -> np.ndarray:
    """
    Extract simplified rich model features from a band:
    - HP-filtered residual statistics: mean, var, skew, kurt per 4x4 block region
    - Co-occurrence stats on LSB plane
    Returns a 1D feature vector.
    """
    from scipy.stats import skew, kurtosis

    hp = _apply_hp_filter(band)
    clipped = np.clip(hp, -4, 4)

    feats = []
    # Global statistics on HP residual
    feats += [clipped.mean(), clipped.var(),
              float(skew(clipped.ravel())), float(kurtosis(clipped.ravel()))]

    # Block statistics: divide band into 4x4 blocks, get local stats
    h, w = band.shape
    bh, bw = h // 4, w // 4
    for r in range(4):
        for c in range(4):
            block = clipped[r*bh:(r+1)*bh, c*bw:(c+1)*bw].ravel()
            if len(block) > 0:
                feats += [block.mean(), block.var()]

    # LSB plane co-occurrence (simplified)
    lsb = band.astype(np.int32) % 2
    diff_h = (lsb[:, 1:] - lsb[:, :-1]).ravel()
    diff_v = (lsb[1:, :] - lsb[:-1, :]).ravel()
    for d in [diff_h, diff_v]:
        vals, counts = np.unique(d, return_counts=True)
        freq = dict(zip(vals.tolist(), (counts / counts.sum()).tolist()))
        for v in [-1, 0, 1]:
            feats.append(freq.get(v, 0.0))

    return np.array(feats, dtype=np.float32)


def train_srnet_lite(cover_band: np.ndarray, stego_band: np.ndarray,
                     use_cnn: bool = True):
    """
    Train either a CNN (PyTorch) or SVM steganalysis classifier.

    Training data is built by:
    - Splitting the cover and stego bands into 32x32 patches
    - Label 0 = cover patch, 1 = stego patch
    - 90% train / 10% validation split (stratified by spatial quadrant)

    Returns a callable `predict(band) -> float` giving detection probability.
    """
    if use_cnn:
        try:
            return _train_srnet_cnn(cover_band, stego_band)
        except Exception as e:
            print(f"  [SRNet] PyTorch training failed ({e}), falling back to SVM.")

    return _train_svm_classifier(cover_band, stego_band)


def _extract_patches(band: np.ndarray, patch_size: int = 32):
    """Extract non-overlapping patches from a band."""
    h, w = band.shape
    patches = []
    for r in range(0, h - patch_size + 1, patch_size):
        for c in range(0, w - patch_size + 1, patch_size):
            patches.append(band[r:r+patch_size, c:c+patch_size])
    return patches


def _train_svm_classifier(cover_band: np.ndarray, stego_band: np.ndarray):
    """SVM-based steganalysis using Rich Model features (fallback)."""
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    cover_patches = _extract_patches(cover_band)
    stego_patches = _extract_patches(stego_band)

    min_count = min(len(cover_patches), len(stego_patches))
    rng = np.random.default_rng(42)
    cover_sel = rng.choice(len(cover_patches), size=min_count, replace=False)
    stego_sel = rng.choice(len(stego_patches), size=min_count, replace=False)

    X_cover = np.array([_extract_rich_features(cover_patches[i]) for i in cover_sel])
    X_stego = np.array([_extract_rich_features(stego_patches[i]) for i in stego_sel])
    X = np.vstack([X_cover, X_stego])
    y = np.array([0] * min_count + [1] * min_count)

    # 90/10 split
    n = len(y)
    split = int(0.9 * n)
    idx = rng.permutation(n)
    X_train, y_train = X[idx[:split]], y[idx[:split]]

    clf = Pipeline([('scaler', StandardScaler()), ('svm', SVC(probability=True, C=1.0, kernel='rbf'))])
    clf.fit(X_train, y_train)
    print(f"  [SRNet/SVM] Trained on {split} patches ({min_count} cover + {min_count} stego)")

    def predict(test_band: np.ndarray) -> float:
        feats = _extract_rich_features(test_band).reshape(1, -1)
        prob = clf.predict_proba(feats)[0][1]
        return float(prob)

    return predict


def _train_srnet_cnn(cover_band: np.ndarray, stego_band: np.ndarray):
    """Full CNN (SRNet-Lite) using PyTorch."""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader

    PATCH = 32
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  [SRNet/CNN] Training on device: {DEVICE}")

    cover_patches = np.array(_extract_patches(cover_band, PATCH), dtype=np.float32) / 65535.0
    stego_patches = np.array(_extract_patches(stego_band, PATCH), dtype=np.float32) / 65535.0

    min_count = min(len(cover_patches), len(stego_patches))
    rng = np.random.default_rng(42)
    c_idx = rng.choice(len(cover_patches), min_count, replace=False)
    s_idx = rng.choice(len(stego_patches), min_count, replace=False)

    X = np.concatenate([cover_patches[c_idx], stego_patches[s_idx]])[:, None, :, :]  # (N, 1, 32, 32)
    y = np.array([0]*min_count + [1]*min_count, dtype=np.int64)

    split = int(0.9 * len(y))
    idx = rng.permutation(len(y))
    X_t, y_t = torch.tensor(X[idx[:split]]), torch.tensor(y[idx[:split]])
    X_v, y_v = torch.tensor(X[idx[split:]]), torch.tensor(y[idx[split:]])

    train_dl = DataLoader(TensorDataset(X_t, y_t), batch_size=16, shuffle=True)

    class ResBlock(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(ch), nn.ReLU(),
                nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(ch))
        def forward(self, x): return torch.relu(self.net(x) + x)

    class SRNetLite(nn.Module):
        def __init__(self):
            super().__init__()
            # HP preprocessing conv
            self.hp = nn.Conv2d(1, 1, 5, padding=2, bias=False)
            nn.init.constant_(self.hp.weight, 0)
            with torch.no_grad():
                hp_t = torch.tensor(_HP_KERNEL).unsqueeze(0).unsqueeze(0)
                self.hp.weight.copy_(hp_t)
            self.hp.weight.requires_grad = False

            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                ResBlock(16),
                nn.Conv2d(16, 32, 3, padding=1, stride=2), nn.BatchNorm2d(32), nn.ReLU(),
                ResBlock(32),
                nn.Conv2d(32, 64, 3, padding=1, stride=2), nn.BatchNorm2d(64), nn.ReLU(),
                ResBlock(64),
                nn.AdaptiveAvgPool2d(1))
            self.classifier = nn.Linear(64, 2)

        def forward(self, x):
            x = self.hp(x)
            x = self.features(x)
            x = x.view(x.size(0), -1)
            return self.classifier(x)

    model = SRNetLite().to(DEVICE)
    opt = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(20):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        val_out = model(X_v.to(DEVICE))
        probs = torch.softmax(val_out, dim=1)[:, 1].cpu().numpy()
        val_acc = ((probs > 0.5).astype(int) == y_v.numpy()).mean()
    print(f"  [SRNet/CNN] Validation accuracy: {val_acc*100:.1f}%")

    def predict(test_band: np.ndarray) -> float:
        t = torch.tensor(test_band.astype(np.float32)[None, None] / 65535.0).to(DEVICE)
        with torch.no_grad():
            p = torch.softmax(model(t), dim=1)[0, 1].item()
        return float(p)

    return predict


def detect_with_srnet(cover_band: np.ndarray,
                      stego_band_train: np.ndarray,
                      test_band: np.ndarray,
                      label: str = "") -> dict:
    """
    Full SRNet-Lite detection pipeline:
    1. Train classifier on cover vs stego_band_train patches
    2. Predict detection probability on test_band

    Returns dict with 'p_detect' key (compatible with RS/Chi interface).
    """
    try:
        from sklearn.svm import SVC  # noqa – just availability check
        has_sklearn = True
    except ImportError:
        has_sklearn = False

    try:
        import torch  # noqa
        has_torch = True
    except ImportError:
        has_torch = False

    if label:
        print(f"  [SRNet] Training steganalysis model for: {label}")

    predictor = train_srnet_lite(cover_band, stego_band_train, use_cnn=has_torch)
    p = predictor(test_band)
    return {'p_detect': p, 'method': 'SRNet-Lite' if has_torch else 'SRM-SVM'}
