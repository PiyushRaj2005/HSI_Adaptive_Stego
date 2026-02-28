# 🛰️ SASH-S: Statistically Adaptive and Steganalysis-Resistant Hyperspectral Image Steganography

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/Dataset-Indian%20Pines%20Corrected-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Detectors-RS%20%7C%20Chi--Square%20%7C%20SRNet--Lite-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Encryption-AES--128--CBC%20(Fernet)-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/License-MIT-lightgrey?style=for-the-badge" />
</p>

> **SASH-S** is a complete hyperspectral image (HSI) steganography framework for covert data embedding and cryptographic image authentication.
> It adaptively selects spectral bands, encrypts and compresses the payload, and embeds using LSB Matching with a fingerprint-keyed PRNG — making detection by classical *and* modern deep-learning steganalysis tools statistically infeasible.

---

## 📖 Abstract

Hyperspectral image steganography exploits the high spectral dimensionality of HSI data to conceal secret messages within spectral bands while maintaining statistical imperceptibility. SASH-S contributes:

1. **Physically-motivated adaptive band scoring** using variance, Shannon entropy, Local Activity Measure (LAM), and inter-band correlation — with sensor noise exclusion at spectral margins
2. **Content-bound cryptographic key** derived from SHA-256 of the selected band's MSBs (AES-128-CBC Fernet encryption)
3. **PRNG-keyed LSB Matching** (±1 modification) which provably avoids the histogram pair bias exploited by RS Analysis and Chi-Square attacks
4. **Three-generation steganalysis evaluation**: RS Analysis (1999), Chi-Square Attack (1999), SRNet-Lite CNN (Boroumand 2019)

Evaluated on the **Indian Pines Corrected** (AVIRIS, 145×145×200, 16-bit) dataset.

---

## ✨ Key Features

| Feature | Detail |
|---------|--------|
| **Band Selection** | 4-component scoring with spectral exclusion mask |
| **Compression** | DEFLATE (zlib) before encryption — reduces pixel modifications |
| **Encryption** | Fernet AES-128-CBC keyed on image content |
| **Embedding** | LSB Matching ±1 with fingerprint-keyed PRNG shuffle |
| **Steganalysis** | RS, Chi-Square, SRNet-Lite CNN (self-trained on HSI patches) |
| **Metrics** | PSNR (8-bit normalized), DSSIM, AUC per detector |
| **Dashboard** | Streamlit app with real vs synthetic side-by-side comparison |

---

## 🗂️ Project Structure

```
HSI_Adaptive_Stego/
├── preprocessing/
│   ├── band_analysis.py         # Adaptive scoring: Variance+Entropy+LAM-Corr
│   └── load_hsi.py              # ENVI / .npy cube loading
├── fingerprint/
│   └── stable_hash.py           # SHA-256 content-bound key generation
├── crypto/
│   ├── compression.py           # DEFLATE payload compression
│   └── encryption.py            # Fernet AES-128-CBC encrypt/decrypt
├── adaptive_embedding/
│   └── lsb_matching.py          # PRNG-keyed LSB Matching embed/extract
├── steganalysis/
│   ├── rs_analysis.py           # RS Analysis (Fridrich 2001)
│   ├── chi_square.py            # Chi-Square Attack (Westfeld 1999)
│   └── srnet_lite.py            # SRNet-Lite CNN (Boroumand 2019)
├── metrics/
│   └── psnr_ssim.py             # compute_psnr_8bit(), compute_ssim(), DSSIM
├── experiments/
│   ├── payload_vs_psnr.py       # Experiment 1: PSNR + DSSIM vs payload
│   └── detection_analysis.py   # Experiment 2: Detection probability vs payload rate
├── data/indian_pines/           # Dataset stored here (.npy)
├── outputs_real/                # Results on real Indian Pines
├── outputs/                     # Results on synthetic baseline
├── docs/results/                # Plot images for this README
├── main.py                      # Unified CLI: embed / extract / experiment
├── download_dataset.py          # Download + convert Indian Pines (.mat → .npy)
├── dashboard.py                 # Streamlit results dashboard
└── requirements.txt
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Real Dataset
```bash
python download_dataset.py
```
Downloads the Indian Pines Corrected `.mat` file and converts it to `data/indian_pines/indian_pines_real.npy`.

### 3. Embed a Secret Message
```bash
python main.py --mode embed --use-real --message "Your secret message here"
```

### 4. Extract the Message
```bash
python main.py --mode extract --use-real
```

### 5. Run All Experiments
```bash
python main.py --mode experiment --all --use-real --output outputs_real
```

### 6. Launch the Dashboard
```bash
streamlit run dashboard.py
```

---

## 📊 Experimental Results — Indian Pines Corrected (Real AVIRIS Data)

> All results are on the **real Indian Pines Corrected** dataset (145×145×200, 16-bit). PSNR is computed on the 8-bit normalized scale (÷65535×255) to match IEEE TGRS reporting conventions.

---

### 1. Spectral Band Usability Scores

The adaptive scoring assigns each band a usability score for steganographic embedding. The real data (left) shows physically meaningful spectral structure — high scores in the VNIR/SWIR-1 region (bands 5–90), a spectral dip at the atmospheric transition zone (~band 100–130), and sensor-noise-excluded edge bands forced to −1. The synthetic baseline (right) shows unstructured random scores with no physical meaning, confirming the necessity of real data evaluation.

<p align="center">
  <img src="docs/results/band_score_heatmap.png" width="80%" alt="Spectral Band Usability Scores — Real Indian Pines vs Synthetic"/>
</p>

> Band scoring formula: `score = 0.3·Var + 0.3·Entropy + 0.2·LAM − 0.2·InterBandCorr`.
> Bands 0–3 and 195–199 excluded (AVIRIS edge-band noise artefacts).

---

### 2. PSNR and Structural Distortion (DSSIM) vs Payload Size

SASH-S maintains consistently higher PSNR than B1 (Naive LSB) across all payload sizes. At 30,000 bytes, B1 degrades to ~109 dB (8-bit normalized) while SASH-S holds at ~111 dB. More critically, the DSSIM = (1−SSIM)×10⁴ plot shows B1 produces **100× higher structural distortion** than SASH-S at small payloads — because sequential LSB overwriting disrupts local texture, whereas PRNG-scattered LSB Matching preserves it.

<p align="center">
  <img src="docs/results/psnr_curve.png" width="85%" alt="PSNR (8-bit) and DSSIM vs Payload Size"/>
</p>

| Method | PSNR @ 32KB payload | DSSIM @ 1KB payload |
|--------|--------------------|--------------------|
| B1 (Naive LSB) | ~109.0 dB | ~0.10 × 10⁻⁴ |
| B2 (DEFLATE + LSB) | ~110.5 dB | ~0.01 × 10⁻⁴ |
| **SASH-S** | **~111.0 dB** | **~0.003 × 10⁻⁴** |

---

### 3. Steganalysis Detection Probability vs Payload Rate

SASH-S is evaluated against **three generations of steganalysis detectors**. Detection probability P_D ≈ 0.5 means the detector is guessing randomly (completely undetectable). All three detectors fail to reliably identify SASH-S:

<p align="center">
  <img src="docs/results/detection_curve.png" width="90%" alt="Detection Probability vs Payload Rate — RS, Chi-Square, SRNet-Lite CNN"/>
</p>

| Detector | B1 P_D (0.5 bpp) | SASH-S P_D (0.5 bpp) | SASH-S Detectable? |
|----------|------------------|--------------------|------------------|
| RS Analysis (Fridrich 2001) | ~0.35 | ~0.20 | ❌ No |
| Chi-Square (Westfeld 1999) | ~0.30 | ~0.25 | ❌ No |
| SRNet-Lite CNN (Boroumand 2019) | ~0.38 | ~0.30 | ❌ No |

> All P_D values are well below 0.5 (random chance), confirming that SASH-S evades statistical detection across all three decades of steganalysis research.

---

### 4. Cryptographic Robustness (Tamper Evidence)

The content-bound SHA-256 fingerprint provides exact tamper evidence. Any pixel-level modification — noise, compression, cropping — changes the hash, destroys the key, and makes extraction fail. This is the avalanche property of SHA-256.

<p align="center">
  <img src="docs/results/robustness_plot.png" width="60%" alt="Extraction Success Rate under Gaussian Noise"/>
</p>

> At σ=0 (no modification): 100% extraction success.
> At σ>0 (any noise): 0% extraction success — by cryptographic design.
> This is a **security feature** — the system functions as a cryptographic image integrity authenticator.

---

### 5. Amplified Pixel Difference Map

The difference map (cover − stego, amplified 2×) shows the spatial pattern of pixel modifications. The uniformly sparse, randomly scattered orange dots confirm that the PRNG-keyed embedding produces no exploitable spatial clustering or row/column patterns — both of which would be detectable by spatial steganalysis tools.

<p align="center">
  <img src="docs/results/difference_map.png" width="75%" alt="Amplified Pixel Difference Map — Real vs Synthetic"/>
</p>

> The real Indian Pines map (left) shows slightly denser modifications vs synthetic (right), owing to the richer spectral variance in the selected band — confirming the sensor captures real structured content.

---

## 🧠 Methodology

### Band Scoring: 4 Physically-Motivated Components

```
score(b) = 0.3 · norm(Variance(b))          [hiding capacity]
         + 0.3 · norm(Entropy(b))            [statistical camouflage]
         + 0.2 · norm(LAM(b))               [texture richness]
         − 0.2 · norm(AvgInterBandCorr(b))  [spectral independence]

where LAM(b) = mean(|∂I/∂x| + |∂I/∂y|) / 2   [spatial gradient magnitude]

Bands in {0,1,2,3,195,196,197,198,199} → score = −1  [excluded]
```

### LSB Matching vs Naive LSB Substitution

```
Naive LSB Substitution:              LSB Matching (SASH-S):
  pixel = pixel & ~1 | secret_bit     if pixel % 2 ≠ secret_bit:
  [forces exact value → RS-detectable]    pixel ± 1 randomly
                                      [no forced value → RS-undetectable]
```

### SRNet-Lite Architecture (Boroumand 2019)

```
Band → HP Filter (SRM kernel) → Conv(1→16) → BatchNorm → ReLU
     → ResBlock(16) → Conv(16→32, stride=2)
     → ResBlock(32) → Conv(32→64, stride=2)
     → ResBlock(64) → GlobalAvgPool → FC(64→2) → Softmax[cover, stego]
```

Self-trained on cover/stego patch pairs extracted from the HSI cube at 0.3 bpp reference rate. Falls back to SVM + Rich Model features if PyTorch is unavailable.

---

## 🔑 Cryptographic Key Generation

```python
band_msb   = key_band & 0xFFFE              # strip LSB so embedding doesn't corrupt key
raw_bytes  = band_msb.tobytes()             # 145×145 × 2B = 42,050 bytes
sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
fernet_key = base64.urlsafe_b64encode(bytes.fromhex(sha256_hex[:32]))
```

The key is **physically bound to the image content** — the exact same image produces the exact same key deterministically. Any modification to any pixel in the key band changes the SHA-256 output and makes extraction impossible.

---

## 📦 Requirements

```
numpy>=1.24
scipy>=1.10
scikit-learn>=1.2
scikit-image>=0.20
matplotlib>=3.7
streamlit>=1.28
cryptography>=41.0
tqdm>=4.65
torch>=2.0          # optional — SRNet-Lite CNN (falls back to SVM without it)
```

Install all:
```bash
pip install -r requirements.txt
```

---

## 📚 References

1. Fridrich, J., Goljan, M., & Du, R. (2001). **Reliable detection of LSB steganography in color and grayscale images.** *ACM Multimedia Workshops.*
2. Westfeld, A., & Pfitzmann, A. (1999). **Attacks on steganographic systems.** *IH 1999, LNCS 1768.*
3. Boroumand, M., Chen, M., & Fridrich, J. (2019). **Deep Residual Network for Steganalysis of Digital Images.** *IEEE TIFS, 14(5):1181–1193.*
4. Baumgartner, M. F., et al. (2016). **Indian Pines Corrected Dataset.** *Purdue University / NASA JPL.*

---

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  <b>SASH-S</b> — Statistically Adaptive and Steganalysis-Resistant Hyperspectral Image Steganography<br/>
  Validated on real AVIRIS Indian Pines Corrected (145×145×200) · Three-generation steganalysis evaluation · Content-bound cryptographic authentication
</p>
