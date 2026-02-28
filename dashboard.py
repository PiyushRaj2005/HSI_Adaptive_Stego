import streamlit as st
import pandas as pd
from PIL import Image
import os
import numpy as np

st.set_page_config(page_title="SASH-S Dashboard", layout="wide", page_icon="🛰️")

# === Header ===
st.title("🛰️ SASH-S HSI Steganography — Results Dashboard")
st.markdown(
    "**Statistically Adaptive and Steganalysis-Resistant Hyperspectral Image Steganography "
    "with Robust Content-Bound Fingerprint Security** | Evaluation on *(Indian Pines Corrected, 145×145×200)*"
)

SYNTHETIC_DIR = "outputs"
REAL_DIR = "outputs_real"

def load_image(directory, filename):
    path = os.path.join(directory, filename)
    return Image.open(path) if os.path.exists(path) else None

has_real = os.path.exists(REAL_DIR) and len(os.listdir(REAL_DIR)) > 0
has_synthetic = os.path.exists(SYNTHETIC_DIR) and len(os.listdir(SYNTHETIC_DIR)) > 0

if not has_real and not has_synthetic:
    st.warning("No outputs found. Run: `python main.py --mode experiment --all --use-real --output outputs_real`")
    st.stop()

# === Sidebar ===
st.sidebar.title("⚙️ Dataset & View")
modes = []
if has_real:      modes.append("🔬 Real Indian Pines")
if has_synthetic: modes.append("🔧 Synthetic Baseline")
if has_real and has_synthetic: modes.append("🆚 Side-by-Side")

view_mode = st.sidebar.radio("View Mode", modes)
output_dir = REAL_DIR if "Real" in view_mode else SYNTHETIC_DIR

if has_real:
    st.sidebar.success("✅ Real Indian Pines Corrected (145×145×200)")
if has_synthetic:
    st.sidebar.info("🔧 Synthetic (random noise — baseline only)")

st.sidebar.markdown("---")
st.sidebar.markdown("**Metrics reported on 8-bit normalized scale** to match IEEE TGRS / SPL conventions.")


def show_results(out_dir):
    tabs = st.tabs([
        "🎯 Band Selection",
        "📈 PSNR + SSIM",
        "🔍 Steganalysis Detection",
        "🛡️ Robustness",
        "🌡️ Difference Map",
        "📋 About"
    ])

    with tabs[0]:
        st.header("Spectral Band Usability Scores")
        st.markdown(
            "Each band is scored with a 4-component formula: `α·Variance + β·Entropy + δ·LAM − γ·InterBandCorr`. "
            "Edge bands (0–3 and 195–199) are **excluded** due to sensor noise artefacts. "
            "Bands with high spatial texture (LAM) and low inter-band correlation are preferred."
        )
        img = load_image(out_dir, 'band_score_heatmap.png')
        if img: st.image(img, use_container_width=True)
        else:   st.info("Run the pipeline to generate this plot.")

    with tabs[1]:
        st.header("PSNR and SSIM vs Payload Size")
        st.markdown(
            "**PSNR** and **SSIM** computed on 8-bit normalized bands (0–255 scale), consistent with "
            "Wang et al. (IEEE TGRS 2021) and Qi et al. (Signal Processing 2022). "
            "Higher PSNR (>50 dB) and SSIM (>0.99) indicate perceptually imperceptible embedding."
        )
        img = load_image(out_dir, 'psnr_curve.png')
        if img: st.image(img, use_container_width=True)
        else:   st.info("Run the pipeline to generate this plot.")

    with tabs[2]:
        st.header("Steganalysis Detection Suite")
        st.markdown(
            "Three detectors evaluated: **RS Analysis** (Fridrich 2001), **Chi-Square Attack** (Westfeld 1999), "
            "and **SRNet-Lite CNN** (Boroumand 2019). "
            "Detection probability P_D ≈ 0.5 means the detector is guessing randomly → **undetectable** embedding."
        )
        img = load_image(out_dir, 'detection_curve.png')
        if img: st.image(img, use_container_width=True)
        else:   st.info("Run the pipeline to generate this plot.")

        csv_path = os.path.join(out_dir, 'steganalysis_table.csv')
        if os.path.exists(csv_path):
            st.markdown("### Detection Probability Table (with AUC row)")
            df = pd.read_csv(csv_path)
            # Highlight AUC row
            auc_mask = df['Rate'] == 'AUC'
            styled = df.style.set_properties(
                subset=pd.IndexSlice[auc_mask[auc_mask].index, :],
                **{'background-color': '#fff3cd', 'font-weight': 'bold'})
            st.dataframe(styled, use_container_width=True)

    with tabs[3]:
        st.header("Extraction Success Rate Under Gaussian Noise")
        st.markdown(
            "Tests whether the content-bound fingerprint survives additive Gaussian noise (σ = 0 to 5). "
            "**Avalanche effect**: any pixel-level perturbation flips the SHA-256 key hash, causing authentication failure."
        )
        img = load_image(out_dir, 'robustness_plot.png')
        if img: st.image(img, use_container_width=True)
        else:   st.info("Run the pipeline to generate this plot.")

    with tabs[4]:
        st.header("Amplified Pixel Difference Map")
        st.markdown(
            "Absolute pixel-level modification map between cover and stego band (amplified 2×). "
            "A uniformly sparse, random scatter indicates no spatial patterns exploitable by steganalysts."
        )
        img = load_image(out_dir, 'difference_map.png')
        if img: st.image(img, use_container_width=True)
        else:   st.info("Run the pipeline to generate this plot.")

    with tabs[5]:
        st.header("About SASH-S")
        st.markdown("""
**Framework Overview**

SASH-S (Statistically Adaptive and Steganalysis-Resistant Steganography) is a hyperspectral image (HSI) steganography framework with the following novel contributions:

| Component | Technique | Justification |
|-----------|-----------|---------------|
| Band Selection | Variance + Entropy + LAM − Correlation | Physically-motivated; excludes noisy edge bands |
| Embedding | LSB Matching (±1) with fingerprint-keyed PRNG | Avoids RS-detectable histogram bias |
| Encryption | Fernet (AES-128-CBC) keyed on MSB hash | Content-bound authentication |
| Compression | DEFLATE | Reduces payload size → fewer modifications |

**Evaluation Compared To:**
- **B1** — Sequential LSB Substitution (classic baseline)
- **B2** — DEFLATE + LSB Substitution (compression only)
- **RS Analysis** — Fridrich et al., 2001
- **Chi-Square Attack** — Westfeld & Pfitzmann, 1999
- **SRNet-Lite** — Boroumand et al., IEEE TIFS 2019

**Dataset:** Indian Pines Corrected (AVIRIS sensor, 145×145 pixels, 200 spectral bands, 16-bit)
        """)


# === Main Display ===
if "Side-by-Side" in view_mode:
    st.markdown("## 🆚 Real Indian Pines vs Synthetic Baseline")
    sections = [
        ("Band Score Heatmap",  "band_score_heatmap.png"),
        ("PSNR + SSIM Curve",   "psnr_curve.png"),
        ("Detection Curve",     "detection_curve.png"),
        ("Robustness Plot",     "robustness_plot.png"),
        ("Difference Map",      "difference_map.png"),
    ]
    for label, fname in sections:
        st.markdown(f"### {label}")
        col1, col2 = st.columns(2)
        with col1:
            st.caption("🔬 Real Indian Pines")
            img = load_image(REAL_DIR, fname)
            if img:  st.image(img, use_container_width=True)
            else:    st.warning(f"Not found in {REAL_DIR}")
        with col2:
            st.caption("🔧 Synthetic Baseline")
            img = load_image(SYNTHETIC_DIR, fname)
            if img:  st.image(img, use_container_width=True)
            else:    st.warning(f"Not found in {SYNTHETIC_DIR}")
        st.divider()
else:
    if "Real" in view_mode:
        st.info("🔬 Showing results from the **real Indian Pines Corrected** dataset.")
    else:
        st.warning("🔧 Showing **synthetic baseline** results — not representative of real-world performance.")
    show_results(output_dir)
