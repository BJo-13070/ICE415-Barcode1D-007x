# ICE415 Term Project — Fast Noise- and Damage-Tolerant 1D Barcode Decoding (Team 007x)

**Team:** `007x`  
**Members:**
- Korndanai Pongsuparn (`66080502216`) — นาย กรณ์ดนัย ป้องสุพรรณ
- Kampanart Suangtho (`66080502218`) — นาย กัมปนาท สวงโท  

**Course:** `ICE415: Introduction to Image Processing`  
**Faculty / Major:** Faculty of Industrial Education and Technology, Electrical Technology Education (Computer)  
**University:** King Mongkut's University of Technology Thonburi (KMUTT) — มหาวิทยาลัยเทคโนโลยีพระจอมเกล้าธนบุรี (มจธ.)

---

## 1. Overview (100% Classical Digital Image Processing — Zero AI/DL)

This project implements a fast, noise-tolerant, and damage-tolerant **EAN-13 / UPC-A 1D barcode localization and decoding system** using purely classical computer vision techniques (OpenCV + NumPy):

1. **Stage 1 — Coarse-to-Fine Preprocessing:** Downscales 4K/9MP smartphone photos (`max_loc_dim = 1100 px`) for localization while keeping full-resolution pixel crops for decoding, plus automatic noise-level estimation (Laplacian MAD) to toggle 3×3 median vs Gaussian smoothing.
2. **Stage 2 — Rotation-Invariant Structure Tensor Localization:** Computes CLAHE-enhanced gradients $(G_x, G_y)$ and local Structure Tensor coherency $\sqrt{(J_{xx}-J_{yy})^2 + 4J_{xy}^2}$ to detect barcodes at any orientation ($0^\circ\text{--}360^\circ$) and reject 2D QR codes / uniform text blocks, with a directional Sobel fallback for wide vertical gaps.
3. **Stage 3 — $0^\circ\text{--}360^\circ$ Coarse Alignment + Hough Fine Deskewing:** Aligns the full-resolution ROI using the Structure Tensor dominant bar normal, refines fine skew via Canny + Standard Hough Transform, and isolates the barcode band.
4. **Stage 4 — Anisotropic Vertical Denoising & 21-Line Signal Fusion:** Smooths strictly along the vertical bar direction (zero horizontal blur on 1-module bars), extracts 21 parallel scanlines, and builds column-wise order-statistic fused profiles (25th / 50th / 75th percentiles).
5. **Stage 5 — Vectorized LUT Decoding & 3-Tier Broken Barcode Recovery:**
   - **Fast Path:** Precomputed 7-bit integer Lookup Tables + early-exit multi-scanline voting.
   - **Tier 1 (Signal Fusion):** Bridges diagonal tears and partial cuts across scanlines.
   - **Tier 2 (Center-Guard `01010` Matched Filter Anchor):** Recovers barcodes even when the outer Start or End guard is damaged.
   - **Tier 3 (Modulo-10 Algebraic Erasure Recovery):** Solves missing digits uniquely via the Modulo-10 parity-check equation ($\gcd(1,10)=\gcd(3,10)=1$) with strict physical tear consistency checks to guarantee **0% false positives**.

---

## 2. Dataset Structure (Option B: 100% Real-Photo Derived, 50 Images)

All 50 images in `test_images/ground_truth.json` are derived exclusively from real product photographs (including 13 Samsung Galaxy S25 Ultra photos at `4000×2252` px) and split strictly into **Dev (18 images, for parameter tuning)** and **Held-out Test (32 images, for final reporting)**:

| Category | Count | Description |
| :--- | :---: | :--- |
| `00_real_samples` | 16 | Untouched real product photos (13 normal + 3 real failure cases) |
| `02_real_heavy_noise` | 10 | Real S25 Ultra bases with Gaussian ISO noise ($\sigma=25\text{--}70$), Salt & Pepper (4%–15%), Speckle, Low-light |
| `03_real_broken_1to4bars` | 12 | Physical 1–4 bar vertical tears, diagonal scratches, partial cuts, and missing guard edges |
| `04_real_shadow_and_skew` | 8 | Diagonal shadow gradients, specular glare hotspot, low contrast, $\pm 45^\circ$ and $180^\circ$ rotations |
| `05_failure_cases` | 4 (+3 raw) | Severe motion blur ($k=25$), extreme defocus ($\sigma=12$), 40% torn label, extreme low-res (0.15×) |

---

## 3. Quick Start

### Requirements
```bash
pip install opencv-python numpy matplotlib
```

### Run Full Dev/Test Evaluation & Generate Figures
```bash
python evaluate.py
```
Outputs are saved to `outputs/evaluation_results.json`, `outputs/evaluation_report.md`, and `outputs/poster_fig_*.png`.

### Launch Interactive Web Studio
```bash
python app.py
```
Then open `http://127.0.0.1:8050` in your browser to inspect all 5 stages interactively or upload custom barcode photos.

---

## 4. Key Files

- `src/ean13_standard.py` — EAN-13 / UPC-A standard tables, fast LUT matching, and Modulo-10 algebraic erasure recovery.
- `src/pipeline.py` — 5-stage Classical DIP pipeline (`BarcodePipeline` & `PipelineConfig`).
- `generate_dataset.py` — Option B real-centric 50-image benchmark generator with stratified `dev`/`test` split.
- `evaluate.py` — Reproducible Baseline vs Ours benchmark, Missing-Bar & Noise parameter studies, and figure generator.
- `build_docs.py` — Generates `POSTER_A0.pdf` and `REPORT_6_PAGES.pdf` (outputs to `../../Doc/` when present, or the repo root on standalone clones).
- `app.py` — Interactive 5-stage Web Studio server (`http://127.0.0.1:8050`).

---

## 5. Benchmark Results (`outputs/evaluation_results.json`)

All reported metrics come directly from running `python evaluate.py` on the 50-image Option B real-centric dataset (`18 Dev / 32 Held-out Test`):

### Held-out Test Split (32 images: 28 normal + 4 failure cases)

| System | Localization Acc (`IoU >= 0.45`) | Exact Decode Acc | Mean IoU | Checksum Integrity (`FP`) | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (Single-Scale Otsu, 1-Line, No Recovery) | 50.0% | 14.3% | 0.386 | 100.0% (`0`) | 60.6 ms (early-fail) |
| **Ours (Team 007x)** | **89.3%** | **60.7%** | **0.710** | **100.0% (`0`)** | **165.1 ms** (Median **134.4 ms**) |

*(Dev tuning split, 18 images: Baseline Loc 20.0% / Dec 20.0% / FP 0; Ours Loc 66.7% / Dec 80.0% / FP 0 / Mean 131.1 ms.)*

### 9MP Smartphone (`2252×4000`) Coarse-to-Fine Speed Ablation

| Image (`Samsung S25 Ultra`) | Full-Res Localization (`max_loc_dim=0`) | Coarse-to-Fine (`max_loc_dim=1100`) | Speedup |
| :--- | :---: | :---: | :---: |
| `20261201_225849.jpg` (`real_14_glade_can`) | 436.3 ms | 47.3 ms | **9.2x** |
| `20261201_225818.jpg` (`real_11_interpharma_box`) | 474.5 ms | 61.0 ms | **7.8x** |
| `20261201_225841.jpg` (`real_13_pink_pouch`) | 447.6 ms | 51.7 ms | **8.7x** |
| **Mean across 3 × 9MP photos** | **452.8 ms** | **53.3 ms** | **8.5x Faster** |

### Category Breakdown (All 43 Normal Images)

| Category | Count | Baseline Decoded | Ours Decoded |
| :--- | :---: | :---: | :---: |
| `00_real_samples` (Untouched Real Photos) | 13 | 2 / 13 | **9 / 13** |
| `02_real_heavy_noise` | 10 | 0 / 10 | **3 / 10** |
| `03_real_broken_1to4bars` | 12 | 2 / 12 | **9 / 12** |
| `04_real_shadow_and_skew` | 8 | 3 / 8 | **8 / 8 (100%)** |

### Controlled Parameter Studies (`4` Real Bases)

- **Missing 0–5 Vertical Bars:** Baseline `[25.0%, 0.0%, 0.0%, 0.0%, 0.0%, 0.0%]` vs **Ours `[100.0%, 75.0%, 75.0%, 50.0%, 25.0%, 0.0%]`**
- **Additive Gaussian Noise ($\sigma = 0, 20, 40, 60, 80$):** Baseline `[25.0%, 25.0%, 25.0%, 25.0%, 0.0%]` vs **Ours `[100.0%, 75.0%, 25.0%, 25.0%, 0.0%]`**
