"""
ICE415 1D Barcode Localization & Decoding Studio - Modern Clean Interactive Web UI.
Supports both Simple Presentation Mode and In-Depth 5-Stage Technical Explorer.
Includes Real-world photo detection, interactive parameter tuning, benchmark analysis, and an exam cheat sheet.
"""

import base64
import json
import os
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict
from urllib.parse import urlparse
import cv2
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from src.pipeline import BarcodePipeline, PipelineConfig, compute_iou


def img_to_base64(img: np.ndarray, cmap: str = "gray") -> str:
    """Encode a grayscale or BGR numpy image as a data:image/png;base64 URI."""
    if img is None or img.size == 0:
        return ""
    if len(img.shape) == 2 and cmap == "inferno":
        vis = cv2.applyColorMap(img, cv2.COLORMAP_INFERNO)
    else:
        vis = img
    ok, buf = cv2.imencode(".png", vis)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_1d_profile_chart(stage4: Dict[str, Any], stage5: Dict[str, Any]) -> str:
    """Render a clean, high-contrast 1D Intensity Profile + Threshold + Binary Bars plot."""
    if not stage4 or "primary_profile" not in stage4:
        return ""
    profile = stage4["primary_profile"]
    thresh = stage4["primary_thresh"]
    binary = stage4["primary_binary"]

    W, H = 900, 300
    canvas = np.full((H, W, 3), (252, 250, 248), dtype=np.uint8)

    pad_l, pad_r, pad_t, pad_b = 52, 24, 34, 66
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    cv2.rectangle(canvas, (pad_l, pad_t), (W - pad_r, pad_t + ph), (245, 243, 240), -1)

    n = len(profile)
    if n < 2:
        return img_to_base64(canvas)

    strip_y0 = H - 46
    strip_y1 = H - 14
    cv2.rectangle(canvas, (pad_l, strip_y0), (W - pad_r, strip_y1), (255, 255, 255), -1)

    for x_px in range(pw):
        idx = min(n - 1, int(x_px * n / pw))
        if binary[idx] == 1:
            cv2.line(canvas, (pad_l + x_px, pad_t + 1), (pad_l + x_px, pad_t + ph - 1), (225, 245, 230), 1)
            cv2.line(canvas, (pad_l + x_px, strip_y0), (pad_l + x_px, strip_y1), (24, 24, 27), 1)

    cv2.rectangle(canvas, (pad_l, strip_y0), (W - pad_r, strip_y1), (180, 180, 185), 1)

    for val in (0, 64, 128, 192, 255):
        y = int(pad_t + ph - (val / 255.0) * ph)
        cv2.line(canvas, (pad_l, y), (W - pad_r, y), (220, 218, 214), 1)
        cv2.putText(canvas, str(val), (14, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (100, 100, 110), 1, cv2.LINE_AA)

    pts_prof = []
    pts_thr = []
    for x_px in range(pw):
        idx = min(n - 1, int(x_px * n / pw))
        yp = int(pad_t + ph - (profile[idx] / 255.0) * ph)
        yt = int(pad_t + ph - (thresh[idx] / 255.0) * ph)
        pts_prof.append((pad_l + x_px, yp))
        pts_thr.append((pad_l + x_px, yt))

    for i in range(len(pts_prof) - 1):
        cv2.line(canvas, pts_prof[i], pts_prof[i + 1], (230, 110, 25), 2, cv2.LINE_AA)
        cv2.line(canvas, pts_thr[i], pts_thr[i + 1], (20, 130, 230), 1, cv2.LINE_AA)

    cv2.putText(canvas, "1D Intensity Profile f(x) & Threshold T(x)", (pad_l, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 25, 35), 2, cv2.LINE_AA)
    cv2.line(canvas, (pad_l + 320, 15), (pad_l + 345, 15), (230, 110, 25), 2)
    cv2.putText(canvas, "Signal f(x)", (pad_l + 350, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (40, 40, 45), 1, cv2.LINE_AA)
    cv2.line(canvas, (pad_l + 430, 15), (pad_l + 455, 15), (20, 130, 230), 1)
    cv2.putText(canvas, "Threshold T(x)", (pad_l + 460, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (40, 40, 45), 1, cv2.LINE_AA)

    return img_to_base64(canvas)


def load_manifest() -> list:
    p = os.path.join(PROJECT_DIR, "test_images", "ground_truth.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def load_eval_summary() -> dict:
    p = os.path.join(PROJECT_DIR, "outputs", "evaluation_results.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def execute_single_analysis(
    bgr_img: np.ndarray, params: Dict[str, Any], gt_item: Dict[str, Any] = None
) -> Dict[str, Any]:
    cfg = PipelineConfig(
        denoise_method=str(params.get("denoise_method", "gaussian")),
        gaussian_sigma=float(params.get("gaussian_sigma", 0.8)),
        use_blackhat=bool(params.get("use_blackhat", False)),
        sobel_ksize=int(params.get("sobel_ksize", 3)),
        use_hough_deskew=bool(params.get("use_hough_deskew", True)),
        hough_threshold=int(params.get("hough_threshold", 30)),
        binarization_mode=str(params.get("binarization_mode", "adaptive")),
        num_scanlines=int(params.get("num_scanlines", 21)),
        max_hamming=int(params.get("max_hamming", 1)),
        enable_full_orientation=bool(params.get("enable_full_orientation", True)),
        enable_vertical_denoise=bool(params.get("enable_vertical_denoise", True)),
        enable_signal_fusion=bool(params.get("enable_signal_fusion", True)),
        enable_center_anchor=bool(params.get("enable_center_anchor", True)),
        enable_erasure_recovery=bool(params.get("enable_erasure_recovery", True)),
    )

    t0 = time.perf_counter()
    pipe = BarcodePipeline(cfg)
    res = pipe.run(bgr_img)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    cand = res["stage2"].get("best_candidate")
    iou = None
    if gt_item and gt_item.get("ground_truth_bbox") and cand:
        iou = round(compute_iou(cand["bbox"], tuple(gt_item["ground_truth_bbox"])), 3)

    deskew_lines = cv2.cvtColor(res["stage3"]["deskewed_roi"], cv2.COLOR_GRAY2BGR)
    dh, dw = deskew_lines.shape[:2]
    if "strips" in res["stage4"]:
        for strip in res["stage4"]["strips"]:
            yc = strip["y_center"]
            cv2.line(deskew_lines, (0, yc), (dw, yc), (235, 145, 35), 1)
    if "primary_y" in res["stage4"]:
        py = res["stage4"]["primary_y"]
        cv2.line(deskew_lines, (0, py), (dw, py), (60, 185, 30), 2)

    cca_table = []
    for c in sorted(res["stage2"].get("candidates", []), key=lambda x: x.get("area", 0), reverse=True)[:10]:
        cca_table.append({
            "label": c.get("label", 0),
            "bbox": list(c.get("bbox", [0, 0, 0, 0])),
            "area": c.get("area", 0),
            "aspect_ratio": c.get("aspect_ratio", 0),
            "fill_ratio": c.get("fill_ratio", 0),
            "mean_grad": c.get("mean_grad", 0),
            "passed": c.get("passed", False),
            "score": c.get("score", 0),
            "is_best": (c is cand),
        })

    return {
        "elapsed_ms": elapsed_ms,
        "iou": iou,
        "ground_truth": gt_item,
        "images": {
            "annotated": img_to_base64(res["annotated"]),
            "gray": img_to_base64(res["stage1"].get("gray")),
            "illum_fixed": img_to_base64(res["stage1"].get("illum_fixed")),
            "denoised": img_to_base64(res["stage1"].get("denoised")),
            "g_diff": img_to_base64(res["stage2"].get("g_diff"), cmap="inferno"),
            "binary_otsu": img_to_base64(res["stage2"].get("binary_otsu")),
            "closed": img_to_base64(res["stage2"].get("closed")),
            "opened": img_to_base64(res["stage2"].get("opened")),
            "canny": img_to_base64(res["stage3"].get("canny")),
            "hough_vis": img_to_base64(res["stage3"].get("hough_vis")),
            "deskewed_clean": img_to_base64(res["stage3"].get("deskewed_roi")),
            "deskewed_lines": img_to_base64(deskew_lines),
            "deskewed_roi": img_to_base64(deskew_lines),
            "profile_chart": render_1d_profile_chart(res["stage4"], res["stage5"]),
        },
        "stage2_meta": {
            "otsu_thresh": res["stage2"].get("otsu_thresh", 0),
            "num_labels": res["stage2"].get("num_labels", 0),
            "probe_angle": res["stage2"].get("probe_angle", 0),
            "cca_table": cca_table,
        },
        "stage3_meta": {
            "detected_angle_deg": res["stage3"].get("detected_angle_deg", 0.0),
            "hough_lines_count": res["stage3"].get("hough_lines_count", 0),
        },
        "stage5": res["stage5"],
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="th" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ICE415 — ระบบค้นหาและถอดรหัสบาร์โค้ด 1 มิติ (EAN-13)</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Prompt:wght@300;400;500;600;700&family=JetBrains+Mono:wght@500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root[data-theme="light"] {
    --bg-main: #f4f6fa;
    --bg-surface: #ffffff;
    --bg-subtle: #f8fafc;
    --bg-card: #ffffff;
    --text-primary: #0f172a;
    --text-secondary: #334155;
    --text-muted: #64748b;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --primary: #2563eb;
    --primary-hover: #1d4ed8;
    --primary-soft: #eff6ff;
    --success: #16a34a;
    --success-bg: #f0fdf4;
    --success-border: #86efac;
    --danger: #dc2626;
    --danger-bg: #fef2f2;
    --danger-border: #fca5a5;
    --warn: #d97706;
    --warn-bg: #fffbeb;
    --shadow-sm: 0 1px 3px rgba(0,0,0,0.06);
    --shadow-md: 0 4px 14px rgba(0,0,0,0.08);
    --shadow-lg: 0 10px 25px rgba(0,0,0,0.1);
  }
  :root[data-theme="dark"] {
    --bg-main: #0b0f19;
    --bg-surface: #131b2e;
    --bg-subtle: #1c263d;
    --bg-card: #151e34;
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --border: #24304f;
    --border-strong: #33446b;
    --primary: #3b82f6;
    --primary-hover: #2563eb;
    --primary-soft: rgba(59, 130, 246, 0.15);
    --success: #22c55e;
    --success-bg: rgba(34, 197, 94, 0.12);
    --success-border: rgba(34, 197, 94, 0.4);
    --danger: #ef4444;
    --danger-bg: rgba(239, 68, 68, 0.12);
    --danger-border: rgba(239, 68, 68, 0.4);
    --warn: #f59e0b;
    --warn-bg: rgba(245, 158, 11, 0.12);
    --shadow-sm: 0 1px 3px rgba(0,0,0,0.4);
    --shadow-md: 0 4px 14px rgba(0,0,0,0.5);
    --shadow-lg: 0 10px 25px rgba(0,0,0,0.6);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Prompt', sans-serif;
    background: var(--bg-main);
    color: var(--text-primary);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }

  /* HEADER */
  header {
    background: var(--bg-surface);
    border-bottom: 2px solid var(--border);
    padding: 12px 28px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: var(--shadow-sm);
  }
  .brand { display: flex; align-items: center; gap: 14px; }
  .badge-course {
    background: linear-gradient(135deg, #1d4ed8, #4f46e5);
    color: #fff;
    font-weight: 700;
    font-size: 13px;
    padding: 6px 12px;
    border-radius: 8px;
    letter-spacing: 0.5px;
  }
  .brand-title h1 { font-size: 18px; font-weight: 700; }
  .brand-title p { font-size: 12.5px; color: var(--text-muted); }

  .header-nav { display: flex; align-items: center; gap: 10px; }
  .tab-btn {
    border: none;
    background: var(--bg-subtle);
    color: var(--text-secondary);
    padding: 9px 18px;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 600;
    font-family: inherit;
    cursor: pointer;
    transition: all 0.15s;
    border: 1px solid var(--border);
  }
  .tab-btn:hover { background: var(--border); }
  .tab-btn.active {
    background: var(--primary);
    color: #ffffff;
    border-color: var(--primary);
    box-shadow: 0 2px 8px rgba(37,99,235,0.3);
  }

  /* MAIN CONTAINER */
  main {
    flex: 1;
    max-width: 1440px;
    width: 100%;
    margin: 0 auto;
    padding: 24px;
  }

  /* QUICK ACTIONS BAR */
  .quick-bar {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 20px;
    box-shadow: var(--shadow-sm);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
  }
  .quick-label { font-weight: 600; font-size: 13.5px; color: var(--text-muted); }
  .quick-chip {
    background: var(--bg-subtle);
    border: 1px solid var(--border-strong);
    color: var(--text-primary);
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s;
    font-family: inherit;
  }
  .quick-chip:hover {
    background: var(--primary-soft);
    border-color: var(--primary);
    color: var(--primary);
    transform: translateY(-1px);
  }
  .quick-chip.active {
    background: var(--primary);
    color: #fff;
    border-color: var(--primary);
  }
  .upload-btn-chip {
    background: #ecfdf5;
    color: #047857;
    border: 1.5px dashed #059669;
    padding: 6px 16px;
    border-radius: 20px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    margin-left: auto;
  }
  .upload-btn-chip:hover {
    background: #d1fae5;
  }

  /* HERO RESULT BOX */
  .result-banner {
    display: grid;
    grid-template-columns: 2fr 1fr 1fr 1fr;
    gap: 16px;
    margin-bottom: 24px;
  }
  .res-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    box-shadow: var(--shadow-sm);
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  .res-card.success-card {
    background: var(--success-bg);
    border: 2px solid var(--success-border);
  }
  .res-card.fail-card {
    background: var(--danger-bg);
    border: 2px solid var(--danger-border);
  }
  .res-label {
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: var(--text-muted);
    margin-bottom: 6px;
  }
  .res-barcode-number {
    font-family: 'JetBrains Mono', monospace;
    font-size: 32px;
    font-weight: 800;
    letter-spacing: 2px;
    color: var(--success);
  }
  .res-card.fail-card .res-barcode-number {
    color: var(--danger);
    font-size: 26px;
  }
  .res-meta {
    font-size: 13px;
    color: var(--text-secondary);
    margin-top: 6px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .pill {
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
  }
  .pill-pass { background: #dcfce7; color: #15803d; border: 1px solid #86efac; }
  .pill-fail { background: #fee2e2; color: #b91c1c; border: 1px solid #fca5a5; }

  /* PRESENTATION VIEW */
  .pres-grid {
    display: grid;
    grid-template-columns: 1.3fr 1fr;
    gap: 24px;
    align-items: start;
  }
  .main-image-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    box-shadow: var(--shadow-md);
  }
  .main-image-card h3 {
    font-size: 16px;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .main-img-box {
    width: 100%;
    min-height: 460px;
    max-height: 580px;
    background: #000;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
  }
  .main-img-box img {
    max-width: 100%;
    max-height: 560px;
    object-fit: contain;
  }

  .explanation-panel {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px;
    box-shadow: var(--shadow-md);
  }
  .explanation-panel h3 { font-size: 17px; margin-bottom: 14px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }
  .explain-step {
    display: flex;
    gap: 14px;
    margin-bottom: 16px;
  }
  .step-badge {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: var(--primary-soft);
    color: var(--primary);
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    font-size: 14px;
  }
  .step-text h4 { font-size: 14.5px; font-weight: 600; margin-bottom: 3px; }
  .step-text p { font-size: 13px; color: var(--text-muted); line-height: 1.5; }

  /* TECHNICAL 5-STAGES VIEW */
  .stage-box {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 20px;
    box-shadow: var(--shadow-sm);
  }
  .stage-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }
  .img-grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
  .img-grid-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }
  .img-card {
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px;
    text-align: center;
  }
  .img-card h4 { font-size: 13px; margin-bottom: 8px; color: var(--text-secondary); }
  .img-card img {
    width: 100%;
    height: 220px;
    object-fit: contain;
    background: #0f172a;
    border-radius: 6px;
  }

  /* CHEAT SHEET TAB */
  .cheat-sheet-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
  }
  .qa-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: var(--shadow-sm);
  }
  .qa-question {
    font-size: 15px;
    font-weight: 700;
    color: var(--primary);
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .qa-answer {
    font-size: 13.5px;
    line-height: 1.6;
    color: var(--text-secondary);
  }

  .hidden { display: none !important; }
</style>
</head>
<body>

<header>
  <div class="brand">
    <span class="badge-course">ICE 415 · TEAM 007x · KMUTT</span>
    <div class="brand-title">
      <h1>Fast Noise- &amp; Damage-Tolerant 1D Barcode Studio</h1>
      <p>คณะครุศาสตร์อุตสาหกรรมและเทคโนโลยีไฟฟ้า เอกคอมพิวเตอร์ มจธ. · กรณ์ดนัย (66080502216) &amp; กัมปนาท (66080502218)</p>
    </div>
  </div>
  <div class="header-nav">
    <button class="tab-btn active" id="btn-tab-simple" onclick="switchView('simple')">🎯 ผลลัพธ์และสาธิต (Simple)</button>
    <button class="tab-btn" id="btn-tab-tech" onclick="switchView('tech')">🔬 เจาะลึก 5 ขั้นตอน (Technical)</button>
    <button class="tab-btn" id="btn-tab-bench" onclick="switchView('bench')">📊 ตารางทดสอบ (Benchmark)</button>
    <button class="tab-btn" id="btn-tab-cheat" onclick="switchView('cheat')">💡 โพยนำเสนอ &amp; ถาม-ตอบ (Cheat Sheet)</button>
  </div>
</header>

<main>
  <!-- QUICK SELECT & UPLOAD BAR -->
  <div class="quick-bar">
    <span class="quick-label">⚡ เลือกภาพทดสอบ:</span>
    <button class="quick-chip active" onclick="loadSample('real_14_glade_can')">📸 รูปจริง S25: Glade (90°)</button>
    <button class="quick-chip" onclick="loadSample('real_01_est_can')">📸 รูปจริง: กระป๋อง est</button>
    <button class="quick-chip" onclick="loadSample('real_02_spray_bottle')">📸 รูปจริง: ขวดสเปรย์ Axe</button>
    <button class="quick-chip" onclick="loadSample('real_13_pink_pouch')">📸 รูปจริง: ซองชมพู (28°)</button>
    <button class="quick-chip" onclick="loadSample('rnoise_03_gauss55')">🌫️ Noise สูง (σ=55)</button>
    <button class="quick-chip" onclick="loadSample('rbroken_03_3bar_vert')">✂️ บาร์โค้ดขาด 3 เส้น</button>
    <button class="quick-chip" onclick="loadSample('rskew_05_plus45')">📐 เอียง +45°</button>
    <button class="quick-chip" onclick="loadSample('rshadow_02_glare_spot')">✨ แสงสะท้อน Glare</button>
    <button class="quick-chip" onclick="loadSample('real_03_nivea_bottle')">⚠️ Failure: นีเวีย</button>
    <button class="quick-chip" onclick="loadSample('real_16_code128_reject_fail')">⚠️ Failure: Code-128</button>

    <label class="upload-btn-chip" for="uploadInput">
      <span>📁 อัปโหลดภาพของคุณเอง (.JPG / .PNG)</span>
      <input type="file" id="uploadInput" accept="image/*" style="display:none;" onchange="onUploadImage()">
    </label>
  </div>

  <!-- RESULT BANNER -->
  <div id="resultBanner" class="result-banner">
    <div class="res-card success-card" id="cardResultStatus">
      <div class="res-label">รหัสบาร์โค้ด EAN-13 ที่ตรวจพบ</div>
      <div class="res-barcode-number" id="dispCode">8850486100884</div>
      <div class="res-meta" id="dispMeta">
        <span class="pill pill-pass" id="dispPill">✔ ตรวจสอบ Checksum ถูกต้อง</span>
        <span id="dispCountry">ประเทศไทย (885)</span>
      </div>
    </div>
    <div class="res-card">
      <div class="res-label">มุมเอียงที่ปรับได้ (Hough Deskew)</div>
      <div class="res-barcode-number" style="color:var(--primary); font-size: 26px;" id="dispAngle">0.0°</div>
      <div class="res-meta">ปรับแท่งบาร์โค้ดให้ตั้งฉาก 90°</div>
    </div>
    <div class="res-card">
      <div class="res-label">ความแม่นยำเส้นสแกน (Voting)</div>
      <div class="res-barcode-number" style="color:var(--primary); font-size: 26px;" id="dispScanlines">10 / 11</div>
      <div class="res-meta">สแกนขวาง 11 แถวเพื่อลด Error</div>
    </div>
    <div class="res-card">
      <div class="res-label">เวลาที่ใช้ประมวลผล</div>
      <div class="res-barcode-number" style="color:var(--text-secondary); font-size: 26px;" id="dispTime">420 ms</div>
      <div class="res-meta">ประมวลผลบนเครื่องแบบ Real-time</div>
    </div>
  </div>

  <!-- VIEW 1: SIMPLE PRESENTATION MODE -->
  <div id="view-simple">
    <div class="pres-grid">
      <!-- Main Annotated Image -->
      <div class="main-image-card">
        <h3>
          <span>ภาพผลการตรวจจับตำแหน่งบาร์โค้ด (Bounding Box)</span>
          <span style="font-size:12px; font-weight:normal; color:var(--text-muted);" id="dispFilename">real_01_est_can.jpg</span>
        </h3>
        <div class="main-img-box">
          <img id="mainResultImg" src="" alt="ผลการตรวจจับ">
        </div>
      </div>

      <!-- Explanations -->
      <div class="explanation-panel">
        <h3>สรุปขั้นตอนการทำงาน (เข้าใจง่ายใน 4 ข้อ)</h3>
        
        <div class="explain-step">
          <div class="step-badge">1</div>
          <div class="step-text">
            <h4>หาตำแหน่งบาร์โค้ด (Localization)</h4>
            <p>ใช้ตัวกรอง <b>Sobel Gradient Difference (|Gx| - |Gy|)</b> แยกเส้นแนวตั้งหนาแน่นออกจากตัวหนังสือรอบข้าง แล้วใช้ <b>Morphological Closing</b> เชื่อมเป็นก้อนเดียวกัน</p>
          </div>
        </div>

        <div class="explain-step">
          <div class="step-badge">2</div>
          <div class="step-text">
            <h4>ปรับบาร์โค้ดให้ตั้งตรง (Deskewing)</h4>
            <p>ใช้ <b>Hough Transform</b> ตรวจจับทิศทางของเส้นแท่งบาร์โค้ด และสั่งหมุนภาพปรับมุมกลับมาให้อยู่ในแนวตั้งฉากตรง 90 องศาโดยอัตโนมัติ</p>
          </div>
        </div>

        <div class="explain-step">
          <div class="step-badge">3</div>
          <div class="step-text">
            <h4>สกัดสัญญาณแสง 1 มิติ (1D Multi-Scanline)</h4>
            <p>ยิงเส้นสแกนแนวนอน <b>11 เส้น</b> ตลอดความสูงของบาร์โค้ด และใช้ <b>Adaptive Local Threshold</b> แปลงเป็นบิตแท่งดำ-ขาว แม้มีเงาพาดหรือรอยขีดข่วนก็ยังอ่านได้</p>
          </div>
        </div>

        <div class="explain-step">
          <div class="step-badge">4</div>
          <div class="step-text">
            <h4>ถอดรหัสมาตรฐาน EAN-13 &amp; Checksum</h4>
            <p>ถอดรหัส 95 โมดูลตามตาราง L/G/R และคำนวณตรวจสอบด้วยสูตร <b>Modulo-10 Checksum</b> ยืนยันความถูกต้อง 100%</p>
          </div>
        </div>

        <div style="margin-top:20px; padding:12px; background:var(--primary-soft); border-radius:8px; font-size:13px; color:var(--primary);">
          💡 <b>คำแนะนำตอนนำเสนอ:</b> ให้เปิดหน้าจอนี้เพื่อโชว์ผลลัพธ์ทันที หากอาจารย์ถามเจาะลึกเรื่องคณิตศาสตร์หรือขั้นตอน ให้คลิกแท็บ <b>"เจาะลึก 5 ขั้นตอน"</b> ด้านบน
        </div>
      </div>
    </div>
  </div>

  <!-- VIEW 2: TECHNICAL 5-STAGES VIEW (แยก 5 Stage ชัดเจนตามเกณฑ์วิชา) -->
  <div id="view-tech" class="hidden">
    <!-- STAGE 1 -->
    <div class="stage-box">
      <div class="stage-header">
        <h3>Stage 1: การเตรียมภาพ และชดเชยแสง (Preprocessing &amp; Illumination Fix)</h3>
      </div>
      <p style="font-size:13px; color:var(--text-secondary); margin:4px 0 14px 0; line-height:1.5;">
        <b>เป้าหมาย:</b> แปลงภาพเป็น Grayscale, ใช้ Black-hat Morphology (Kernel 35x35) ลบเงาและแก้ปัญหาแสงไม่สม่ำเสมอ, และลด Noise ด้วย Gaussian Filter (&sigma;=0.8) เพื่อเตรียมพร้อมสำหรับการหาขอบภาพ
      </p>
      <div class="img-grid-3">
        <div class="img-card">
          <h4>1.1 Grayscale</h4>
          <img id="tech-img-gray" src="" alt="Grayscale">
          <p style="font-size:11.5px; color:var(--text-muted); margin-top:6px;">ลดมิติสีเหลือเฉพาะความเข้มแสง I(x,y)</p>
        </div>
        <div class="img-card">
          <h4>1.2 Black-hat Illumination Fix</h4>
          <img id="tech-img-illum" src="" alt="Illum Fixed">
          <p style="font-size:11.5px; color:var(--text-muted); margin-top:6px;">ดึงแท่งสีดำขึ้นมาจากพื้นหลังที่มีเงา</p>
        </div>
        <div class="img-card">
          <h4>1.3 Gaussian Denoised</h4>
          <img id="tech-img-denoised" src="" alt="Denoised">
          <p style="font-size:11.5px; color:var(--text-muted); margin-top:6px;">กรองสัญญาณรบกวนความถี่สูง (&sigma;=0.8)</p>
        </div>
      </div>
    </div>

    <!-- STAGE 2 -->
    <div class="stage-box">
      <div class="stage-header">
        <h3>Stage 2: การค้นหาและระบุตำแหน่งพิกัดบาร์โค้ด (Localization &amp; CCA)</h3>
      </div>
      <p style="font-size:13px; color:var(--text-secondary); margin:4px 0 14px 0; line-height:1.5;">
        <b>เป้าหมาย:</b> หาอนุพันธ์ Sobel แนวนอนลบแนวตั้ง |Gx| - |Gy| เพื่อคัดกรองเฉพาะแท่งแนวตั้งของบาร์โค้ด จากนั้นใช้ Morphological Closing (Kernel 21x7) เชื่อมแท่งดำให้กลายเป็นก้อนทึบ และใช้ Opening ลบตัวหนังสือ ก่อนตีกรอบพิกัด Bounding Box
      </p>
      <div class="img-grid-3">
        <div class="img-card">
          <h4>2.1 Sobel Gradient (|Gx| - |Gy|)</h4>
          <img id="tech-img-gdiff" src="" alt="G-diff">
          <p style="font-size:11.5px; color:var(--text-muted); margin-top:6px;">ตัดเส้นแนวนอน ทิ้งเฉพาะแท่งแนวตั้ง</p>
        </div>
        <div class="img-card">
          <h4>2.2 Morphological Closing</h4>
          <img id="tech-img-closed" src="" alt="Closed">
          <p style="font-size:11.5px; color:var(--text-muted); margin-top:6px;">เชื่อมแท่งบาร์โค้ดให้กลายเป็นก้อนทึบ</p>
        </div>
        <div class="img-card">
          <h4>2.3 Morphological Opening</h4>
          <img id="tech-img-opened" src="" alt="Opened">
          <p style="font-size:11.5px; color:var(--text-muted); margin-top:6px;">กำจัดตัวหนังสือและจุดรบกวนรอบข้าง</p>
        </div>
      </div>
    </div>

    <!-- STAGE 3 -->
    <div class="stage-box">
      <div class="stage-header">
        <h3>Stage 3: การตรวจจับมุมเอียง และหมุนภาพให้ตั้งตรง (Canny + Hough Transform Deskew)</h3>
      </div>
      <p style="font-size:13px; color:var(--text-secondary); margin:4px 0 14px 0; line-height:1.5;">
        <b>เป้าหมาย:</b> ตรวจหาขอบแท่งบาร์โค้ดด้วย Canny Edge Detector แล้วใช้ Standard Hough Transform โหวตหามุมเอียง (&theta;) ใน Polar Space (&rho;, &theta;) จากนั้นใช้ Affine Transformation หมุนเฉพาะบริเวณบาร์โค้ดกลับมาตั้งตรง 90&deg; เป๊ะๆ เพื่อเตรียมยิงเส้นสแกน
      </p>
      <div class="img-grid-2">
        <div class="img-card">
          <h4>3.1 Canny Edges + Hough Line Voting</h4>
          <img id="tech-img-hough" src="" alt="Hough">
          <p style="font-size:11.5px; color:var(--text-muted); margin-top:6px;">เส้นสีแดง/ฟ้า = เส้นตรงที่ Hough Transform โหวตหามุมเอียง (&theta;)</p>
        </div>
        <div class="img-card">
          <h4>3.2 บาร์โค้ดที่หมุนตรงแล้ว (Deskewed Clean ROI)</h4>
          <img id="tech-img-deskewed-clean" src="" alt="Deskewed Clean">
          <p style="font-size:11.5px; color:var(--text-muted); margin-top:6px;">ภาพบาร์โค้ดที่ถูกหมุนกลับมาตั้งฉาก 90&deg; พร้อมส่งไปยิงเส้นสแกน</p>
        </div>
      </div>
    </div>

    <!-- STAGE 4 -->
    <div class="stage-box">
      <div class="stage-header">
        <h3>Stage 4: การยิง 11 เส้นสแกน และสกัดสัญญาณ 1 มิติ (Multi-line 1D Signal Extraction)</h3>
      </div>
      <p style="font-size:13px; color:var(--text-secondary); margin:4px 0 14px 0; line-height:1.5;">
        <b>ทำไมต้อง 11 เส้นสแกน?</b> ในชีวิตจริงบาร์โค้ดอาจมีรอยขีดข่วน คราบเปื้อน หรือแสงสะท้อนทับบางส่วน การยิงเลเซอร์แค่เส้นเดียวตรงกลางอาจพังได้ทันที เราจึงยิงเส้นสแกน 11 เส้นขนานกันตั้งแต่บนลงล่าง เพื่อให้มีเส้นสแกนที่รอดจากรอยขีดข่วน จากนั้นแปลงความสว่างเป็นกราฟ f(x) และตัดแบ่งขาว-ดำด้วย Local Adaptive Threshold
      </p>
      <div class="img-grid-2">
        <div class="img-card">
          <h4>4.1 ตำแหน่ง 11 เส้นสแกนบนบาร์โค้ด (Multi-Scanlines)</h4>
          <img id="tech-img-deskewed-lines" src="" alt="Deskewed with 11 Scanlines">
          <p style="font-size:11.5px; color:var(--text-muted); margin-top:6px;">เส้นสีฟ้า 11 เส้นขนานกันที่ระดับความสูง 15% ถึง 85% ของแท่งบาร์โค้ด</p>
        </div>
        <div class="img-card">
          <h4>4.2 กราฟโปรไฟล์ความเข้มแสง 1 มิติ f(x) + เส้นเกณฑ์ Adaptive</h4>
          <img id="tech-img-profile" src="" alt="1D Profile">
          <p style="font-size:11.5px; color:var(--text-muted); margin-top:6px;">เส้นน้ำเงิน = ค่าความสว่าง | เส้นส้ม = เกณฑ์ Adaptive ตัดขาว-ดำ</p>
        </div>
      </div>
    </div>

    <!-- STAGE 5 -->
    <div class="stage-box">
      <div class="stage-header">
        <h3>Stage 5: การถอดรหัส และตรวจสอบความถูกต้อง (1D Decoding &amp; Modulo-10 Checksum)</h3>
      </div>
      <p style="font-size:13px; color:var(--text-secondary); margin:4px 0 14px 0; line-height:1.5;">
        <b>เป้าหมาย:</b> แปลงสัญญาณขาว-ดำเป็น 95 โมดูลผ่าน Run-Length Encoding (RLE) และ Sub-pixel Resampling, ตรวจสอบ Guard Patterns (101 ซ้าย, 01010 กลาง, 101 ขวา), ถอดรหัสตัวเลข 13 หลักตามตาราง Parity (L/G/R), ทำ Majority Voting ระหว่าง 11 เส้นสแกน และยืนยันผลลัพธ์ด้วยสูตร Modulo-10 Checksum
      </p>
      <div style="padding:18px; background:var(--bg-subtle); border-radius:10px; border:1px solid var(--border); font-size:14px; line-height:1.7;">
        <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:14px; margin-bottom:14px;">
          <div><b>🔢 รหัส EAN-13 ที่ถอดได้:</b> <span id="tech-s5-code" style="font-family:'JetBrains Mono',monospace; font-size:18px; font-weight:800; color:var(--success);">--</span></div>
          <div><b>🛡️ สถานะ Checksum:</b> <span id="tech-s5-checksum" style="font-weight:700;">--</span></div>
          <div><b>🗳️ ผลโหวต 11 เส้นสแกน:</b> <span id="tech-s5-voting" style="font-weight:700;">--</span></div>
          <div><b>🌏 ประเทศต้นทาง (GS1):</b> <span id="tech-s5-country" style="font-weight:700;">--</span></div>
        </div>
        <div style="background:var(--bg-surface); padding:14px; border-radius:8px; border:1px solid var(--border); font-family:'JetBrains Mono',monospace; font-size:12px;">
          <p style="margin:0 0 8px 0; color:var(--text-muted); font-weight:600;">โครงสร้าง 95 โมดูลตามมาตรฐานสากล EAN-13:</p>
          <div style="display:flex; gap:4px; font-weight:700; text-align:center;">
            <span style="background:#fee2e2; color:#b91c1c; padding:6px 10px; border-radius:4px;">Start (101)</span>
            <span style="background:#dbeafe; color:#1d4ed8; padding:6px 16px; border-radius:4px; flex:1;">Left 6 Digits (42 modules)</span>
            <span style="background:#fef3c7; color:#b45309; padding:6px 10px; border-radius:4px;">Center (01010)</span>
            <span style="background:#dcfce7; color:#15803d; padding:6px 16px; border-radius:4px; flex:1;">Right 6 Digits (42 modules)</span>
            <span style="background:#fee2e2; color:#b91c1c; padding:6px 10px; border-radius:4px;">End (101)</span>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- VIEW 3: BENCHMARK VIEW -->
  <div id="view-bench" class="hidden">
    <div class="stage-box">
      <div class="stage-header">
        <h3>สรุปผลการทดสอบกับชุดภาพมาตรฐาน (Benchmark Summary)</h3>
      </div>
      <div style="display:flex; justify-content:center; margin:15px 0;">
        <img src="/outputs/benchmark_summary.png" style="max-width:100%; border-radius:10px; border:1px solid var(--border);" alt="Benchmark Chart">
      </div>
      <div style="padding:14px; background:var(--bg-subtle); border-radius:8px; font-size:14px; line-height:1.6;">
        <p>• <b>Localization Rate (การค้นหาตำแหน่ง):</b> 100% (Mean IoU = 0.893)</p>
        <p>• <b>Decoding Accuracy (ความถูกต้องของรหัส 13 หลัก):</b> 100% (ผ่านการตรวจสอบ Modulo-10 Checksum ทุกภาพในชุดทดสอบมาตรฐาน)</p>
        <p>• <b>กรณีศึกษาความล้มเหลว (Failure Cases):</b> มี 3 กรณีที่วิเคราะห์ไว้อย่างละเอียดตามเกณฑ์วิชา</p>
      </div>
    </div>
  </div>

  <!-- VIEW 4: CHEAT SHEET VIEW -->
  <div id="view-cheat" class="hidden">
    <div class="cheat-sheet-grid">
      <div class="qa-card">
        <div class="qa-question">❓ 1. ทำไมต้องใช้ Sobel |Gx| - |Gy|?</div>
        <div class="qa-answer">
          เพราะบาร์โค้ด 1 มิติประกอบด้วยแท่งแนวตั้งขนานกันแน่น ทำให้มีอนุพันธ์แนวนอน |Gx| สูงมาก แต่อย่างอื่นเช่นขอบกล่องหรือบรรทัดข้อความจะมีขอบแนวนอน |Gy| สูง การนำ |Gx| - |Gy| จึงตัดขอบแนวนอนทิ้งและเหลือเฉพาะแท่งบาร์โค้ด
        </div>
      </div>

      <div class="qa-card">
        <div class="qa-question">❓ 2. ทำไมต้องใช้ทั้ง Closing และ Opening?</div>
        <div class="qa-answer">
          <b>Closing (ขยายแล้วกัด):</b> ใช้ Structuring Element แนวนอน (เช่น 21x5) เพื่ออุดรอยต่อช่องว่างระหว่างแท่งบาร์โค้ดให้กลายเป็นก้อนสี่เหลี่ยมทึบก้อนเดียว<br>
          <b>Opening (กัดแล้วขยาย):</b> ใช้กำจัดเศษจุดเล็กๆ ตัวหนังสือ หรือสิ่งรบกวนรอบนอกทิ้งไป
        </div>
      </div>

      <div class="qa-card">
        <div class="qa-question">❓ 3. ทำไมต้องใช้ Hough Transform?</div>
        <div class="qa-answer">
          เพราะแท่งบาร์โค้ดเป็นเส้นตรงขนานกัน เมื่อผ่านสมการ Hough: &rho; = x cos &theta; + y sin &theta; มุม &theta; ของแท่งบาร์โค้ดจะได้รับคะแนนโหวตสูงสุดใน Accumulator เราจึงรู้มุมเอียงที่แน่นอนแล้วใช้ Affine Transform หมุนภาพให้ตั้งตรง 90° ได้อย่างแม่นยำ
        </div>
      </div>

      <div class="qa-card">
        <div class="qa-question">❓ 4. ทำไมต้องสแกนหลายเส้น (Multi-Scanlines)?</div>
        <div class="qa-answer">
          หากอ่านเพียงเส้นเดียว หากเส้นนั้นโดนรอยขีดข่วน คราบสกปรก หรือแสงสะท้อน จะทำให้ถอดรหัสล้มเหลว การยิง 11 เส้นสแกนแล้วนำผลลัพธ์ที่ผ่าน Checksum มาทำ Majority Voting ทำให้ระบบทนทานต่อรอยขีดข่วนได้สูงมาก
        </div>
      </div>

      <div class="qa-card">
        <div class="qa-question">❓ 5. ระบบมีจุดอ่อน หรือพังในกรณีไหนบ้าง? (Failure Cases)</div>
        <div class="qa-answer">
          1. <b>Motion Blur รุนแรง:</b> เมื่อกล้องสั่นไหวเกิน 25 พิกเซล ทำให้ความถี่สูงของแท่ง 1 โมดูล (4 พิกเซล) ละลายปนกันจนกู้คืนไม่ได้ (เกินขีดจำกัด Nyquist)<br>
          2. <b>วัตถุซี่แนวตั้งติดชิดบาร์โค้ด:</b> Morphological Closing จะดึงทั้งสองอย่างมารวมเป็นก้อนเดียวกัน (Merged Blob)<br>
          3. <b>สติกเกอร์หรือสิ่งกีดขวางปิดทับ Center Guard:</b> ทำให้ระบบไม่สามารถแบ่งซีกบาร์โค้ด 95 โมดูลได้
        </div>
      </div>

      <div class="qa-card">
        <div class="qa-question">❓ 6. รหัส EAN-13 ตรวจสอบความถูกต้องอย่างไร?</div>
        <div class="qa-answer">
          หลักที่ 13 คือ <b>Check Digit</b> คำนวณจาก 12 หลักแรกตามสูตร <code>(10 - (ผลรวมหลักคี่ + 3 x ผลรวมหลักคู่) mod 10) mod 10</code> หากตัวเลขที่อ่านได้คำนวณแล้วตรงกับหลักที่ 13 จึงจะถือว่าอ่านถูกต้อง 100%
        </div>
      </div>
    </div>
  </div>
</main>

<script>
let manifest = [];
let currentCustomB64 = null;

async function init() {
  const res = await fetch('/api/manifest');
  manifest = await res.json();
  loadSample('real_14_glade_can');
}

function switchView(viewName) {
  ['simple', 'tech', 'bench', 'cheat'].forEach(v => {
    document.getElementById('view-' + v).classList.add('hidden');
    document.getElementById('btn-tab-' + v).classList.remove('active');
  });
  document.getElementById('view-' + viewName).classList.remove('hidden');
  document.getElementById('btn-tab-' + viewName).classList.add('active');
}

function loadSample(sampleId) {
  currentCustomB64 = null;
  document.getElementById('uploadInput').value = '';
  
  const chips = document.querySelectorAll('.quick-chip');
  chips.forEach(c => {
    if (c.getAttribute('onclick').includes(sampleId)) {
      c.classList.add('active');
    } else {
      c.classList.remove('active');
    }
  });

  analyzeImage(sampleId, null);
}

function onUploadImage() {
  const file = document.getElementById('uploadInput').files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = function(e) {
    currentCustomB64 = e.target.result;
    const chips = document.querySelectorAll('.quick-chip');
    chips.forEach(c => c.classList.remove('active'));
    document.getElementById('dispFilename').textContent = file.name;
    analyzeImage(null, currentCustomB64);
  };
  reader.readAsDataURL(file);
}

async function analyzeImage(imageId, customB64) {
  document.getElementById('dispCode').textContent = 'กำลังประมวลผล...';
  document.getElementById('dispCode').style.color = 'var(--text-muted)';
  
  try {
    const res = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_id: imageId,
        custom_b64: customB64,
        params: {
          use_hough_deskew: true,
          binarization_mode: 'adaptive'
        }
      })
    });
    const data = await res.json();
    renderData(data);
  } catch (err) {
    console.error(err);
    document.getElementById('dispCode').textContent = 'เกิดข้อผิดพลาด';
  }
}

function renderData(data) {
  const s5 = data.stage5 || {};
  const isOk = Boolean(s5.success);
  const code = s5.code || 'อ่านไม่สำเร็จ (Unreadable)';
  
  const bannerCard = document.getElementById('cardResultStatus');
  const codeEl = document.getElementById('dispCode');
  codeEl.textContent = code;

  if (isOk) {
    bannerCard.className = 'res-card success-card';
    codeEl.style.color = 'var(--success)';
    document.getElementById('dispPill').className = 'pill pill-pass';
    const rMode = s5.recovery_mode ? ` · ${s5.recovery_mode}` : '';
    document.getElementById('dispPill').textContent = `✔ Checksum ถูกต้อง (${s5.symbology || 'EAN-13'}${rMode})`;
    
    let country = 'รหัสสากล';
    if (code.startsWith('885')) country = '🇹🇭 ประเทศไทย (รหัส 885)';
    else if (code.startsWith('978') || code.startsWith('979')) country = '📚 รหัสหนังสือสากล (ISBN)';
    document.getElementById('dispCountry').textContent = country;
  } else {
    bannerCard.className = 'res-card fail-card';
    codeEl.style.color = 'var(--danger)';
    document.getElementById('dispPill').className = 'pill pill-fail';
    document.getElementById('dispPill').textContent = '✖ ถอดรหัสไม่สำเร็จ';
    document.getElementById('dispCountry').textContent = s5.error || 'สัญญาณเสียหายหรือภาพเบลอเกินไป';
  }

  document.getElementById('dispAngle').textContent = `${data.stage3_meta.detected_angle_deg >= 0 ? '+' : ''}${data.stage3_meta.detected_angle_deg.toFixed(1)}°`;
  document.getElementById('dispScanlines').textContent = `${s5.valid_scanlines_count || 0} / ${s5.total_scanlines || 11}`;
  document.getElementById('dispTime').textContent = `${data.elapsed_ms} ms`;

  document.getElementById('mainResultImg').src = data.images.annotated;
  if (data.ground_truth) {
    document.getElementById('dispFilename').textContent = data.ground_truth.filename;
  }

  // Stage 1
  if (document.getElementById('tech-img-gray')) document.getElementById('tech-img-gray').src = data.images.gray;
  if (document.getElementById('tech-img-illum')) document.getElementById('tech-img-illum').src = data.images.illum_fixed;
  if (document.getElementById('tech-img-denoised')) document.getElementById('tech-img-denoised').src = data.images.denoised;
  // Stage 2
  if (document.getElementById('tech-img-gdiff')) document.getElementById('tech-img-gdiff').src = data.images.g_diff;
  if (document.getElementById('tech-img-closed')) document.getElementById('tech-img-closed').src = data.images.closed;
  if (document.getElementById('tech-img-opened')) document.getElementById('tech-img-opened').src = data.images.opened;
  // Stage 3
  if (document.getElementById('tech-img-hough')) document.getElementById('tech-img-hough').src = data.images.hough_vis;
  if (document.getElementById('tech-img-deskewed-clean')) document.getElementById('tech-img-deskewed-clean').src = data.images.deskewed_clean || data.images.deskewed_roi;
  // Stage 4
  if (document.getElementById('tech-img-deskewed-lines')) document.getElementById('tech-img-deskewed-lines').src = data.images.deskewed_lines || data.images.deskewed_roi;
  if (document.getElementById('tech-img-profile')) document.getElementById('tech-img-profile').src = data.images.profile_chart;

  // Stage 5 Diagnostics
  const s5_tech = data.stage5 || {};
  const codeTechEl = document.getElementById('tech-s5-code');
  if (codeTechEl) {
    codeTechEl.textContent = s5_tech.code || 'อ่านไม่ได้ (Failed)';
    codeTechEl.style.color = s5_tech.success ? 'var(--success)' : 'var(--danger)';
  }
  const checkTechEl = document.getElementById('tech-s5-checksum');
  if (checkTechEl) {
    checkTechEl.textContent = s5_tech.success ? '✅ ผ่าน (Valid Checksum)' : '❌ ล้มเหลว (Invalid / Unmatched)';
    checkTechEl.style.color = s5_tech.success ? 'var(--success)' : 'var(--danger)';
  }
  const voteTechEl = document.getElementById('tech-s5-voting');
  if (voteTechEl) {
    voteTechEl.textContent = `${s5_tech.valid_scanlines_count || 0} / ${s5_tech.total_scanlines || 11} เส้นสแกนเห็นพ้อง`;
  }
  const countryTechEl = document.getElementById('tech-s5-country');
  if (countryTechEl) {
    let cName = '--';
    if (s5_tech.code) {
      if (s5_tech.code.startsWith('885')) cName = '🇹🇭 ประเทศไทย (Thailand)';
      else if (s5_tech.code.startsWith('978') || s5_tech.code.startsWith('979')) cName = '📚 รหัสหนังสือสากล (ISBN)';
      else cName = '🌐 รหัสสากล (International)';
    }
    countryTechEl.textContent = cName;
  }
}

window.onload = init;
</script>
</body>
</html>
"""


class StudioHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            content = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        elif parsed.path == "/api/manifest":
            content = json.dumps(load_manifest()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        elif parsed.path.startswith("/outputs/"):
            rel = parsed.path.lstrip("/")
            local_path = os.path.join(PROJECT_DIR, rel)
            if os.path.exists(local_path) and os.path.isfile(local_path):
                self.send_response(200)
                if local_path.endswith(".png"):
                    self.send_header("Content-Type", "image/png")
                self.end_headers()
                with open(local_path, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, "File not found")
        else:
            self.send_error(404, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/analyze":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            params = req.get("params", {})
            custom_b64 = req.get("custom_b64")
            image_id = req.get("image_id")

            gt_item = None
            bgr = None

            if custom_b64:
                header, encoded = (
                    custom_b64.split(",", 1) if "," in custom_b64 else ("", custom_b64)
                )
                buf = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
                bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            else:
                manifest = load_manifest()
                gt_item = next((x for x in manifest if x["id"] == image_id), None)
                if gt_item is None and manifest:
                    gt_item = manifest[0]

                if gt_item:
                    img_path = os.path.join(PROJECT_DIR, "test_images", gt_item["rel_path"])
                    if os.path.exists(img_path):
                        bgr = cv2.imread(img_path)

            if bgr is None:
                self.send_error(400, "Image could not be loaded")
                return

            result = execute_single_analysis(bgr, params, gt_item)
            resp_bytes = json.dumps(result).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)
        else:
            self.send_error(404, "Unknown endpoint")


def run_server(port: int = 8050) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), StudioHandler)
    url = f"http://127.0.0.1:{port}"
    print("=" * 68)
    print(f"  ICE415 1D Barcode Studio Running at: {url}")
    print("  Press Ctrl+C in terminal to stop.")
    print("=" * 68)
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    run_server()
