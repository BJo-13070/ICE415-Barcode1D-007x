import base64
import json
import os
import subprocess
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qrcode

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
REPO_URL = "https://github.com/BJo-13070/ICE415-Barcode1D-007x"
EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
from src.pipeline import BarcodePipeline, PipelineConfig


def b64_img(path: str) -> str:
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("ascii")
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"
    return f"data:{mime};base64,{data}"


def generate_qr(out_path: str) -> None:
    qr = qrcode.QRCode(
        version=2,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=12,
        border=2,
    )
    qr.add_data(REPO_URL)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f172a", back_color="#ffffff")
    img.save(out_path)

    # Verify with OpenCV QRCodeDetector
    det = cv2.QRCodeDetector()
    arr = cv2.imread(out_path)
    val, _, _ = det.detectAndDecode(arr)
    if val != REPO_URL:
        raise RuntimeError(f"QR verification failed: expected {REPO_URL}, got {val!r}")
    print(f"Verified QR code -> {val}")


def render_html_to_pdf(html_path: str, pdf_path: str) -> None:
    url = "file:///" + os.path.abspath(html_path).replace("\\", "/")
    cmd = [
        EDGE_EXE,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={os.path.abspath(pdf_path)}",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not os.path.exists(pdf_path):
        raise RuntimeError(f"Edge PDF render failed ({res.returncode}): {res.stderr}\n{res.stdout}")
    print(f"Rendered PDF: {pdf_path}")


def generate_poster_portrait_figures(data: dict) -> dict:
    """Generate dedicated portrait-aspect poster figures without altering landscape report figures."""
    test_dir = os.path.join(BASE_DIR, "test_images")
    with open(os.path.join(test_dir, "ground_truth.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    slate = "#1e293b"
    teal = "#0d9488"
    amber = "#d97706"

    # 1. 3x2 Portrait Real Sample Grid
    p_grid = os.path.join(OUT_DIR, "poster_v_grid_3x2.png")
    picks = [
        ("real_14_glade_can", "1. Raw S25 Ultra (90° Curved)"),
        ("real_13_pink_pouch", "2. Raw S25 Ultra (Cluttered Tilt)"),
        ("real_02_spray_bottle", "3. Raw Photo (Dark Background)"),
        ("rnoise_04_gauss70", "4. Heavy ISO Noise (sigma=70)"),
        ("rbroken_03_3bar_vert", "5. Broken Barcode (3 Bars Cut)"),
        ("rshadow_02_glare_spot", "6. Specular Glare & Shadow"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(8.0, 10.6), dpi=240)
    fig.patch.set_facecolor("#ffffff")
    for ax, (item_id, title) in zip(axes.flat, picks):
        item = next(m for m in manifest if m["id"] == item_id)
        im = cv2.imread(os.path.join(test_dir, item["rel_path"]))
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        bx, by, bw, bh = item["ground_truth_bbox"]
        cv2.rectangle(rgb, (bx, by), (bx + bw, by + bh), (13, 148, 136), max(4, int(max(rgb.shape[:2]) / 260)))
        ax.imshow(rgb)
        ax.set_title(title, fontsize=13, fontweight="bold", color=slate, pad=5)
        ax.axis("off")
    plt.tight_layout(pad=0.8)
    plt.savefig(p_grid, facecolor="#ffffff")
    plt.close(fig)

    # 2. 3x2 Portrait Step-by-Step Pipeline Output (same broken-3-bar image)
    p_steps = os.path.join(OUT_DIR, "poster_v_steps_3x2.png")
    item_s = next(m for m in manifest if m["id"] == "rbroken_03_3bar_vert")
    bgr_s = cv2.imread(os.path.join(test_dir, item_s["rel_path"]))
    res = BarcodePipeline(PipelineConfig()).run(bgr_s)

    fig, axes = plt.subplots(3, 2, figsize=(8.4, 9.2), dpi=240)
    fig.patch.set_facecolor("#ffffff")

    ax = axes[0, 0]
    ax.imshow(cv2.cvtColor(res["annotated"], cv2.COLOR_BGR2RGB))
    ax.set_title("1. Input + Coarse-to-Fine Box", fontsize=12.5, fontweight="bold", color=slate)
    ax.axis("off")

    ax = axes[0, 1]
    ax.imshow(res["stage2"]["g_diff"], cmap="viridis")
    ax.set_title("2. Structure Tensor Coherency", fontsize=12.5, fontweight="bold", color=teal)
    ax.axis("off")

    ax = axes[1, 0]
    ax.imshow(res["stage2"]["opened"], cmap="gray")
    ax.set_title("3. Morph Clean + CCA Filter", fontsize=12.5, fontweight="bold", color=teal)
    ax.axis("off")

    ax = axes[1, 1]
    ax.imshow(cv2.cvtColor(res["stage3"]["hough_vis"], cv2.COLOR_BGR2RGB))
    ang = res["stage3"]["detected_angle_deg"]
    ax.set_title(f"4. 0-360° Align + Hough ({ang:+.1f}°)", fontsize=12.5, fontweight="bold", color=teal)
    ax.axis("off")

    ax = axes[2, 0]
    dvis = cv2.cvtColor(res["stage3"]["deskewed_roi"], cv2.COLOR_GRAY2RGB)
    dw = dvis.shape[1]
    for st in res["stage4"]["strips"]:
        cv2.line(dvis, (0, st["y_center"]), (dw, st["y_center"]), (13, 148, 136), 1)
    ax.imshow(dvis)
    ax.set_title("5. Vertical Denoise + 21 Lines", fontsize=12.5, fontweight="bold", color=teal)
    ax.axis("off")

    ax = axes[2, 1]
    prof = res["stage4"]["primary_profile"]
    thr = res["stage4"]["primary_thresh"]
    bin1 = res["stage4"]["primary_binary"]
    xs = np.arange(len(prof))
    ax.plot(xs, prof, color="#0284c7", lw=1.3, label="1D Signal f(x)")
    ax.plot(xs, thr, color=amber, lw=1.3, ls="--", label="Adaptive T(x)")
    ax.fill_between(xs, 0, 255, where=(bin1 == 1), color=teal, alpha=0.18)
    ax.set_ylim(0, 260)
    ax.set_xlim(0, max(10, len(prof)))
    code = res["stage5"].get("code", "-")
    rmode = res["stage5"].get("recovery_mode", "-")
    ax.set_title(f"6. Decoded: {code} ({rmode})", fontsize=12, fontweight="bold", color=teal)
    ax.tick_params(labelsize=9)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout(pad=0.9)
    plt.savefig(p_steps, facecolor="#ffffff")
    plt.close(fig)

    # 3. 2x1 Stacked Portrait Parameter Study
    p_param = os.path.join(OUT_DIR, "poster_v_param_2x1.png")
    studies = data["parameter_studies"]
    sp = data["speed_ablation"]
    ot = data["ours_summary"]["test"]
    bt = data["baseline_summary"]["test"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.8, 8.2), dpi=250)
    fig.patch.set_facecolor("#ffffff")

    bars = studies["missing_bars"]["bars"]
    b_bar = studies["missing_bars"]["baseline_acc"]
    o_bar = studies["missing_bars"]["ours_acc"]
    ax1.plot(bars, b_bar, marker="s", lw=2.6, ms=7, color="#64748b", ls="--", label="Baseline (Otsu, 1-line)")
    ax1.plot(bars, o_bar, marker="o", lw=3.2, ms=8, color=amber, label="Ours (3-Tier Recovery)")
    ax1.fill_between(bars, b_bar, o_bar, color=amber, alpha=0.12)
    for x, y in zip(bars, o_bar):
        ax1.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=11, fontweight="bold", color=slate)
    ax1.set_title("A. Broken Barcode Recovery (Missing 0–5 Bars)", fontsize=13.5, fontweight="bold", color=slate, pad=8)
    ax1.set_xlabel("Missing Vertical Bars (Modules)", fontsize=11.5, fontweight="bold", color=slate)
    ax1.set_ylabel("Exact Decode Rate (%)", fontsize=11.5, fontweight="bold", color=slate)
    ax1.set_ylim(-5, 118)
    ax1.set_xticks(bars)
    ax1.tick_params(labelsize=11)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower left", fontsize=11)

    sigs = studies["gaussian_noise"]["sigma"]
    b_noi = studies["gaussian_noise"]["baseline_acc"]
    o_noi = studies["gaussian_noise"]["ours_acc"]
    ax2.plot(sigs, b_noi, marker="s", lw=2.6, ms=7, color="#64748b", ls="--", label="Baseline")
    ax2.plot(sigs, o_noi, marker="o", lw=3.2, ms=8, color=teal, label="Ours (Vertical Denoise + Fusion)")
    ax2.fill_between(sigs, b_noi, o_noi, color=teal, alpha=0.12)
    for x, y in zip(sigs, o_noi):
        ax2.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=11, fontweight="bold", color=slate)
    ax2.set_title("B. Gaussian Noise Robustness (sigma = 0 to 80)", fontsize=13.5, fontweight="bold", color=slate, pad=8)
    ax2.set_xlabel("Noise Std Dev (sigma)", fontsize=11.5, fontweight="bold", color=slate)
    ax2.set_ylabel("Exact Decode Rate (%)", fontsize=11.5, fontweight="bold", color=slate)
    ax2.set_ylim(-5, 118)
    ax2.set_xticks(sigs)
    ax2.tick_params(labelsize=11)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=11)

    fig.suptitle(
        f"9MP Speedup: {sp['mean_no_coarse_ms']:.0f} → {sp['mean_coarse_ms']:.0f} ms ({sp['speedup_x']:.1f}x) | Test: {bt['decoding_acc']:.1f}% → {ot['decoding_acc']:.1f}%",
        fontsize=13,
        fontweight="bold",
        color=amber,
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955], h_pad=1.6)
    plt.savefig(p_param, facecolor="#ffffff")
    plt.close(fig)

    return {"v_grid": p_grid, "v_steps": p_steps, "v_study": p_param}


def build_poster_html(data: dict, imgs: dict) -> str:
    bt = data["baseline_summary"]["test"]
    ot = data["ours_summary"]["test"]
    bd = data["baseline_summary"]["dev"]
    od = data["ours_summary"]["dev"]
    sp = data["speed_ablation"]
    sb = data["parameter_studies"]["missing_bars"]
    sn = data["parameter_studies"]["gaussian_noise"]

    ours_rows = data["ours_results"]
    base_rows = data["baseline_results"]

    def cat_count(ck: str):
        oo = [r for r in ours_rows if r["category"] == ck and not r["is_failure_case"]]
        bo = [r for r in base_rows if r["category"] == ck and not r["is_failure_case"]]
        return len(oo), sum(r["decoded_ok"] for r in bo), sum(r["decoded_ok"] for r in oo)

    c0_n, c0_b, c0_o = cat_count("00_real_samples")
    c2_n, c2_b, c2_o = cat_count("02_real_heavy_noise")
    c3_n, c3_b, c3_o = cat_count("03_real_broken_1to4bars")
    c4_n, c4_b, c4_o = cat_count("04_real_shadow_and_skew")

    # Template minimum font sizes (A0 portrait 841mm x 1189mm):
    # Title >= 60pt (72pt), Header >= 32pt (34pt), EN >= 21pt (22pt), TH >= 19pt (20pt), Caption >= 18pt (18pt), Ref >= 16pt (17pt)
    return f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8">
<title>ICE415 Poster — Team 007x</title>
<style>
  @page {{
    size: 841mm 1189mm;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  html, body {{
    width: 841mm;
    height: 1189mm;
    overflow: hidden;
    background: #F1F5F9;
    font-family: 'Segoe UI', 'Leelawadee UI', 'Tahoma', sans-serif;
    color: #0F172A;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .poster {{
    width: 841mm;
    height: 1189mm;
    padding: 13mm 14mm 12mm 14mm;
    display: flex;
    flex-direction: column;
    gap: 9mm;
  }}

  /* HEADER BANNER */
  .banner {{
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 65%, #0F3A4A 100%);
    color: #FFFFFF;
    border-radius: 7mm;
    padding: 10mm 14mm;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12mm;
    border-bottom: 3.5mm solid #0D9488;
  }}
  .banner-left {{
    flex: 1;
  }}
  .course-pill {{
    display: inline-block;
    background: rgba(13, 148, 136, 0.25);
    border: 0.7mm solid #2DD4BF;
    color: #5EEAD4;
    font-size: 21pt;
    font-weight: 700;
    padding: 2mm 6mm;
    border-radius: 999px;
    margin-bottom: 4.5mm;
    letter-spacing: 0.3pt;
  }}
  .poster-title {{
    font-size: 70pt;
    line-height: 1.07;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 3.5mm;
  }}
  .poster-subtitle {{
    font-size: 24pt;
    line-height: 1.3;
    color: #CBD5E1;
    font-weight: 500;
    margin-bottom: 5mm;
  }}
  .authors-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 8mm;
    font-size: 22pt;
    color: #F8FAFC;
    font-weight: 600;
  }}
  .authors-bar span {{
    color: #CBD5E1;
    font-weight: 400;
  }}
  .banner strong {{
    color: #FFFFFF;
  }}
  .qr-box {{
    background: #FFFFFF;
    border-radius: 5mm;
    padding: 4.5mm;
    text-align: center;
    width: 66mm;
    flex-shrink: 0;
    border: 1mm solid #2DD4BF;
  }}
  .qr-box img {{
    width: 52mm;
    height: 52mm;
    display: block;
    margin: 0 auto 2mm auto;
  }}
  .qr-box .qr-lbl {{
    font-size: 18pt;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
  }}

  /* 3-COLUMN GRID + BOTTOM PANEL 8 */
  .columns {{
    flex: 1;
    display: grid;
    grid-template-columns: 0.96fr 1.08fr 0.98fr;
    gap: 7.5mm;
    min-height: 0;
  }}
  .col {{
    display: flex;
    flex-direction: column;
    gap: 7mm;
    min-height: 0;
  }}

  /* TEMPLATE-STYLE PANELS */
  .panel {{
    background: #FFFFFF;
    border-radius: 4.5mm;
    border: 0.6mm solid #CBD5E1;
    box-shadow: 0 1.5mm 4mm rgba(15, 23, 42, 0.05);
    overflow: hidden;
    display: flex;
    flex-direction: column;
    padding: 5.5mm 6.5mm;
    gap: 4mm;
  }}
  .p-slate {{ border-top: 2.2mm solid #1E293B; }}
  .p-teal {{ border-top: 2.2mm solid #0D9488; }}
  .p-purple {{ border-top: 2.2mm solid #6D28D9; }}
  .p-amber {{ border-top: 2.2mm solid #D97706; }}
  .p-red {{ border-top: 2.2mm solid #DC2626; }}

  .tpl-head {{
    display: flex;
    align-items: center;
    gap: 3mm;
    padding-bottom: 2.5mm;
    border-bottom: 0.5mm solid #E2E8F0;
  }}
  .num-badge {{
    width: 11mm;
    height: 11mm;
    border-radius: 50%;
    color: #FFFFFF;
    font-size: 22pt;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }}
  .bg-slate {{ background: #1E293B; }}
  .bg-teal {{ background: #0D9488; }}
  .bg-purple {{ background: #6D28D9; }}
  .bg-amber {{ background: #D97706; }}
  .bg-red {{ background: #DC2626; }}

  .tpl-titles {{
    display: flex;
    flex-direction: column;
    line-height: 1.08;
  }}
  .tpl-en {{
    font-size: 34pt;
    font-weight: 800;
  }}
  .c-slate {{ color: #1E293B; }}
  .c-teal {{ color: #0F766E; }}
  .c-purple {{ color: #6D28D9; }}
  .c-amber {{ color: #B45309; }}
  .c-red {{ color: #DC2626; }}
  .tpl-th {{
    font-size: 21pt;
    font-weight: 600;
    color: #475569;
    margin-top: 0.8mm;
  }}
  .tpl-tag {{
    margin-left: auto;
    font-size: 17pt;
    font-weight: 700;
    padding: 1mm 3mm;
    border-radius: 999px;
    background: #F1F5F9;
    color: #334155;
    border: 0.4mm solid #CBD5E1;
    white-space: nowrap;
  }}

  .fig-group {{
    display: flex;
    flex-direction: column;
    gap: 2.2mm;
  }}
  p, li {{
    font-size: 23.5pt;
    line-height: 1.3;
    color: #1E293B;
  }}
  .th {{
    font-size: 21.5pt;
    line-height: 1.32;
  }}
  ul {{
    padding-left: 6.5mm;
    display: flex;
    flex-direction: column;
    gap: 2.4mm;
  }}
  strong {{
    color: #0F172A;
  }}
  code {{
    background: #E2E8F0;
    padding: 0.2mm 1.5mm;
    border-radius: 1mm;
    font-family: Consolas, monospace;
    font-size: 0.92em;
    color: #0F172A;
  }}
  .caption {{
    font-size: 19.5pt;
    color: #475569;
    line-height: 1.24;
    text-align: center;
    font-weight: 600;
  }}

  /* FIGURES */
  .fig-wrap {{
    border: 0.5mm solid #CBD5E1;
    border-radius: 3mm;
    padding: 2mm;
    background: #FFFFFF;
    text-align: center;
  }}
  .fig-wrap img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 1.8mm;
  }}

  /* HORIZONTAL PIPELINE DIAGRAM */
  .pipe-diagram {{
    display: flex;
    align-items: stretch;
    gap: 1.5mm;
    background: #F0FDFA;
    border: 0.6mm solid #5EEAD4;
    border-radius: 3mm;
    padding: 3mm 2.5mm;
  }}
  .p-node {{
    flex: 1;
    background: #FFFFFF;
    border: 0.5mm solid #0D9488;
    border-radius: 2mm;
    padding: 2mm 1.5mm;
    text-align: center;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .p-node .pn-k {{
    font-size: 19pt;
    font-weight: 800;
    color: #0F766E;
    line-height: 1.12;
  }}
  .p-node .pn-v {{
    font-size: 19pt;
    color: #334155;
    line-height: 1.15;
    margin-top: 0.6mm;
  }}
  .p-arr {{
    display: flex;
    align-items: center;
    font-size: 24pt;
    font-weight: 800;
    color: #0D9488;
  }}

  /* METHOD BULLETS */
  .method-list {{
    display: flex;
    flex-direction: column;
    gap: 2.2mm;
  }}
  .m-item {{
    background: #F8FAFC;
    border-left: 2.2mm solid #0D9488;
    padding: 2.4mm 3.8mm;
    border-radius: 1.8mm;
    font-size: 22pt;
    line-height: 1.24;
  }}

  /* TABLES */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 21pt;
  }}
  th, td {{
    border: 0.5mm solid #CBD5E1;
    padding: 2.5mm 3.2mm;
    text-align: center;
    line-height: 1.2;
  }}
  th {{
    background: #1E293B;
    font-weight: 800;
    color: #FFFFFF;
  }}
  td.left, th.left {{
    text-align: left;
  }}
  .row-ours {{
    background: #FEF3C7;
    font-weight: 800;
  }}
  .tick-yes {{
    color: #6D28D9;
    font-weight: 800;
    font-size: 24pt;
  }}
  .tick-no {{
    color: #94A3B8;
    font-size: 24pt;
  }}
  .note-box {{
    background: #F8FAFC;
    border: 0.5mm solid #CBD5E1;
    border-radius: 2.5mm;
    padding: 3mm 4mm;
  }}
  .callout-amber {{
    background: #FFFBEB;
    border: 0.6mm solid #FCD34D;
    border-radius: 2.5mm;
    padding: 2.8mm 4mm;
  }}
  .callout-purple {{
    background: #F5F3FF;
    border: 0.6mm solid #C4B5FD;
    border-radius: 2.5mm;
    padding: 3mm 4mm;
  }}
  .callout-red {{
    background: #FEF2F2;
    border: 0.6mm solid #FCA5A5;
    border-radius: 2.5mm;
    padding: 3mm 4mm;
  }}
  .panel-bottom {{
    flex: 0 0 auto;
    padding: 4.5mm 6.5mm;
    gap: 2.2mm;
  }}
  .refs-line {{
    font-size: 18pt;
    line-height: 1.3;
    color: #334155;
  }}
</style>
</head>
<body>
<div class="poster">

  <!-- TOP HEADER -->
  <header class="banner">
    <div class="banner-left">
      <div class="course-pill">ICE415: Introduction to Image Processing · TEAM 007x · KMUTT</div>
      <div class="poster-title">Fast 360° Noise- &amp; Damage-Tolerant 1D Barcode Decoding</div>
      <div class="poster-subtitle">ระบบตรวจจับและถอดรหัสบาร์โค้ด 1 มิติ ด้วยการประมวลผลภาพดิจิทัลเชิงคลาสสิก สำหรับภาพถ่ายความละเอียด 9MP ที่มีสัญญาณรบกวน รอยฉีกขาด 1–4 เส้น และมุมเอียงหลายทิศทาง</div>
      <div class="authors-bar">
        <div><strong>Korndanai Pongsuparn</strong> <span>(66080502216 · กรณ์ดนัย ป้องสุพรรณ)</span></div>
        <div><strong>Kampanart Suangtho</strong> <span>(66080502218 · กัมปนาท สวงโท)</span></div>
        <div><span>Faculty of Industrial Education and Technology (Computer), KMUTT</span></div>
      </div>
    </div>
    <div class="qr-box">
      <img src="{imgs['qr']}" alt="GitHub QR Code">
      <div class="qr-lbl">Scan for Code<br>&amp; Repro Scripts</div>
    </div>
  </header>

  <!-- MAIN 3-COLUMN LAYOUT (TEMPLATE PANELS 1-7) -->
  <main class="columns">

    <!-- COLUMN 1: PANEL 1 & PANEL 2 -->
    <section class="col">
      <!-- PANEL 1 -->
      <div class="panel p-slate" style="flex: 0 0 auto;">
        <div class="tpl-head">
          <div class="num-badge bg-slate">1</div>
          <div class="tpl-titles">
            <div class="tpl-en c-slate">Problem &amp; Motivation</div>
            <div class="tpl-th">ปัญหาและเหตุผล</div>
          </div>
          <span class="tpl-tag">Overview</span>
        </div>
        <p><strong>Input:</strong> A 9MP smartphone photograph (<code>2252×4000</code> px) containing a skewed, noisy, or partially damaged 1D barcode. <strong>Output:</strong> Localized bounding region and a checksum-verified 13-digit EAN-13/UPC-A code (or a safe rejection).</p>
        <p class="th"><strong>Motivation:</strong> In retail checkout and warehouse inventory, manual entry of 13-digit codes when damaged or tilted labels fail to scan reduces throughput and introduces human transcription errors (ในงานคลังสินค้าและจุดชำระเงิน การกรอกรหัส 13 หลักด้วยตนเองเมื่อบาร์โค้ดชำรุดหรือเอียงทำให้เกิดความล่าช้าและความผิดพลาดได้ง่าย).</p>
      </div>

      <!-- PANEL 2 -->
      <div class="panel p-slate" style="flex: 1;">
        <div class="tpl-head">
          <div class="num-badge bg-slate">2</div>
          <div class="tpl-titles">
            <div class="tpl-en c-slate">Dataset &amp; Ground Truth</div>
            <div class="tpl-th">ชุดข้อมูลและข้อมูลเฉลยอ้างอิง</div>
          </div>
          <span class="tpl-tag">50 Images (18/32)</span>
        </div>
        <div class="fig-group">
          <div class="fig-wrap">
            <img src="{imgs['v_grid']}" alt="3x2 Real Sample Images">
          </div>
          <div class="caption">Fig 1. Representative 3×2 sample set: untouched Samsung Galaxy S25 Ultra photographs (90° orientation, cluttered background, low illumination) and native 1:1 resolution variants with Gaussian noise (σ = 70), 3-bar erasure, and specular glare.</div>
        </div>

        <table>
          <tr>
            <th class="left" style="width: 34%;">Property</th>
            <th class="left">Specification</th>
          </tr>
          <tr>
            <td class="left"><strong>Total Images</strong></td>
            <td class="left"><strong>50</strong> (≥ 40 required): 16 raw photos + 34 native <code>1040×1040</code> crops</td>
          </tr>
          <tr>
            <td class="left"><strong>Capture Device</strong></td>
            <td class="left">Samsung Galaxy S25 Ultra (<code>2252×4000</code> px) &amp; mobile camera</td>
          </tr>
          <tr>
            <td class="left"><strong>Illumination</strong></td>
            <td class="left">Indoor ambient lighting, specular reflection, diagonal shadow, low-light ISO</td>
          </tr>
          <tr>
            <td class="left"><strong>Ground Truth</strong></td>
            <td class="left">Annotated by both team members (~2 hours): 13-digit verification, Mod-10 validation &amp; tight bbox</td>
          </tr>
          <tr>
            <td class="left"><strong>Data Partition</strong></td>
            <td class="left"><strong>18 Dev</strong> (parameter tuning) / <strong>32 Held-out Test</strong> (final evaluation)</td>
          </tr>
        </table>

        <div class="note-box">
          <p class="th"><strong>Ground Truth &amp; Image Ownership:</strong> All 16 source photographs were captured directly by Team 007x without external or third-party datasets. Both members independently verified the Modulo-10 check digits and bounding coordinates prior to splitting the Dev and Held-out Test sets.</p>
        </div>
      </div>
    </section>

    <!-- COLUMN 2: PANEL 3 & PANEL 4 -->
    <section class="col">
      <!-- PANEL 3 (TEAL = METHOD) -->
      <div class="panel p-teal" style="flex: 1;">
        <div class="tpl-head">
          <div class="num-badge bg-teal">3</div>
          <div class="tpl-titles">
            <div class="tpl-en c-teal">Method</div>
            <div class="tpl-th">ระเบียบวิธีดำเนินงาน (การประมวลผลภาพดิจิทัลเชิงคลาสสิก)</div>
          </div>
        </div>

        <!-- PIPELINE DIAGRAM -->
        <div class="pipe-diagram">
          <div class="p-node"><div class="pn-k">Input</div><div class="pn-v">9MP Image</div></div>
          <div class="p-arr">→</div>
          <div class="p-node"><div class="pn-k">S1 · Scale</div><div class="pn-v">1100px + MAD</div></div>
          <div class="p-arr">→</div>
          <div class="p-node"><div class="pn-k">S2 · Tensor</div><div class="pn-v">360° + Sobel</div></div>
          <div class="p-arr">→</div>
          <div class="p-node"><div class="pn-k">S3 · Align</div><div class="pn-v">Normal + Hough</div></div>
          <div class="p-arr">→</div>
          <div class="p-node"><div class="pn-k">S4 · Denoise</div><div class="pn-v">1×k<sub>v</sub> + 21 Lines</div></div>
          <div class="p-arr">→</div>
          <div class="p-node"><div class="pn-k">S5 · Decode</div><div class="pn-v">LUT + Mod-10</div></div>
        </div>

        <!-- STEP-BY-STEP IMAGES -->
        <div class="fig-group">
          <div class="fig-wrap">
            <img src="{imgs['v_steps']}" alt="Step-by-Step Pipeline Output">
          </div>
          <div class="caption">Fig 2. Intermediate visualization on the same 3-bar damaged sample (<code>rbroken_03_3bar_vert</code>): Coarse ROI localization → Structure Tensor coherency → Morphological CCA → Hough alignment → Vertical filtering across 21 scanlines → Mod-10 erasure solution yielding <strong>8854060607011</strong>.</div>
        </div>

        <!-- 1-LINE REASONS & SETTLED PARAMETERS -->
        <div class="method-list">
          <div class="m-item"><strong>S1 Coarse-to-Fine Scaling (<code>max_loc_dim = 1100</code>, MAD guard):</strong> Reduces localization complexity while retaining full-resolution crops for decoding, accelerating 9MP processing by {sp['speedup_x']:.1f}× ({sp['mean_no_coarse_ms']:.1f} → {sp['mean_coarse_ms']:.1f} ms).</div>
          <div class="m-item"><strong>S2 Structure Tensor (<code>σ<sub>w</sub></code> + Sobel bridge):</strong> Quantifies 360° directional coherency and suppresses 2D patterns (QR/text), whereas <code>|Gx|−|Gy|</code> fails on 45° and 90° orientations.</div>
          <div class="m-item"><strong>S3 Bar-Normal &amp; Hough Deskew (<code>±18°</code>):</strong> Aligns via ½ atan2(2J<sub>xy</sub>, J<sub>xx</sub>−J<sub>yy</sub>) rather than raw contour boxes to ensure orthogonal scanline sampling.</div>
          <div class="m-item"><strong>S4 Vertical-Only Filtering (<code>1×k<sub>v</sub></code>, <code>21</code> scanlines):</strong> Attenuates noise via 25/50/75% order-statistic fusion without blurring narrow 1T horizontal bar transitions, unlike isotropic 2D Gaussian filtering.</div>
          <div class="m-item"><strong>S5 Vectorized LUT &amp; 3-Tier Recovery:</strong> Employs Center-Guard <code>01010</code> anchoring, algebraic Mod-10 inversion (<code>gcd(3,10) = 1</code>), and a physical tear consistency check to maintain 0 false positives. Parameters were tuned strictly on the 18-image Dev split.</div>
        </div>
      </div>

      <!-- PANEL 4 (PURPLE = OUR OWN TWIST) -->
      <div class="panel p-purple" style="flex: 0 0 auto;">
        <div class="tpl-head">
          <div class="num-badge bg-purple">4</div>
          <div class="tpl-titles">
            <div class="tpl-en c-purple">Our Own Twist</div>
            <div class="tpl-th">แนวคิดริเริ่มและข้อได้เปรียบหลัก</div>
          </div>
          <span class="tpl-tag">Creativity Criteria</span>
        </div>

        <div class="callout-purple">
          <p>We claim <strong>F2 (+4)</strong>, <strong>F3 (+3)</strong>, and <strong>F4 (+3)</strong>: integrating anisotropic vertical denoising with Center-Guard anchoring and unique Modulo-10 algebraic recovery decodes 1–4 bar erasures where baseline Otsu thresholding yields <code>0%</code> (<strong>F2</strong>), evaluated on an original 50-image Samsung S25 Ultra dataset with physical tears and ISO grain (<strong>F3</strong>). We systematically benchmark Baseline against our proposed pipeline on 32 held-out Test images alongside a 9MP localization speedup ablation (<code>{sp['speedup_x']:.1f}×</code>, <code>0 FP</code>) (<strong>F4</strong>).</p>
        </div>

        <table>
          <tr>
            <th class="left">Claim</th>
            <th style="width: 14%;">Tick</th>
            <th style="width: 14%;">Bonus</th>
          </tr>
          <tr>
            <td class="left"><strong>F1</strong> · unusual but genuinely useful problem</td>
            <td class="tick-no">☐</td>
            <td>+4</td>
          </tr>
          <tr>
            <td class="left"><strong>F2</strong> · a trick that makes the hard part easy</td>
            <td class="tick-yes">☑</td>
            <td><strong>+4</strong></td>
          </tr>
          <tr>
            <td class="left"><strong>F3</strong> · a deliberately hard dataset</td>
            <td class="tick-yes">☑</td>
            <td><strong>+3</strong></td>
          </tr>
          <tr>
            <td class="left"><strong>F4</strong> · a rigorous comparison of two methods</td>
            <td class="tick-yes">☑</td>
            <td><strong>+3</strong></td>
          </tr>
        </table>
      </div>
    </section>

    <!-- COLUMN 3: PANEL 5, PANEL 6, PANEL 7 -->
    <section class="col">
      <!-- PANEL 5 (AMBER = QUANTITATIVE RESULTS) -->
      <div class="panel p-amber" style="flex: 1;">
        <div class="tpl-head">
          <div class="num-badge bg-amber">5</div>
          <div class="tpl-titles">
            <div class="tpl-en c-amber">Quantitative Results</div>
            <div class="tpl-th">ผลเชิงตัวเลข (Held-Out Test Only · n=32)</div>
          </div>
        </div>

        <table>
          <tr>
            <th class="left">Method (Held-out Test)</th>
            <th>Exact Decode Acc</th>
            <th>Loc Acc (IoU≥0.45)</th>
            <th>Checksum Integrity</th>
            <th>9MP Speed (3× S25U)</th>
          </tr>
          <tr>
            <td class="left">Baseline (Otsu, 1-line)</td>
            <td>{bt['decoding_acc']:.1f}%</td>
            <td>{bt['localization_acc']:.1f}%</td>
            <td>{bt['checksum_integrity']:.0f}% ({bt['false_positives']} FP)</td>
            <td>{sp['mean_no_coarse_ms']:.1f} ms (Full-Res)</td>
          </tr>
          <tr class="row-ours">
            <td class="left">Ours (Team 007x)</td>
            <td>{ot['decoding_acc']:.1f}%</td>
            <td>{ot['localization_acc']:.1f}%</td>
            <td>{ot['checksum_integrity']:.0f}% ({ot['false_positives']} FP)</td>
            <td>{sp['mean_coarse_ms']:.1f} ms ({sp['speedup_x']:.1f}× Faster)</td>
          </tr>
        </table>

        <div class="fig-group">
          <div class="fig-wrap">
            <img src="{imgs['v_study']}" alt="Parameter Studies">
          </div>
          <div class="caption">Fig 3. Controlled parameter evaluations across 4 source images: (A) Vertical bar erasure of 0–5 modules (Proposed <code>[100, 75, 75, 50, 25, 0]%</code> vs Baseline <code>[25, 0, 0, 0, 0, 0]%</code>); (B) Additive Gaussian noise σ = 0..80. Test runtime: mean <code>{ot['mean_ms']:.1f} ms</code> (median <code>{ot['median_ms']:.1f} ms</code>); Mean IoU: <code>{bt['mean_iou']:.3f} → {ot['mean_iou']:.3f}</code>.</div>
        </div>

        <div class="callout-amber">
          <p class="th"><strong>Metric Selection:</strong> Retail inventory requires exact 13-digit accuracy and <strong>100% Checksum Integrity (0 FP)</strong> to prevent erroneous pricing, while <strong>9MP Latency</strong> validates practical mobile responsiveness.</p>
        </div>
      </div>

      <!-- PANEL 6 (RED = FAILURE CASES) -->
      <div class="panel p-red" style="flex: 0 0 auto;">
        <div class="tpl-head">
          <div class="num-badge bg-red">6</div>
          <div class="tpl-titles">
            <div class="tpl-en c-red">Failure Cases</div>
            <div class="tpl-th">กรณีศึกษาที่ไม่สามารถถอดรหัสได้</div>
          </div>
        </div>

        <div class="fig-group">
          <div class="fig-wrap">
            <img src="{imgs['failures']}" alt="3 Actual Real Failing Inputs">
          </div>
          <div class="caption">Fig 4. Representative real-world failure cases illustrating localized candidate regions (where applicable) and safe <code>REJECTED (None)</code> outputs (0 false positives).</div>
        </div>

        <div class="callout-red">
          <ul>
            <li class="th"><strong>1. Nivea Container (<code>real_03</code>) — Stage 2/4:</strong> Specular flash glare and overlapping bottle typography intrude on the quiet zone, disrupting 1D bar continuity. <em>Mitigation:</em> Specular highlight inpainting.</li>
            <li class="th"><strong>2. Skechers Shelf Tag UPC-A (<code>225900</code>) — Stage 4/5:</strong> Shallow depth-of-field defocus merges adjacent 1T bars below the Nyquist resolution limit. <em>Mitigation:</em> 1D Wiener deconvolution.</li>
            <li class="th"><strong>3. Code-128 Plushie Label (<code>225906</code>) — Stage 5:</strong> Localized accurately, then rejected by the 95-bit Mod-10 verification gate as a non-EAN-13 symbology. <em>Mitigation:</em> Extend LUT tables to Code-128.</li>
          </ul>
        </div>
      </div>

      <!-- PANEL 7 -->
      <div class="panel p-slate" style="flex: 0 0 auto;">
        <div class="tpl-head">
          <div class="num-badge bg-slate">7</div>
          <div class="tpl-titles">
            <div class="tpl-en c-slate">Conclusion &amp; Limits</div>
            <div class="tpl-th">สรุปผลและข้อจำกัดของระบบ</div>
          </div>
        </div>
        <p><strong>Summary of Performance:</strong> The proposed system achieves <strong>{ot['decoding_acc']:.1f}%</strong> accuracy on the Held-out Test set (4.2× Baseline), accelerates 9MP localization by <strong>{sp['speedup_x']:.1f}×</strong> (<code>{sp['mean_coarse_ms']:.1f} ms</code>), and guarantees <strong>0 false positives</strong> across clean, skewed, noisy, and 1–4 bar damaged inputs.</p>
        <p><strong>Limitations:</strong> Decoding remains infeasible under severe optical defocus (<code>225900</code>), extensive tears erasing ≥5 modules or 2+ digits, and unsupported Code-128 symbologies (<code>225906</code>).</p>
        <p class="th"><strong>Future Work (One-Month Extension):</strong> Integrate 1D Wiener deconvolution in Stage 4 for out-of-focus labels and expand Stage 5 to support Code-128 decoding (หากมีระยะเวลาเพิ่มเติม 1 เดือน จะเพิ่มอัลกอริทึม 1D Wiener deconvolution ใน Stage 4 และรองรับมาตรฐาน Code-128 ใน Stage 5).</p>
      </div>
    </section>

  </main>

  <!-- PANEL 8: FULL-WIDTH BOTTOM REFERENCES & IMAGE CREDITS -->
  <footer class="panel p-slate panel-bottom">
    <div class="tpl-head" style="padding-bottom: 1.5mm;">
      <div class="num-badge bg-slate">8</div>
      <div class="tpl-titles" style="flex-direction: row; align-items: baseline; gap: 5mm;">
        <div class="tpl-en c-slate">References &amp; Image Credits</div>
        <div class="tpl-th" style="margin-top: 0;">เอกสารอ้างอิงและแหล่งที่มาของภาพ</div>
      </div>
      <span class="tpl-tag">Reproducible via <code>python evaluate.py</code></span>
    </div>
    <p class="refs-line">
      <strong>References:</strong> [1] R. C. Gonzalez &amp; R. E. Woods, <em>Digital Image Processing</em> (4th Ed.). &nbsp;·&nbsp;
      [2] GS1 General Specifications (EAN-13 / UPC-A Symbology &amp; Modulo-10 Check Digit). &nbsp;·&nbsp;
      [3] O. Gallo &amp; R. Manduchi (2011), <em>Reading 1D Barcodes with Mobile Phones Using Deformable Templates</em>, IEEE TPAMI. &nbsp;·&nbsp;
      [4] B. Jähne, <em>Digital Image Processing</em> (Local Structure Tensor Coherency). &nbsp;&nbsp;|&nbsp;&nbsp;
      <strong>Image Credits:</strong> All original photographs were captured by Team 007x (KMUTT); no external images were used. &nbsp;&nbsp;|&nbsp;&nbsp;
      <strong>Repository:</strong> <code>{REPO_URL}</code>
    </p>
  </footer>
</div>
</body>
</html>
"""


def build_report_html(data: dict, imgs: dict) -> str:
    bt = data["baseline_summary"]["test"]
    ot = data["ours_summary"]["test"]
    bd = data["baseline_summary"]["dev"]
    od = data["ours_summary"]["dev"]
    sp = data["speed_ablation"]
    sb = data["parameter_studies"]["missing_bars"]
    sn = data["parameter_studies"]["gaussian_noise"]

    ours_rows = data["ours_results"]
    base_rows = data["baseline_results"]

    def cat_count(ck: str):
        oo = [r for r in ours_rows if r["category"] == ck and not r["is_failure_case"]]
        bo = [r for r in base_rows if r["category"] == ck and not r["is_failure_case"]]
        return len(oo), sum(r["decoded_ok"] for r in bo), sum(r["decoded_ok"] for r in oo)

    c0_n, c0_b, c0_o = cat_count("00_real_samples")
    c2_n, c2_b, c2_o = cat_count("02_real_heavy_noise")
    c3_n, c3_b, c3_o = cat_count("03_real_broken_1to4bars")
    c4_n, c4_b, c4_o = cat_count("04_real_shadow_and_skew")

    sp_times = [float(r["no_coarse_ms"]) for r in sp["samples"]]
    sp_min_ms = min(sp_times) if sp_times else 0.0
    sp_max_ms = max(sp_times) if sp_times else 0.0

    sp_rows_html = "\n".join(
        f"<tr><td class='left'><code>{r['filename']}</code> ({r['id']})</td><td>{r['shape']}</td><td>{r['no_coarse_ms']:.1f} ms</td><td><strong>{r['coarse_ms']:.1f} ms</strong></td><td><strong>{r['speedup']:.1f}x</strong></td></tr>"
        for r in sp["samples"]
    )

    formal_fail_desc = {
        "real_03_nivea_bottle.jpg": "Stage 2/4: แสงสะท้อนแฟลชและข้อความบนขวดรบกวน Quiet Zone",
        "20261201_225900.jpg": "Stage 4/5: กล้องหลุดโฟกัสและแสงน้อย ทำให้แท่ง 1T เบลอรวมกัน",
        "20261201_225906.jpg": "Stage 5: ระบุกรอบถูกต้อง แต่เป็นมาตรฐาน Code-128 (นอก EAN-13)",
        "rfail_01_motion_blur25.jpg": "Stage 4: Motion Blur รุนแรง (k=25 px ≫ 1T) สูญเสียความถี่สูง",
        "rfail_02_defocus_sigma12.jpg": "Stage 4/5: ภาพหลุดโฟกัสขั้นรุนแรง (σ=12 px) กลบขอบ Guard",
        "rfail_03_torn_40pct.jpg": "Stage 5: ฉลากขาดหาย 40% (>4 หลัก และ Center Guard)",
        "rfail_04_extreme_lowres.jpg": "Stage 4/5: ความละเอียดต่ำมาก (0.15×; 1T < 0.8 px ต่ำกว่า Nyquist)",
    }

    fail_rows_html = ""
    for r in ours_rows:
        if r["is_failure_case"]:
            fdesc = formal_fail_desc.get(r["filename"], r["description"])
            fail_rows_html += (
                f"<tr><td class='left'><code>{r['filename']}</code></td><td>{r['split']}</td>"
                f"<td><code>{r['ground_truth_code']}</code></td><td><code>{r['predicted_code'] or 'REJECTED'}</code></td>"
                f"<td>{r['iou']:.2f}</td><td class='left'>{fdesc}</td></tr>"
            )

    return f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8">
<title>ICE415 Technical Report — Team 007x</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  body {{
    font-family: 'Segoe UI', 'Leelawadee UI', 'Tahoma', sans-serif;
    color: #0F172A;
    font-size: 9.8pt;
    line-height: 1.44;
    background: #FFFFFF;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .page {{
    width: 210mm;
    height: 297mm;
    padding: 11mm 14mm 11mm 14mm;
    page-break-after: always;
    break-after: page;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
  }}
  .page:last-child {{
    page-break-after: auto;
    break-after: auto;
  }}
  .content {{
    display: flex;
    flex-direction: column;
    gap: 2.6mm;
  }}
  .page-foot {{
    border-top: 0.4pt solid #CBD5E1;
    padding-top: 2mm;
    display: flex;
    justify-content: space-between;
    font-size: 8.2pt;
    color: #64748B;
  }}
  .header-box {{
    background: #0F172A;
    color: #FFFFFF;
    padding: 5mm 6mm;
    border-radius: 3mm;
    border-bottom: 1.5mm solid #0D9488;
  }}
  .header-box .kicker {{
    font-size: 8.5pt;
    color: #5EEAD4;
    font-weight: 700;
    letter-spacing: 0.4pt;
    text-transform: uppercase;
    margin-bottom: 1.2mm;
  }}
  .header-box h1 {{
    font-size: 15.5pt;
    line-height: 1.22;
    font-weight: 800;
    margin-bottom: 1.8mm;
  }}
  .header-box .meta {{
    font-size: 8.8pt;
    color: #CBD5E1;
    line-height: 1.35;
  }}
  h2 {{
    font-size: 11.8pt;
    color: #0F766E;
    border-left: 1.4mm solid #0D9488;
    padding-left: 2.8mm;
    margin-top: 1.5mm;
    margin-bottom: 0.8mm;
    font-weight: 800;
  }}
  h3 {{
    font-size: 10.2pt;
    color: #1E293B;
    font-weight: 700;
    margin-top: 1mm;
  }}
  p {{
    text-align: justify;
  }}
  ul {{
    padding-left: 5mm;
    display: flex;
    flex-direction: column;
    gap: 1.2mm;
  }}
  code {{
    background: #F1F5F9;
    padding: 0.2mm 1mm;
    border-radius: 0.8mm;
    font-family: Consolas, monospace;
    font-size: 8.8pt;
    color: #0F172A;
  }}
  .abstract {{
    background: #F0FDFA;
    border: 0.5pt solid #99F6E4;
    border-radius: 2mm;
    padding: 3.2mm 4mm;
    font-size: 9.4pt;
  }}
  .math-box {{
    background: #F8FAFC;
    border: 0.5pt solid #CBD5E1;
    border-left: 1.2mm solid #6D28D9;
    padding: 2.5mm 3.5mm;
    border-radius: 1.5mm;
    font-size: 9.2pt;
  }}
  .warn-box {{
    background: #FEF2F2;
    border: 0.5pt solid #FECACA;
    border-left: 1.2mm solid #DC2626;
    padding: 2.5mm 3.5mm;
    border-radius: 1.5mm;
    font-size: 9.2pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.6pt;
    margin-top: 0.6mm;
  }}
  th, td {{
    border: 0.5pt solid #CBD5E1;
    padding: 1.5mm 2.2mm;
    text-align: center;
    line-height: 1.25;
  }}
  th {{
    background: #F1F5F9;
    font-weight: 800;
    color: #0F172A;
  }}
  th.left, td.left {{
    text-align: left;
  }}
  .row-hi {{
    background: #F0FDFA;
    font-weight: 700;
  }}
  .fig {{
    border: 0.5pt solid #CBD5E1;
    border-radius: 2mm;
    padding: 2mm;
    background: #FFFFFF;
    text-align: center;
  }}
  .fig img {{
    width: 100%;
    max-height: 82mm;
    object-fit: contain;
    display: block;
    margin: 0 auto;
  }}
  .fig-cap {{
    font-size: 8.3pt;
    color: #475569;
    margin-top: 1.2mm;
    font-style: italic;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4mm;
  }}
  .qr-row {{
    display: flex;
    align-items: center;
    gap: 5mm;
    background: #F8FAFC;
    border: 0.5pt solid #CBD5E1;
    padding: 3mm 4mm;
    border-radius: 2mm;
  }}
  .qr-row img {{
    width: 24mm;
    height: 24mm;
    flex-shrink: 0;
  }}
</style>
</head>
<body>

<!-- PAGE 1 -->
<section class="page">
  <div class="content">
    <div class="header-box">
      <div class="kicker">ICE415: Introduction to Image Processing · Technical Report (6 Pages)</div>
      <h1>Fast 360° Noise- and Damage-Tolerant 1D Barcode Localization &amp; Decoding via Pure Classical DIP</h1>
      <div class="meta">
        <strong>Team 007x:</strong> Korndanai Pongsuparn (66080502216 · กรณ์ดนัย ป้องสุพรรณ) &amp; Kampanart Suangtho (66080502218 · กัมปนาท สวงโท)<br>
        <strong>Affiliation:</strong> Faculty of Industrial Education and Technology, Electrical Technology Education (Computer), King Mongkut's University of Technology Thonburi (KMUTT)
      </div>
    </div>

    <div class="abstract">
      <strong>บทคัดย่อ (Abstract):</strong> รายงานฉบับนี้นำเสนอการพัฒนาระบบตรวจจับและถอดรหัสบาร์โค้ด 1 มิติ (EAN-13 และ UPC-A) ด้วยวิธีการประมวลผลภาพดิจิทัลเชิงคลาสสิก เพื่อแก้ไขข้อจำกัดสำคัญ 3 ประการจากการประเมินผลระบบต้นแบบเดิม ได้แก่ (1) เวลาในการประมวลผลภาพถ่ายจากสมาร์ตโฟนความละเอียด 9MP (<code>2252×4000</code> px) ที่ค่อนข้างสูง, (2) ชุดข้อมูลทดสอบเดิมที่ยังขาดความหลากหลายของสภาพแสง มุมเอียง และสัญญาณรบกวนเทียบเท่าภาพถ่ายจริงจากกล้อง Samsung Galaxy S25 Ultra, และ (3) ข้อจำกัดในการถอดรหัสบาร์โค้ดที่เส้นบาร์เสียหายหรือขาดหายไป 1–4 เส้น ระบบที่พัฒนาขึ้นใหม่ผสานเทคนิค <em>Coarse-to-Fine Scale Localization</em>, <em>Rotation-Invariant Structure Tensor</em> (0°–360°), <em>Anisotropic Vertical-Only Denoising</em>, <em>21-Line Order-Statistic Fusion</em> และ <em>3-Tier Algebraic Modulo-10 Erasure Recovery</em> ผลการประเมินบนชุดทดสอบอิสระ (Held-out Test, 32 ภาพ จากชุดข้อมูลทั้งหมด 50 ภาพ) แสดงให้เห็นว่าอัตราความถูกต้องในการถอดรหัสเพิ่มขึ้นจาก <strong>{bt['decoding_acc']:.1f}% เป็น {ot['decoding_acc']:.1f}%</strong> ความแม่นยำในการระบุตำแหน่งเพิ่มขึ้นจาก <strong>{bt['localization_acc']:.1f}% เป็น {ot['localization_acc']:.1f}%</strong> สามารถลดเวลาประมวลผลภาพ 9MP ลงได้ <strong>{sp['speedup_x']:.1f} เท่า</strong> (จากเฉลี่ย {sp['mean_no_coarse_ms']:.1f} ms เหลือ <strong>{sp['mean_coarse_ms']:.1f} ms</strong>) และรักษาความถูกต้องของรหัสตรวจสอบ (Checksum Integrity) ได้ <strong>{ot['checksum_integrity']:.1f}% (0 False Positives)</strong>
    </div>

    <h2>1. ปัญหาและวัตถุประสงค์ของการปรับปรุงระบบ (Problem Statement)</h2>
    <p>ในการประยุกต์ใช้งานระบบอ่านบาร์โค้ด 1 มิติร่วมกับภาพถ่ายจากกล้องสมาร์ตโฟนในสภาพแวดล้อมจริง ระบบอ้างอิงพื้นฐาน (Baseline) ที่อาศัย Single-Scale Sobel ร่วมกับ Otsu Thresholding แบบเส้นสแกนเดี่ยวยังมีข้อจำกัด 3 ประการหลัก ดังนี้:</p>
    <ul>
      <li><strong>ภาระการคำนวณบนภาพความละเอียดสูง (9MP Latency):</strong> การคำนวณเกรเดียนต์ การดำเนินการทางสัณฐานวิทยา (Morphological Operations) และการแยกองค์ประกอบเชื่อมต่อบนภาพขนาด <code>2252×4000</code> px โดยตรงใช้เวลาประมวลผล {sp_min_ms:.0f}–{sp_max_ms:.0f} ms ต่อภาพ (เฉลี่ย {sp['mean_no_coarse_ms']:.1f} ms) ซึ่งยังไม่เหมาะสมต่อการใช้งานเชิงโต้ตอบ</li>
      <li><strong>ผลกระทบของสัญญาณรบกวนและความเอียงในภาพถ่ายจริง:</strong> ภาพถ่ายจากกล้อง <strong>Samsung Galaxy S25 Ultra</strong> มักพบการวางตัวของบาร์โค้ดในแนวตั้ง (90°) มุมเอียง (±45°) พื้นผิวโค้ง แสงสะท้อน และสัญญาณรบกวน ISO ซึ่งการใช้ตัวกรองค่าเฉลี่ยหรือ Gaussian แบบ 2 มิติจะลดทอนความคมชัดของแท่งบาร์ขนาด 1 module (<code>1T</code>) จนไม่สามารถถอดรหัสได้</li>
      <li><strong>ความเสียหายของเส้นบาร์โค้ด (Missing 1–4 Bars):</strong> รอยขีดข่วนหรือรอยฉีกขาดที่ทำลายเส้นบาร์จำนวน 1–4 เส้น หรือทำลายส่วนขอบ Start/End Guard (<code>101</code>) ส่งผลให้การเทียบแม่แบบบิตโดยตรง (Exact LUT) ไม่สามารถดำเนินต่อได้</li>
    </ul>

    <h2>2. ชุดข้อมูลฐานภาพถ่ายจริงและเกณฑ์การแบ่งข้อมูล (Real-Centric Dataset, 50 Images)</h2>
    <p>คณะผู้จัดทำได้รวบรวมชุดข้อมูลทดสอบจำนวน 50 ภาพ โดยใช้ภาพถ่ายสินค้าจริงจำนวน 16 ภาพ (ถ่ายด้วย Samsung Galaxy S25 Ultra และกล้องมือถือของทีมงาน) เป็นฐานหลัก และสร้างภาพจำลองความเสื่อมสภาพเชิงกายภาพเพิ่มเติมจำนวน 34 ภาพบนพื้นที่ภาพขนาด <strong>1:1 Native-Resolution Crop (<code>1040×1040</code> px)</strong> เพื่อรักษาระดับความกว้างโมดูลให้สูงกว่าเกณฑ์ Nyquist (&gt; 1 px/module) พร้อมแบ่งแยกชุดข้อมูลเป็น 2 ส่วนอย่างชัดเจนเพื่อป้องกัน Data Leakage ได้แก่ <strong>ชุดปรับแต่งพารามิเตอร์ (Dev Split) จำนวน {od['total']} ภาพ</strong> และ <strong>ชุดทดสอบอิสระ (Held-out Test Split) จำนวน {ot['total']} ภาพ</strong></p>

    <div class="fig">
      <img src="{imgs['grid']}" alt="2x3 Real Dataset Samples" style="max-height: 45mm;">
      <div class="fig-cap">รูปที่ 1: ตัวอย่างภาพในชุดข้อมูล 50 ภาพ — แถวบน: ภาพถ่ายจริงจากกล้อง S25 Ultra (แนวตั้ง 90°, พื้นหลังซับซ้อน, พื้นหลังสีเข้ม); แถวล่าง: ภาพความเสื่อมสภาพระดับพิกเซลจริง (สัญญาณรบกวน Gaussian σ=70, รอยขาดแนวตั้ง 3 เส้น และแสงสะท้อน)</div>
    </div>
  </div>
  <div class="page-foot">
    <span>ICE415 · Team 007x · KMUTT</span>
    <span>Page 1 of 6</span>
  </div>
</section>

<!-- PAGE 2 -->
<section class="page">
  <div class="content">
    <h2>2.1 รายละเอียดหมวดหมู่ชุดข้อมูลและสัดส่วนการแบ่ง Dev / Held-out Test</h2>
    <table>
      <tr>
        <th class="left">หมวดหมู่ (<code>category</code>)</th>
        <th>จำนวนรวม</th>
        <th>Dev Tuning</th>
        <th>Held-out Test</th>
        <th class="left">ลักษณะความเสื่อมสภาพและวัตถุประสงค์การทดสอบ</th>
      </tr>
      <tr>
        <td class="left"><code>00_real_samples</code></td>
        <td>16</td>
        <td>6</td>
        <td>10</td>
        <td class="left">ภาพถ่ายจริงไม่ผ่านการตัดต่อ (13 ภาพปกติ + 3 Real Failure Cases: Nivea, Defocus UPC-A, Code-128)</td>
      </tr>
      <tr>
        <td class="left"><code>02_real_heavy_noise</code></td>
        <td>10</td>
        <td>3</td>
        <td>7</td>
        <td class="left">เพิ่ม Gaussian ISO noise (σ=25–70), Salt &amp; Pepper (4%–15%), Multiplicative Speckle และ Low-light γ=2.3</td>
      </tr>
      <tr>
        <td class="left"><code>03_real_broken_1to4bars</code></td>
        <td>12</td>
        <td>4</td>
        <td>8</td>
        <td class="left">ลบเส้นบาร์แนวตั้ง 1–4 เส้น, รอยขีดข่วนทแยง 6–14 px, ขาดบางส่วน 55%–60%, และตัดขอบ Start/End Guard</td>
      </tr>
      <tr>
        <td class="left"><code>04_real_shadow_and_skew</code></td>
        <td>8</td>
        <td>3</td>
        <td>5</td>
        <td class="left">เงาทแยงไม่สม่ำเสมอ, Specular Glare Spot, ความเปรียบต่างต่ำ และหมุนภาพจริง ±45° / 180°</td>
      </tr>
      <tr>
        <td class="left"><code>05_failure_cases</code></td>
        <td>4 (+3 raw)</td>
        <td>2 (+1 raw)</td>
        <td>2 (+2 raw)</td>
        <td class="left">Motion Blur (k=25), Extreme Defocus (σ=12), ขาด 40% ของความกว้าง, ความละเอียดต่ำ 0.15× (ต้องปฏิเสธ 0 FP)</td>
      </tr>
    </table>

    <h2>3. ระเบียบวิธีดำเนินงาน: การประมวลผลภาพดิจิทัลเชิงคลาสสิก 5 ขั้นตอน</h2>

    <h3>Stage 1: Coarse-to-Fine Scale Localization &amp; MAD Noise Guard</h3>
    <p>เพื่อลดเวลาประมวลผลบนภาพความละเอียด 9MP (<code>2252×4000</code> = 9,008,000 พิกเซล) ระบบจะย่อขนาดภาพสำหรับขั้นตอนการค้นหาตำแหน่งให้ด้านยาวสุดไม่เกิน <code>max_loc_dim = 1100 px</code> (ลดจำนวนพิกเซลลงประมาณ <strong>13 เท่า</strong>) จากนั้นนำพิกัดกรอบขอบเขตที่พบไปคำนวณย้อนกลับเพื่อครอบตัดภาพจากต้นฉบับความละเอียดเต็ม (Full-Resolution Crop) สำหรับใช้ถอดรหัส ช่วยให้ขอบแท่งบาร์ขนาด 1 module ยังคงความคมชัดสูงสุด นอกจากนี้ ระบบยังประเมินระดับสัญญาณรบกวนแบบ Impulse ด้วยค่า Median Absolute Deviation (MAD) ของตัวกรอง Laplacian เพื่อสลับใช้ตัวกรอง Median 3×3 เฉพาะกรณีที่ตรวจพบ Salt &amp; Pepper รุนแรง</p>

    <h3>Stage 2: Rotation-Invariant Structure Tensor Localization (0°–360°)</h3>
    <p>แทนที่จะใช้ผลต่างเกรเดียนต์ <code>|Gx| − |Gy|</code> ซึ่งตอบสนองเฉพาะบาร์โค้ดแนวนอน 0° ระบบคำนวณ <strong>Structure Tensor</strong> บนภาพที่ปรับสมดุลความเปรียบต่างด้วย CLAHE ภายในหน้าต่าง Gaussian σ<sub>w</sub> ดังสมการ:</p>
    <div class="math-box">
      <strong>Structure Tensor Coherency &amp; Orientation:</strong><br>
      กำหนดให้ <code>J_xx = G_σ * (Gx²)</code>, <code>J_yy = G_σ * (Gy²)</code>, <code>J_xy = G_σ * (Gx·Gy)</code><br>
      • <strong>Directional Gradient Coherence:</strong> <code>C(x,y) = √((J_xx − J_yy)² + 4·J_xy²)</code> มีค่าสูงในบริเวณแถบเส้นขนาน 1 มิติทุกมุม 0°–360° และมีค่าต่ำในโครงสร้าง 2 มิติ (เช่น QR Code)<br>
      • <strong>Anisotropy Score (จำแนก 1D vs 2D):</strong> <code>A = √((J_xx−J_yy)² + 4J_xy²) / (J_xx + J_yy + ε)</code><br>
      • <strong>Sobel Directional Fallback:</strong> ในกรณีที่บาร์โค้ดมีรอยฉีกขาดแนวตั้งขนาดใหญ่จนกลุ่ม Structure Tensor แยกออกเป็นสองส่วน ระบบจะเรียกใช้ Directional Sobel Closure ทั้งแกน 0° และ 90° เพื่อเชื่อมบริเวณบาร์โค้ดซ้ายและขวาเข้าด้วยกัน
    </div>

    <h3>Stage 3: Dominant Bar-Normal Alignment &amp; Fine Hough Deskewing</h3>
    <p>จากมุมเฉลี่ยของ Structure Tensor ภายใน ROI: <code>θ = 0.5 · atan2(2·J_xy, J_xx − J_yy)</code> ระบบทำการหมุนภาพความละเอียดเต็มในระดับหยาบ (Coarse Alignment 0°–360°) เพื่อให้แถบบาร์ตั้งฉากกับแนวสแกน จากนั้นตรวจจับและปรับแก้มุมเอียงละเอียด (±18°) ด้วยขั้นตอนวิธี Canny Edge ร่วมกับ Standard Hough Line Transform และตัดส่วนเกินบริเวณขอบด้วย Margin-Trimming</p>

    <div class="math-box">
      <strong>เหตุผลเชิงประสิทธิภาพของสถาปัตยกรรม Coarse-to-Fine ({sp['speedup_x']:.1f}× Speedup):</strong><br>
      การดำเนินการที่มีความซับซ้อนเชิงพื้นที่สูง (CLAHE, Sobel, Structure Tensor 3 ช่อง, Morphological Closing <code>(3,21)</code> และ CCA) จะถูกประมวลผลบนภาพย่อขนาด <code>1100 px</code> ในขณะที่ขั้นตอน Stages 3–5 ทำงานเฉพาะบน ROI ขนาดเล็ก (~300×150 px) ที่ครอบตัดมาจากภาพต้นฉบับ 9MP จึงได้ทั้งความเร็วและความละเอียดระดับ Sub-pixel ควบคู่กัน
    </div>
  </div>
  <div class="page-foot">
    <span>ICE415 · Team 007x · KMUTT</span>
    <span>Page 2 of 6</span>
  </div>
</section>

<!-- PAGE 3 -->
<section class="page">
  <div class="content">
    <h2>3.1 Stage 4–5: การลด Noise เฉพาะแนวตั้งและการกู้คืนบาร์โค้ดขาด 3 ระดับ</h2>

    <h3>Stage 4: Anisotropic Vertical-Only Denoising &amp; 21-Line Order-Statistic Fusion</h3>
    <p>บาร์โค้ด 1 มิติมีรายละเอียดเชิงความถี่สูงในแกนแนวนอน (X) แต่มีข้อมูลซ้ำซ้อนสม่ำเสมอตามแกนแนวตั้ง (Y) การใช้ตัวกรอง 2 มิติทั่วไปจะทำให้แท่งสีดำขนาด <code>1T</code> พร่ามัวกลืนกับช่องว่างข้างเคียง คณะผู้จัดทำจึงออกแบบตัวกรองแบบ <strong>Anisotropic Vertical-Only Strip (Kernel <code>1 × k_v</code>)</strong> ที่ลดทอนสัญญาณรบกวนเฉพาะตามแกนตั้งเท่านั้น ทำให้สามารถลดทอน Gaussian noise (สูงสุด σ = 60) และรอยขาดแนวเฉียงได้โดยไม่กระทบต่อความคมชัดของขอบแท่งบาร์ จากนั้นสกัดเส้นสแกนขนาน 21 เส้น (15%–85% ของความสูง) และสร้างโปรไฟล์รวมเชิงอันดับ (Order-Statistic Profiles) 3 ชุด ได้แก่ <code>fused_median (50%)</code>, <code>fused_dark (25%)</code> และ <code>fused_bright (75%)</code> ร่วมกับ Adaptive Background Thresholding</p>

    <h3>Stage 5: Vectorized LUT Decoding &amp; 3-Tier Algebraic Barcode Recovery</h3>
    <p>แปลงสัญญาณ 1 มิติเป็นรหัส 95 บิตด้วย Run-Length Vector Normalization และถอดรหัสผ่านตาราง 7-bit Lookup Table ความซับซ้อน O(1) หากการถอดรหัสมาตรฐานไม่สำเร็จ ระบบจะดำเนินกระบวนการกู้คืน 3 ระดับตามลำดับ:</p>
    <ul>
      <li><strong>Tier 1 — Multi-Scanline Consensus &amp; Order-Statistic Fusion:</strong> ผสานข้อมูลจากแถวสแกนที่สมบูรณ์เหนือและใต้รอยเสียหาย ใช้แก้ไขกรณีรอยขีดข่วนแนวเฉียง (<code>rbroken_05/06</code>) และรอยขาดความสูงบางส่วน (<code>rbroken_08/09</code>)</li>
      <li><strong>Tier 2 — Center-Guard <code>01010</code> Matched Filter Anchor:</strong> เมื่อขอบ Start Guard หรือ End Guard (<code>101</code>) เสียหายจนไม่สามารถระบุขอบเขตบาร์โค้ดได้ ระบบใช้ Matched Filter ตรวจจับ Center Guard (<code>01010</code>) และประมาณค่าความกว้างโมดูลจากฝั่งที่สมบูรณ์เพื่อฉายพิกัดไปยังอีกฝั่งหนึ่ง</li>
      <li><strong>Tier 3 — Algebraic Modulo-10 Erasure Recovery:</strong> สำหรับความเสียหายแนวตั้งที่ทำลายตัวเลขไป 1 หลัก (เช่น <code>rbroken_03_3bar_vert</code>) อาศัยเงื่อนไขผลรวมตรวจสอบของมาตรฐาน EAN-13: <code>Σ<sub>i=1</sub><sup>13</sup> w<sub>i</sub> · d<sub>i</sub> ≡ 0 (mod 10)</code> โดยน้ำหนัก <code>w<sub>i</sub> ∈ {{1, 3}}</code> เนื่องจาก <code>gcd(1, 10) = gcd(3, 10) = 1</code> จึงมีตัวผกผันการคูณในมอดุโล 10 เสมอ (<code>3⁻¹ ≡ 7 (mod 10)</code>) สามารถคำนวณหาหลักที่สูญหายได้เพียงคำตอบเดียว ทั้งนี้ได้เพิ่มเงื่อนไข <strong>Physical White-Tear Contradiction Guard</strong> และจำกัดการทำงานเฉพาะบริเวณที่ผ่าน Primary Alignment เพื่อป้องกันการเกิด False Positive (0 FP)</li>
    </ul>

    <div class="fig">
      <img src="{imgs['steps']}" alt="Step-by-Step Pipeline Diagram" style="max-height: 90mm;">
      <div class="fig-cap">รูปที่ 2: ผลลัพธ์แต่ละขั้นตอนบนภาพถ่ายจริงเดียวกัน (<code>rbroken_03_3bar_vert</code> ซึ่งเส้นบาร์ขาด 3 เส้น): (1) กรอบ Coarse-to-Fine, (2) แผนภาพ Structure Tensor Coherency, (3) ผลลัพธ์ Morphological + CCA, (4) การปรับแก้มุมเอียง Hough, (5) เส้นสแกน 21 เส้นหลังลด Noise แนวตั้ง และ (6) สัญญาณ 1 มิติพร้อมผลถอดรหัส <strong>8854060607011</strong></div>
    </div>
  </div>
  <div class="page-foot">
    <span>ICE415 · Team 007x · KMUTT</span>
    <span>Page 3 of 6</span>
  </div>
</section>

<!-- PAGE 4 -->
<section class="page">
  <div class="content">
    <h2>4. ผลการทดลองเปรียบเทียบ (Quantitative Benchmark: Dev vs Held-out Test)</h2>
    <p>การประเมินผลทั้งหมดรันซ้ำได้ 100% จากสคริปต์ <code>python evaluate.py</code> โดยแบ่งรายงานผลระหว่างชุดปรับจูน (Dev, 18 ภาพ) และชุดทดสอบอิสระ (Held-out Test, 32 ภาพ) แยกออกจากกันอย่างชัดเจน เปรียบเทียบระหว่าง <strong>Baseline</strong> (Single-Scale Otsu, 1-Scanline, ไม่มี Erasure Recovery) กับ <strong>Ours (Team 007x)</strong>:</p>

    <table>
      <tr>
        <th class="left">ระบบที่ทดสอบ &amp; Split</th>
        <th>N (Norm / Fail)</th>
        <th>Localization Acc (IoU≥0.45)</th>
        <th>Exact Decode Acc</th>
        <th>Mean IoU</th>
        <th>Checksum Integrity</th>
        <th>False Positives</th>
        <th>Mean / Median Latency</th>
      </tr>
      <tr>
        <td class="left">Baseline · Dev Split</td>
        <td>18 (15 / 3)</td>
        <td>{bd['localization_acc']:.1f}%</td>
        <td>{bd['decoding_acc']:.1f}%</td>
        <td>{bd['mean_iou']:.3f}</td>
        <td>{bd['checksum_integrity']:.1f}%</td>
        <td>{bd['false_positives']}</td>
        <td>{bd['mean_ms']:.1f} / {bd['median_ms']:.1f} ms</td>
      </tr>
      <tr>
        <td class="left">Ours (007x) · Dev Split</td>
        <td>18 (15 / 3)</td>
        <td><strong>{od['localization_acc']:.1f}%</strong></td>
        <td><strong>{od['decoding_acc']:.1f}%</strong></td>
        <td><strong>{od['mean_iou']:.3f}</strong></td>
        <td><strong>{od['checksum_integrity']:.1f}%</strong></td>
        <td>{od['false_positives']}</td>
        <td>{od['mean_ms']:.1f} / {od['median_ms']:.1f} ms</td>
      </tr>
      <tr>
        <td class="left">Baseline · Held-out Test</td>
        <td>32 (28 / 4)</td>
        <td>{bt['localization_acc']:.1f}%</td>
        <td>{bt['decoding_acc']:.1f}%</td>
        <td>{bt['mean_iou']:.3f}</td>
        <td>{bt['checksum_integrity']:.1f}%</td>
        <td>{bt['false_positives']}</td>
        <td>{bt['mean_ms']:.1f} / {bt['median_ms']:.1f} ms*</td>
      </tr>
      <tr class="row-hi">
        <td class="left">Ours (007x) · Held-out Test</td>
        <td>32 (28 / 4)</td>
        <td><strong>{ot['localization_acc']:.1f}%</strong></td>
        <td><strong>{ot['decoding_acc']:.1f}%</strong></td>
        <td><strong>{ot['mean_iou']:.3f}</strong></td>
        <td><strong>{ot['checksum_integrity']:.1f}%</strong></td>
        <td><strong>{ot['false_positives']}</strong></td>
        <td><strong>{ot['mean_ms']:.1f} / {ot['median_ms']:.1f} ms</strong></td>
      </tr>
    </table>
    <p style="font-size: 8.4pt; color: #475569;"><em>*หมายเหตุ: ค่าเวลาเฉลี่ยของ Baseline ({bt['mean_ms']:.1f} ms) เกิดจากการปฏิเสธภาพอย่างรวดเร็วตั้งแต่ขั้นตอน Localization ใน 85.7% ของชุดทดสอบ สำหรับการเปรียบเทียบความเร็วในสภาวะเดียวกันบนภาพ 9MP แสดงในตารางที่ 4.1 ด้านล่าง</em></p>

    <h2>4.1 การเปรียบเทียบเวลาประมวลผลบนภาพความละเอียด 9MP (Coarse-to-Fine Speed Ablation)</h2>
    <table>
      <tr>
        <th class="left">ภาพถ่ายจริงจาก Samsung S25 Ultra</th>
        <th>ขนาดภาพ</th>
        <th>No Coarse-to-Fine (<code>max_loc_dim=0</code>)</th>
        <th>Coarse-to-Fine (<code>max_loc_dim=1100</code>)</th>
        <th>Speedup</th>
      </tr>
      {sp_rows_html}
      <tr class="row-hi">
        <td class="left">ค่าเฉลี่ย 3 ภาพถ่ายจริง 9MP</td>
        <td>2252×4000</td>
        <td>{sp['mean_no_coarse_ms']:.1f} ms</td>
        <td><strong>{sp['mean_coarse_ms']:.1f} ms</strong></td>
        <td><strong>{sp['speedup_x']:.1f}× Faster</strong></td>
      </tr>
    </table>

    <h2>4.2 ผลแยกตามหมวดหมู่ (Category Breakdown on All 43 Normal Images)</h2>
    <div class="two-col" style="align-items: center;">
      <div class="fig">
        <img src="{imgs['bench']}" alt="Category Accuracy Chart" style="max-height: 62mm;">
      </div>
      <table>
        <tr>
          <th class="left">หมวดหมู่</th>
          <th>N</th>
          <th>Baseline</th>
          <th>Ours (007x)</th>
        </tr>
        <tr><td class="left">00 · Untouched Real</td><td>{c0_n}</td><td>{c0_b}/{c0_n}</td><td class="row-hi">{c0_o}/{c0_n} ({c0_o/c0_n*100:.0f}%)</td></tr>
        <tr><td class="left">02 · Heavy Noise</td><td>{c2_n}</td><td>{c2_b}/{c2_n}</td><td class="row-hi">{c2_o}/{c2_n} ({c2_o/c2_n*100:.0f}%)</td></tr>
        <tr><td class="left">03 · Broken 1–4 Bars</td><td>{c3_n}</td><td>{c3_b}/{c3_n}</td><td class="row-hi">{c3_o}/{c3_n} ({c3_o/c3_n*100:.0f}%)</td></tr>
        <tr><td class="left">04 · Shadow &amp; Skew</td><td>{c4_n}</td><td>{c4_b}/{c4_n}</td><td class="row-hi">{c4_o}/{c4_n} (100%)</td></tr>
      </table>
    </div>
  </div>
  <div class="page-foot">
    <span>ICE415 · Team 007x · KMUTT</span>
    <span>Page 4 of 6</span>
  </div>
</section>

<!-- PAGE 5 -->
<section class="page">
  <div class="content">
    <h2>4.3 การศึกษาพารามิเตอร์แบบควบคุม (Controlled Parameter Studies)</h2>
    <p>เพื่อประเมินขีดจำกัดความทนทานของระบบอย่างเป็นระบบ คณะผู้จัดทำได้ทดสอบภาพฐานจำนวน 4 ภาพ ภายใต้การปรับระดับความเสียหายทีละขั้น ได้แก่ (A) การตัดเส้นบาร์โค้ดแนวตั้ง 0–5 เส้น และ (B) การเพิ่มสัญญาณรบกวน Gaussian Noise ระดับ σ = 0 ถึง 80 ดังแสดงในรูปที่ 3:</p>
    <ul>
      <li><strong>Sweep A — การสูญเสียเส้นบาร์โค้ด (0–5 เส้น):</strong> ระบบ Baseline ลดลงเป็น <strong>0.0% เมื่อขาดตั้งแต่ 1 เส้นขึ้นไป</strong> (<code>{sb['baseline_acc']}</code>) ในขณะที่ระบบที่นำเสนอสามารถรักษาความถูกต้องได้ที่ <strong>100.0%, 75.0%, 75.0%, 50.0%, 25.0% และ 0.0%</strong> ตามลำดับ และแตะขีดจำกัดเมื่อขาด ≥ 5 เส้นซึ่งกระทบตัวเลขหลายหลักพร้อมกัน</li>
      <li><strong>Sweep B — สัญญาณรบกวน Gaussian Noise (σ = 0..80):</strong> ระบบ Baseline ได้ความถูกต้องเพียง <code>{sn['baseline_acc']}</code> ขณะที่ระบบที่นำเสนอคงความแม่นยำ <strong>100.0% → 75.0% (σ=20) → 25.0% (σ=40–60)</strong> จากการกรองเฉพาะแนวตั้งและ Adaptive Thresholding</li>
    </ul>

    <div class="fig">
      <img src="{imgs['study']}" alt="Parameter Studies" style="max-height: 45mm;">
      <div class="fig-cap">รูปที่ 3: กราฟเปรียบเทียบประสิทธิภาพเมื่อเพิ่มจำนวนเส้นบาร์โค้ดที่ขาดหาย (ซ้าย) และเพิ่มระดับสัญญาณรบกวน Gaussian Noise σ (ขวา)</div>
    </div>

    <h2>5. การวิเคราะห์กรณีที่ไม่สามารถถอดรหัสได้ (Failure Case Analysis)</h2>
    <p>ในชุดข้อมูล 50 ภาพ ได้กำหนดกรณีศึกษาวิกฤต (Failure Cases) จำนวน 7 ภาพ (ภาพถ่ายจริง 3 ภาพ และภาพจำลองความเสื่อมสภาพขั้นรุนแรง 4 ภาพ) เพื่อตรวจสอบกลไกการปฏิเสธอย่างปลอดภัยของระบบ ผลปรากฏว่า<strong>ทั้ง 7 ภาพถูกปฏิเสธอย่างถูกต้อง (Rejected, False Positives = 0)</strong></p>

    <div class="fig">
      <img src="{imgs['failures']}" alt="3 Actual Real-World Failures" style="max-height: 36mm;">
      <div class="fig-cap">รูปที่ 4: ตัวอย่างภาพถ่ายจริง 3 กรณีที่ไม่สามารถถอดรหัสได้ พร้อมระบุขั้นตอนที่ล้มเหลวและสถานะการปฏิเสธที่ปลอดภัย</div>
    </div>

    <table style="font-size: 7.7pt;">
      <tr>
        <th class="left">ไฟล์ Failure Case</th>
        <th>Split</th>
        <th>GT / Symbology</th>
        <th>Output</th>
        <th>IoU</th>
        <th class="left">Stage &amp; สาเหตุความล้มเหลว</th>
      </tr>
      {fail_rows_html}
    </table>
  </div>
  <div class="page-foot">
    <span>ICE415 · Team 007x · KMUTT</span>
    <span>Page 5 of 6</span>
  </div>
</section>

<!-- PAGE 6 -->
<section class="page">
  <div class="content">
    <h2>5.1 ตารางสรุปรูปแบบข้อจำกัดและแนวทางการแก้ไขเชิงวิศวกรรม</h2>
    <table>
      <tr>
        <th class="left">รูปแบบข้อจำกัด</th>
        <th class="left">ลักษณะปัญหาที่พบ</th>
        <th class="left">สาเหตุหลัก (Root Cause)</th>
        <th class="left">แนวทางแก้ไขเชิงคลาสสิกและผลลัพธ์</th>
      </tr>
      <tr>
        <td class="left"><strong>กรณีที่ 1: Guard เสียหาย</strong></td>
        <td class="left">ส่วนขอบ Start/End Guard ขาดหาย ทำให้สกัด 95 โมดูลคลาดเคลื่อน</td>
        <td class="left">ตัวถอดรหัสเดิมอ้างอิงเฉพาะขอบนอกซ้ายและขวา (<code>101</code>)</td>
        <td class="left">ใช้ Center-Guard <code>01010</code> Matched Filter ร่วมกับ Projection (ผ่าน <code>rbroken_11/12</code>)</td>
      </tr>
      <tr>
        <td class="left"><strong>กรณีที่ 2: มุมเอียง 45° / 90°</strong></td>
        <td class="left">บาร์โค้ดในแนวตั้งหรือแนวทแยงไม่ถูกล้อมกรอบตำแหน่ง</td>
        <td class="left">ตัวกรอง <code>|Gx| − |Gy|</code> สูญเสียการตอบสนองที่มุม 45° และ 90°</td>
        <td class="left">ใช้ Structure Tensor Coherency 360° (ผ่าน <strong>{c4_o}/{c4_n} = 100%</strong> ในหมวด 04)</td>
      </tr>
      <tr>
        <td class="left"><strong>กรณีที่ 3: Noise และรอยขาด</strong></td>
        <td class="left">การกรอง 2 มิติทำให้แท่งบาร์ขนาดเล็ก <code>1T</code> พร่ามัวรวมกัน</td>
        <td class="left">Kernel แนวนอนเฉลี่ยค่าขอบขาว-ดำที่ความถี่สูง</td>
        <td class="left">ใช้ Vertical-only <code>(1, k_v)</code> + 21-line fusion + Mod-10 (กู้คืน <code>rbroken_03</code>)</td>
      </tr>
      <tr>
        <td class="left"><strong>กรณีที่ 4: เบลอรุนแรง / ขาด ≥ 5 เส้น</strong></td>
        <td class="left">ภาพหลุดโฟกัส (σ ≥ 12) หรือขาดหายเกิน 4 เส้น / 2 หลักขึ้นไป</td>
        <td class="left">ข้อมูลความถี่สูงสูญเสียเกินขีดจำกัด Nyquist และ Modulo-10</td>
        <td class="left">Contradiction Gate + Primary Checksum ปฏิเสธอย่างปลอดภัย (<strong>0 FP</strong>)</td>
      </tr>
    </table>

    <h2>6. ระบบ Web Studio แบบโต้ตอบ (Interactive 5-Stage Web Studio)</h2>
    <p>นอกจากแกนหลักในการประมวลผลและชุดสคริปต์ประเมินผล คณะผู้จัดทำได้พัฒนา <code>app.py</code> เป็นแอปพลิเคชัน Web Studio สำหรับการสาธิตและการตรวจสอบผลลัพธ์ทีละขั้นตอนผ่านเบราว์เซอร์ที่ <code>http://127.0.0.1:8050</code> โดยสามารถเลือกภาพจากชุดข้อมูลทั้งหมด 50 ภาพ หรืออัปโหลดภาพถ่ายจากสมาร์ตโฟนเพื่อสังเกตผลลัพธ์ในแต่ละขั้นตอน (แผนภาพ Coherency, Morphological Mask, มุม Hough Deskew, กราฟความเข้ม 21 เส้นสแกน และสถานะการกู้คืน Mod-10) ได้อย่างชัดเจน</p>

    <h2>7. สรุปผลการดำเนินงาน แนวทางพัฒนาต่อ และหน้าที่รับผิดชอบ</h2>
    <p><strong>สรุปผลการดำเนินงาน:</strong> ระบบตรวจจับและถอดรหัสบาร์โค้ด 1 มิติของ Team 007x แสดงให้เห็นว่าการออกแบบขั้นตอนวิธีประมวลผลภาพดิจิทัลเชิงคลาสสิกให้สอดคล้องกับโครงสร้างเชิงกายภาพของสัญญาณบาร์โค้ด (360° Structure Tensor, Coarse-to-Fine Scale, Anisotropic Vertical Denoising และ Algebraic Modulo-10 Recovery) สามารถแก้ปัญหาทั้ง 3 ประการหลักได้อย่างมีประสิทธิภาพ โดยยกระดับความถูกต้องบนชุด Held-out Test จาก <strong>{bt['decoding_acc']:.1f}% เป็น {ot['decoding_acc']:.1f}%</strong> ลดเวลาประมวลผลภาพ 9MP ลง <strong>{sp['speedup_x']:.1f} เท่า</strong> (เหลือเฉลี่ย <strong>{sp['mean_coarse_ms']:.1f} ms</strong>) และคงความถูกต้องของ Checksum Integrity ที่ <strong>{ot['checksum_integrity']:.1f}% (0 False Positives)</strong></p>
    <p><strong>แนวทางพัฒนาต่อ (Future Work):</strong> (1) เพิ่มขั้นตอนวิธี 1D Wiener หรือ Richardson-Lucy Deconvolution ใน Stage 4 เพื่อลดความพร่ามัวจากภาพหลุดโฟกัส และ (2) เพิ่มตารางถอดรหัสมาตรฐาน Code-128 และ EAN-8 ใน Stage 5 เพื่อขยายความสามารถในการรองรับป้ายสินค้าที่หลากหลายยิ่งขึ้น</p>

    <table>
      <tr><th class="left">สมาชิกทีม 007x</th><th>รหัสนักศึกษา</th><th class="left">บทบาทและหน้าที่ความรับผิดชอบ</th></tr>
      <tr><td class="left">นาย กรณ์ดนัย ป้องสุพรรณ (Korndanai Pongsuparn)</td><td>66080502216</td><td class="left">ออกแบบและพัฒนา Stage 1–3 (Coarse-to-Fine, 360° Structure Tensor, Hough Alignment), จัดทำชุดข้อมูลภาพถ่ายจริง 50 ภาพ และทดสอบ Speed Ablation</td></tr>
      <tr><td class="left">นาย กัมปนาท สวงโท (Kampanart Suangtho)</td><td>66080502218</td><td class="left">ออกแบบและพัฒนา Stage 4–5 (Vertical Denoise, 21-Line Fusion, Mod-10 Recovery), พัฒนา Web Studio (<code>app.py</code>), จัดทำ Poster A0 และรายงานฉบับสมบูรณ์</td></tr>
    </table>

    <div class="qr-row">
      <img src="{imgs['qr']}" alt="GitHub QR">
      <div>
        <strong>Reproducibility &amp; Source Code Repository:</strong><br>
        <code>{REPO_URL}</code><br>
        Run <code>python evaluate.py</code> to reproduce all tables, figures, and <code>outputs/evaluation_results.json</code>.
      </div>
    </div>

    <p style="font-size: 8.3pt; color: #475569;"><strong>เอกสารอ้างอิง (References):</strong> [1] R. C. Gonzalez &amp; R. E. Woods, <em>Digital Image Processing</em> (4th Ed.). [2] GS1 General Specifications — EAN-13 &amp; UPC-A Modulo-10 Check Digit Standard. [3] O. Gallo &amp; R. Manduchi, "Reading 1D Barcodes with Mobile Phones Using Deformable Templates," <em>IEEE TPAMI</em>, 2011. [4] B. Jähne, <em>Digital Image Processing</em> — Local Structure Tensor Coherency.</p>
  </div>
  <div class="page-foot">
    <span>ICE415 · Team 007x · KMUTT</span>
    <span>Page 6 of 6</span>
  </div>
</section>

</body>
</html>
"""


def main() -> None:
    json_path = os.path.join(OUT_DIR, "evaluation_results.json")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    qr_path = os.path.join(OUT_DIR, "repo_qr.png")
    generate_qr(qr_path)
    v_paths = generate_poster_portrait_figures(data)

    imgs = {
        "qr": b64_img(qr_path),
        "grid": b64_img(os.path.join(OUT_DIR, "poster_fig_2x3_grid.png")),
        "steps": b64_img(os.path.join(OUT_DIR, "poster_fig_step_by_step.png")),
        "study": b64_img(os.path.join(OUT_DIR, "poster_fig_param_study.png")),
        "failures": b64_img(os.path.join(OUT_DIR, "poster_fig_failures.png")),
        "bench": b64_img(os.path.join(OUT_DIR, "benchmark_summary.png")),
        "v_grid": b64_img(v_paths["v_grid"]),
        "v_steps": b64_img(v_paths["v_steps"]),
        "v_study": b64_img(v_paths["v_study"]),
    }

    poster_html = os.path.join(BASE_DIR, "_tmp_poster.html")
    report_html = os.path.join(BASE_DIR, "_tmp_report.html")
    doc_dir = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "Doc"))
    out_pdf_dir = doc_dir if os.path.isdir(doc_dir) else BASE_DIR
    poster_pdf = os.path.join(out_pdf_dir, "POSTER_A0.pdf")
    report_pdf = os.path.join(out_pdf_dir, "REPORT_6_PAGES.pdf")

    with open(poster_html, "w", encoding="utf-8") as f:
        f.write(build_poster_html(data, imgs))
    with open(report_html, "w", encoding="utf-8") as f:
        f.write(build_report_html(data, imgs))

    try:
        render_html_to_pdf(poster_html, poster_pdf)
        render_html_to_pdf(report_html, report_pdf)
    finally:
        for tmp in (poster_html, report_html):
            if os.path.exists(tmp):
                os.remove(tmp)


if __name__ == "__main__":
    main()
