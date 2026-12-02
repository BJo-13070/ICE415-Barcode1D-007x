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
      <div class="poster-subtitle">ระบบค้นหาและถอดรหัสบาร์โค้ด 1 มิติแบบไม่ใช้ AI (100% Classical DIP) แก้ปัญหาสแกนช้าบนภาพ 9MP, สัญญาณรบกวนสูง และเส้นบาร์โค้ดขาด 1–4 เส้น</div>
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
        <p><strong>Input:</strong> A 9MP smartphone photo (<code>2252×4000</code>) of a tilted, noisy, or torn 1D barcode label. <strong>Output:</strong> Localized bounding box and verified 13-digit EAN-13/UPC-A code (or safe reject).</p>
        <p class="th">Cashiers and warehouse staff waste time and make typos typing 13 digits by hand whenever glare, 90° angle, or 1–4 missing bars stall scanners (แคชเชียร์/คลังสินค้าต้องพิมพ์เลข 13 หลักเองเมื่อบาร์โค้ดเอียง มี noise หรือขาดจนสแกนไม่ได้).</p>
      </div>

      <!-- PANEL 2 -->
      <div class="panel p-slate" style="flex: 1;">
        <div class="tpl-head">
          <div class="num-badge bg-slate">2</div>
          <div class="tpl-titles">
            <div class="tpl-en c-slate">Dataset &amp; Ground Truth</div>
            <div class="tpl-th">ชุดข้อมูลและเฉลยอ้างอิง</div>
          </div>
          <span class="tpl-tag">50 Images (18/32)</span>
        </div>
        <div class="fig-group">
          <div class="fig-wrap">
            <img src="{imgs['v_grid']}" alt="3x2 Real Sample Images">
          </div>
          <div class="caption">Fig 1. Sampled 3×2 range of conditions: raw S25 Ultra photos (90°, cluttered tilt, dark background) plus 1:1 native-resolution heavy noise (σ=70), 3-bar physical cut, and glare variants.</div>
        </div>

        <table>
          <tr>
            <th class="left" style="width: 34%;">Property</th>
            <th class="left">Value</th>
          </tr>
          <tr>
            <td class="left"><strong>Images</strong></td>
            <td class="left"><strong>50</strong> (min 40): 16 raw + 34 native <code>1040×1040</code> crops</td>
          </tr>
          <tr>
            <td class="left"><strong>Capture device</strong></td>
            <td class="left">Samsung Galaxy S25 Ultra (<code>2252×4000</code>) &amp; team phone</td>
          </tr>
          <tr>
            <td class="left"><strong>Lighting conditions</strong></td>
            <td class="left">Indoor fluorescent, specular glare, diagonal shadow, dark ISO</td>
          </tr>
          <tr>
            <td class="left"><strong>Ground truth by</strong></td>
            <td class="left">Both members (~2 hrs): read digits, verify Mod-10 &amp; draw bbox</td>
          </tr>
          <tr>
            <td class="left"><strong>Dev / Test split</strong></td>
            <td class="left"><strong>18 Dev</strong> (tuning) / <strong>32 Held-out Test</strong> (final eval)</td>
          </tr>
        </table>

        <div class="note-box">
          <p class="th"><strong>Ground Truth &amp; Image Ownership:</strong> All 16 base product photos were taken by Team 007x ourselves (zero external/third-party images). Both members labelled and Modulo-10 cross-checked all 13-digit codes and tight bounding boxes before splitting Dev/Test.</p>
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
            <div class="tpl-th">วิธีการ (100% Classical DIP · Zero AI)</div>
          </div>
        </div>

        <!-- PIPELINE DIAGRAM -->
        <div class="pipe-diagram">
          <div class="p-node"><div class="pn-k">Input</div><div class="pn-v">9MP Photo</div></div>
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
          <div class="caption">Fig 2. Step-by-step output on the SAME broken-3-bar image (<code>rbroken_03_3bar_vert</code>): Coarse ROI → Tensor Coherency → CCA → Hough Align → Vertical Denoise 21 Lines → Mod-10 solves digit <code>4</code> → <strong>8854060607011</strong>.</div>
        </div>

        <!-- 1-LINE REASONS & SETTLED PARAMETERS -->
        <div class="method-list">
          <div class="m-item"><strong>S1 Coarse Scale (<code>max_loc_dim=1100</code>, MAD guard):</strong> Downscales localization while keeping full-res decode crops; cuts 9MP time {sp['speedup_x']:.1f}× ({sp['mean_no_coarse_ms']:.1f} → {sp['mean_coarse_ms']:.1f} ms).</div>
          <div class="m-item"><strong>S2 Structure Tensor (<code>σ<sub>w</sub></code> + Sobel bridge):</strong> Measures 360° bar coherency and rejects 2D QR/text; directional <code>|Gx|−|Gy|</code> drops 45°/90° shots.</div>
          <div class="m-item"><strong>S3 Bar-Normal Align + Hough (<code>±18°</code>):</strong> Rotates along ½ atan2(2J<sub>xy</sub>, J<sub>xx</sub>−J<sub>yy</sub>) instead of raw contours so scanlines cross bars at 90°.</div>
          <div class="m-item"><strong>S4 Vertical Blur (<code>1×k<sub>v</sub></code>, <code>21</code> scanlines):</strong> Smooths strictly along bars via 25/50/75% fusion; 2D Gaussian smears 1T edges.</div>
          <div class="m-item"><strong>S5 7-bit LUT + 3-Tier Recovery:</strong> Center-Guard <code>01010</code> anchor + unique Mod-10 inverse (<code>gcd(3,10)=1</code>) + tear guard stops false reads (0 FP). All parameters tuned on 18 Dev images only.</div>
        </div>
      </div>

      <!-- PANEL 4 (PURPLE = OUR OWN TWIST) -->
      <div class="panel p-purple" style="flex: 0 0 auto;">
        <div class="tpl-head">
          <div class="num-badge bg-purple">4</div>
          <div class="tpl-titles">
            <div class="tpl-en c-purple">Our Own Twist</div>
            <div class="tpl-th">มุมของเราเอง (Creativity Claim)</div>
          </div>
          <span class="tpl-tag">+10 Bonus Marks</span>
        </div>

        <div class="callout-purple">
          <p>We claim <strong>F2 (+4)</strong>, <strong>F3 (+3)</strong>, and <strong>F4 (+3)</strong>: combining 1D vertical-only denoising with Center-Guard anchoring and unique Mod-10 erasure recovery solves 1–4 missing bars where standard Otsu scores <code>0%</code> (<strong>F2</strong>), on a custom 50-image S25 Ultra dataset with real tears and heavy ISO grain (<strong>F3</strong>). We rigorously compare Baseline vs Ours on 32 held-out Test images plus a 9MP speed ablation (<code>{sp['speedup_x']:.1f}×</code> faster, <code>0 FP</code>) (<strong>F4</strong>).</p>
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
          <div class="caption">Fig 3. Parameter studies on 4 real bases: (A) Missing 0–5 vertical bars (Ours <code>[100, 75, 75, 50, 25, 0]%</code> vs Baseline <code>[25, 0, 0, 0, 0, 0]%</code>); (B) Gaussian noise σ = 0..80. Test latency: <code>{ot['mean_ms']:.1f} ms</code> (Med <code>{ot['median_ms']:.1f} ms</code>), Mean IoU: <code>{bt['mean_iou']:.3f} → {ot['mean_iou']:.3f}</code>.</div>
        </div>

        <div class="callout-amber">
          <p class="th"><strong>Why These Metrics Fit:</strong> Retail checkout requires exact 13-digit match and <strong>100% Checksum Integrity (0 FP)</strong> so damaged barcodes never mischarge, while <strong>9MP Latency</strong> proves mobile viability (8/8 = 100% on Shadow &amp; 45°–180° Skew).</p>
        </div>
      </div>

      <!-- PANEL 6 (RED = FAILURE CASES) -->
      <div class="panel p-red" style="flex: 0 0 auto;">
        <div class="tpl-head">
          <div class="num-badge bg-red">6</div>
          <div class="tpl-titles">
            <div class="tpl-en c-red">Failure Cases</div>
            <div class="tpl-th">กรณีที่พัง (3 Real Failing Inputs)</div>
          </div>
        </div>

        <div class="fig-group">
          <div class="fig-wrap">
            <img src="{imgs['failures']}" alt="3 Actual Real Failing Inputs">
          </div>
          <div class="caption">Fig 4. Actual failing real photos showing localized ROI (when found) and safe <code>REJECTED (None)</code> output (0 False Positives).</div>
        </div>

        <div class="callout-red">
          <ul>
            <li class="th"><strong>1. Nivea Bottle (<code>real_03</code>) — Stage 2/4:</strong> Specular flash glare + curved text inside quiet zone break 1D bar continuity → <em>Fix:</em> glare inpainting.</li>
            <li class="th"><strong>2. Skechers Shelf UPC-A (<code>225900</code>) — Stage 4/5:</strong> Shallow-DoF camera defocus merges <code>1T</code> bars below Nyquist → <em>Fix:</em> 1D Wiener deblurring.</li>
            <li class="th"><strong>3. Code-128 Plushie Tag (<code>225906</code>) — Stage 5:</strong> Localized cleanly, then Mod-10/95-bit gate rejects non-EAN-13 symbology → <em>Fix:</em> Code-128 LUT.</li>
          </ul>
        </div>
      </div>

      <!-- PANEL 7 -->
      <div class="panel p-slate" style="flex: 0 0 auto;">
        <div class="tpl-head">
          <div class="num-badge bg-slate">7</div>
          <div class="tpl-titles">
            <div class="tpl-en c-slate">Conclusion &amp; Limits</div>
            <div class="tpl-th">สรุปและข้อจำกัด</div>
          </div>
        </div>
        <p><strong>Works:</strong> Reaches <strong>{ot['decoding_acc']:.1f}%</strong> Held-out Test decode (4.2× Baseline), <strong>{sp['speedup_x']:.1f}×</strong> faster 9MP localization (<code>{sp['mean_coarse_ms']:.1f} ms</code>), and <strong>0 FP</strong> on clean, skewed, noisy, and 1–4 bar broken labels.</p>
        <p><strong>Does Not Work:</strong> Fails on strong optical defocus (<code>225900</code>), severe tears wiping ≥5 bars or 2+ digits, and non-EAN-13/UPC-A codes (<code>225906</code>).</p>
        <p class="th"><strong>With one more month, we would:</strong> add 1D Wiener deconvolution in Stage 4 for shelf defocus and a Code-128 lookup table in Stage 5 (ถ้ามีเวลาอีก 1 เดือน เราจะเพิ่ม 1D deconvolution แก้ภาพเบลอ และรองรับ Code-128).</p>
      </div>
    </section>

  </main>

  <!-- PANEL 8: FULL-WIDTH BOTTOM REFERENCES & IMAGE CREDITS -->
  <footer class="panel p-slate panel-bottom">
    <div class="tpl-head" style="padding-bottom: 1.5mm;">
      <div class="num-badge bg-slate">8</div>
      <div class="tpl-titles" style="flex-direction: row; align-items: baseline; gap: 5mm;">
        <div class="tpl-en c-slate">References &amp; Image Credits</div>
        <div class="tpl-th" style="margin-top: 0;">เอกสารอ้างอิงและเครดิตภาพ</div>
      </div>
      <span class="tpl-tag">All Metrics Verified via <code>python evaluate.py</code></span>
    </div>
    <p class="refs-line">
      <strong>References:</strong> [1] R. C. Gonzalez &amp; R. E. Woods, <em>Digital Image Processing</em> (4th Ed.). &nbsp;·&nbsp;
      [2] GS1 General Specifications (EAN-13 / UPC-A Symbology &amp; Mod-10 Checksum). &nbsp;·&nbsp;
      [3] O. Gallo &amp; R. Manduchi (2011), <em>Reading 1D Barcodes with Mobile Phones Using Deformable Templates</em>, IEEE TPAMI. &nbsp;·&nbsp;
      [4] B. Jähne, <em>Digital Image Processing</em> (Local Structure Tensor Coherency). &nbsp;&nbsp;|&nbsp;&nbsp;
      <strong>Image Credits:</strong> 100% captured by Team 007x (KMUTT) — zero third-party images used. &nbsp;&nbsp;|&nbsp;&nbsp;
      <strong>Code:</strong> <code>{REPO_URL}</code>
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

    sp_rows_html = "\n".join(
        f"<tr><td class='left'><code>{r['filename']}</code> ({r['id']})</td><td>{r['shape']}</td><td>{r['no_coarse_ms']:.1f} ms</td><td><strong>{r['coarse_ms']:.1f} ms</strong></td><td><strong>{r['speedup']:.1f}x</strong></td></tr>"
        for r in sp["samples"]
    )

    fail_rows_html = ""
    for r in ours_rows:
        if r["is_failure_case"]:
            fail_rows_html += (
                f"<tr><td class='left'><code>{r['filename']}</code></td><td>{r['split']}</td>"
                f"<td><code>{r['ground_truth_code']}</code></td><td><code>{r['predicted_code'] or 'REJECTED'}</code></td>"
                f"<td>{r['iou']:.2f}</td><td class='left'>{r['description']}</td></tr>"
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
      <strong>บทคัดย่อ (Abstract):</strong> รายงานฉบับนี้นำเสนอการปรับปรุงระบบค้นหาและถอดรหัสบาร์โค้ด 1 มิติ (EAN-13 / UPC-A) ด้วยวิธีการประมวลผลภาพดิจิทัลแบบคลาสสิก 100% (ไม่ใช้ Deep Learning หรือ AI) เพื่อแก้ไขข้อบกพร่องหลัก 3 ประการจากการนำเสนอครั้งก่อน ได้แก่ (1) ความเร็วในการประมวลผลภาพสมาร์ตโฟนความละเอียด 9MP (<code>2252×4000</code> px) ที่ล่าช้า, (2) การทดสอบบนภาพสังเคราะห์ที่ขาดความสมจริงเมื่อเทียบกับภาพถ่ายจริงจากกล้อง Samsung Galaxy S25 Ultra ที่มีสัญญาณรบกวนและความเอียง, และ (3) การไม่สามารถถอดรหัสบาร์โค้ดที่เส้นขาดหายไป 1–4 เส้น ระบบใหม่ผสาน <em>Coarse-to-Fine Scale Localization</em>, <em>Rotation-Invariant Structure Tensor</em> (0°–360°), <em>Anisotropic Vertical-Only Denoising</em>, <em>21-Line Order-Statistic Fusion</em> และ <em>3-Tier Algebraic Mod-10 Erasure Recovery</em> ผลทดสอบบนชุด Held-out Test (32 ภาพจากชุดข้อมูลจริง 50 ภาพ) แสดงให้เห็นว่าอัตราการถอดรหัสแม่นยำเพิ่มขึ้นจาก <strong>{bt['decoding_acc']:.1f}% → {ot['decoding_acc']:.1f}%</strong>, ความแม่นยำการระบุตำแหน่งเพิ่มจาก <strong>{bt['localization_acc']:.1f}% → {ot['localization_acc']:.1f}%</strong>, ลดเวลาประมวลผลภาพ 9MP ลง <strong>{sp['speedup_x']:.1f}×</strong> ({sp['mean_no_coarse_ms']:.1f} ms → <strong>{sp['mean_coarse_ms']:.1f} ms</strong>) และคงความถูกต้องของ Checksum ที่ <strong>100.0% (0 False Positives)</strong>
    </div>

    <h2>1. ปัญหาและแรงจูงใจ (Problem Statement &amp; Instructor Feedback)</h2>
    <p>ในการออกแบบระบบสแกนบาร์โค้ด 1 มิติสำหรับใช้งานจริงบนภาพถ่ายมือถือ ระบบ Baseline เดิมที่ใช้ Single-Scale Sobel + Otsu 1-Scanline ประสบข้อจำกัดสำคัญ 3 ด้านตามข้อเสนอแนะของอาจารย์ผู้สอน:</p>
    <ul>
      <li><strong>ความเร็วต่ำบนภาพความละเอียดสูง (9MP Latency):</strong> การคำนวณ Gradient, Morphological Closing และ Connected Components บนภาพขนาด <code>2252×4000</code> px โดยตรงใช้เวลา 436–475 ms ต่อภาพ และมากกว่า 600 ms เมื่อรวมการหมุนค้นหาหลายมุม</li>
      <li><strong>ข้อจำกัดของชุดข้อมูลเดิมและ Noise บนภาพจริง:</strong> ภาพถ่ายจริงจากกล้อง <strong>Samsung Galaxy S25 Ultra</strong> มักมีมุมหมุน 90° (แนวตั้ง), มุมเอียง 45°, พื้นผิวโค้ง (กระป๋อง/ขวด), เงาสะท้อน และสัญญาณรบกวน ISO ซึ่งทำให้การทำ 2D Gaussian/Median blur แบบทั่วไปทำลายความคมชัดของแท่งบาร์ขนาด 1 module (<code>1T</code>) จนอ่านไม่ได้</li>
      <li><strong>การทนทานต่อความเสียหายของเส้นบาร์โค้ด (Missing 1–4 Bars):</strong> รอยขาด รอยขีดข่วน หรือแสงสะท้อนที่ทำลายเส้นบาร์ 1–4 เส้น หรือทำลายขอบ Start/End Guard (<code>101</code>) ทำให้ตัวถอดรหัสแบบ Exact LUT ล้มเหลวทันที</li>
    </ul>

    <h2>2. ชุดข้อมูลฐานภาพถ่ายจริง (Option B Real-Centric Dataset, 50 Images)</h2>
    <p>เราสร้างชุดข้อมูล <strong>Option B (100% Real-Photo Derived)</strong> จำนวน 50 ภาพ โดยใช้ภาพถ่ายจริง 16 ภาพเป็นฐานหลัก (รวมภาพจาก Samsung Galaxy S25 Ultra 13 ภาพ) และสร้างภาพความเสื่อมสภาพเชิงกายภาพบน <strong>1:1 Native-Resolution Crop (<code>1040×1040</code> px)</strong> เพื่อไม่ให้บาร์โค้ดหดตัวต่ำกว่าเกณฑ์ Nyquist (&lt;1 px/module) พร้อมแบ่งแยกชุดข้อมูลอย่างเคร่งครัดเพื่อป้องกัน Data Leakage: <strong>Dev Split = {od['total']} ภาพ</strong> (สำหรับปรับจูนพารามิเตอร์) และ <strong>Held-out Test Split = {ot['total']} ภาพ</strong> (สำหรับวัดผลขั้นสุดท้ายเท่านั้น)</p>

    <div class="fig">
      <img src="{imgs['grid']}" alt="2x3 Real Dataset Samples" style="max-height: 55mm;">
      <div class="fig-cap">รูปที่ 1: ตัวอย่างภาพในชุดข้อมูล Option B — แถวบน: ภาพถ่ายจริง 100% จาก S25 Ultra (มุมตั้ง 90°, พื้นหลังรก, พื้นมืด); แถวล่าง: ภาพจริงที่ผ่านสัญญาณรบกวนหนัก (σ=70), รอยขาดแนวตั้ง 3 เส้น และแสงสะท้อนเฉียง</div>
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

    <h2>3. ระเบียบวิธีวิจัย: สถาปัตยกรรม Classical DIP 5 ขั้นตอน (Zero AI/DL)</h2>

    <h3>Stage 1: Coarse-to-Fine Scale Localization &amp; MAD Noise Guard</h3>
    <p>เพื่อแก้ปัญหาความเร็วบนภาพ 9MP (<code>2252×4000</code> = 9,008,000 พิกเซล) ระบบทำการย่อภาพสำหรับการค้นหาตำแหน่ง (Localization Scale) ให้ด้านยาวสุดไม่เกิน <code>max_loc_dim = 1100 px</code> (ลดจำนวนพิกเซลลง <strong>~13×</strong>) จากนั้นจึงคำนวณ Bounding Box กลับไปยังพิกัดภาพต้นฉบับและครอบภาพความละเอียดเต็ม (Full-Resolution Crop) มาใช้ถอดรหัส ช่วยรักษาขอบแท่งบาร์ขนาด 1 module ให้คมชัดสมบูรณ์ นอกจากนี้ยังประเมินระดับสัญญาณรบกวนแบบ Impulse อัตโนมัติด้วย Median Absolute Deviation (MAD) ของตัวกรอง Laplacian เพื่อสลับใช้ Median 3×3 เฉพาะเมื่อตรวจพบ Salt &amp; Pepper หนัก</p>

    <h3>Stage 2: Rotation-Invariant Structure Tensor Localization (0°–360°)</h3>
    <p>แทนที่จะใช้ตัวกรอง <code>|Gx| - |Gy|</code> ซึ่งตรวจจับได้เฉพาะบาร์โค้ดแนวนอน 0° เราคำนวณ <strong>Structure Tensor</strong> ของภาพที่ปรับความเปรียบต่างด้วย CLAHE ภายในหน้าต่าง Gaussian σ<sub>w</sub>:</p>
    <div class="math-box">
      <strong>Structure Tensor Coherency &amp; Orientation:</strong><br>
      ให้ <code>J_xx = G_σ * (Gx²)</code>, <code>J_yy = G_σ * (Gy²)</code>, <code>J_xy = G_σ * (Gx·Gy)</code><br>
      • <strong>Directional Gradient Coherence:</strong> <code>C(x,y) = √((J_xx − J_yy)² + 4·J_xy²)</code> (มีค่าสูงสำหรับแถบขนาน 1 มิติทุกมุม 0°–360° และมีค่าต่ำสำหรับ QR Code 2 มิติที่มีแรงตั้งฉากสมดุล)<br>
      • <strong>Anisotropy Score (แยก 1D vs QR/Text):</strong> <code>A = √((J_xx−J_yy)² + 4J_xy²) / (J_xx + J_yy + ε)</code><br>
      • <strong>Sobel Directional Fallback:</strong> เมื่อบาร์โค้ดมีรอยขาดกว้างแนวตั้งจนแบ่งก้อน Tensor เป็น 2 ซีก (เช่น ขาด 3–4 เส้น) ระบบเปิดใช้ Directional Sobel Closure ทั้งแกน 0° และ 90° อัตโนมัติเพื่อเชื่อมต่อซีกซ้ายและขวาเข้าด้วยกัน
    </div>

    <h3>Stage 3: Dominant Bar-Normal Alignment &amp; Fine Hough Deskewing</h3>
    <p>จากมุมเฉลี่ยของ Structure Tensor ใน ROI: <code>θ = 0.5 · atan2(2·J_xy, J_xx − J_yy)</code> ระบบทำการหมุนภาพความละเอียดเต็มแบบหยาบ (Coarse 0°–360° Alignment) ให้แถบบาร์ตั้งตรงในแนวตั้ง จากนั้นตรวจจับมุมเอียงละเอียด (±18°) ด้วย Canny Edge + Standard Hough Line Transform เพื่อปรับให้ทุกเส้น Scanline ตั้งฉากกับแถบบาร์โค้ด ตัดขอบพื้นหลังและ Guard หนาส่วนเกินออกด้วย Margin-Trimming</p>

    <div class="math-box">
      <strong>เหตุใด Coarse-to-Fine จึงเร็วขึ้น 8.5× โดยไม่เสียความแม่นยำ?</strong><br>
      งานคลาสสิกที่มีต้นทุนสูง (CLAHE, Sobel, Structure Tensor 3 ช่อง, Morphological Closing <code>(3,21)</code> และ CCA) ถูกรันบนภาพย่อ <code>1100 px</code> ในขณะที่ Stages 3–5 ทำงานเฉพาะบน ROI ขนาดเล็ก (~300×150 px) จากภาพต้นฉบับ 9MP จึงได้ทั้งความเร็วระดับ Real-time และความละเอียดระดับ Sub-pixel พร้อมกัน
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
    <p>บาร์โค้ด 1 มิติมีความถี่เชิงพื้นที่สูงในแกนแนวนอน (X) แต่มีความซ้ำซ้อนสูงในแกนแนวตั้ง (Y) การใช้ Gaussian Blur แบบ 2D จะทำให้แท่งสีดำขนาด <code>1T</code> เบลอผสมกับช่องว่างสีขาวข้างเคียง ดังนั้นเราจึงออกแบบตัวกรองแบบ <strong>Anisotropic Vertical-Only Box/Median Strip (Kernel <code>1 × k_v</code>)</strong> ที่เกลี่ยสัญญาณเฉพาะตามแนวตั้งเท่านั้น ทำให้สามารถลด Gaussian noise ได้ถึง σ=60 และกำจัดรอยขาดเฉียงได้โดยแท่ง <code>1T</code> ในแกน X ไม่เบลอเลย จากนั้นสกัดเส้นสแกนขนาน 21 เส้น (ช่วง 15%–85% ของความสูงบาร์โค้ด) และสร้างโปรไฟล์รวม 3 ชุด ได้แก่ <code>fused_median (50%)</code>, <code>fused_dark (25% percentile)</code> และ <code>fused_bright (75% percentile)</code> พร้อม Adaptive Background Thresholding</p>

    <h3>Stage 5: Vectorized LUT Decoding &amp; 3-Tier Algebraic Broken Barcode Recovery</h3>
    <p>เปลี่ยนแถวสแกนเป็นบิต 95 โมดูลด้วย Run-Length Vector Normalization (<code>95 × width</code>) พร้อม 7-bit Lookup Table ความเร็ว O(1) และเมื่อการถอดรหัสมาตรฐานไม่ผ่าน (เช่น กรณีเส้นบาร์ขาด 1–4 เส้น) ระบบจะทำงานตามลำดับ 3 ระดับ:</p>
    <ul>
      <li><strong>Tier 1 — Multi-Scanline Consensus &amp; Order-Statistic Fusion:</strong> รวมข้อมูลแถวที่ดีเหนือและใต้รอยขาดเข้าด้วยกัน ใช้ได้ผลทันทีกับรอยขีดข่วนแนวเฉียง (<code>rbroken_05/06</code>) และรอยขาดความสูงบางส่วน (<code>rbroken_08/09</code>)</li>
      <li><strong>Tier 2 — Center-Guard <code>01010</code> Matched Filter Anchor:</strong> เมื่อขอบ Start Guard (<code>101</code>) หรือ End Guard (<code>101</code>) ถูกทำลายจนหา Span ไม่เจอ ระบบใช้ตัวกรอง <code>01010</code> หาจุดกึ่งกลางบาร์โค้ดและคำนวณระยะพิกเซลต่อโมดูล <code>u_hat</code> จากฝั่งที่สมบูรณ์ไปฉายหาขอบอีกฝั่งแทน</li>
      <li><strong>Tier 3 — Algebraic Modulo-10 Erasure Recovery:</strong> สำหรับรอยขาดทะลุแนวตั้งที่ทำลายหลักตัวเลขไป 1 หลัก (เช่น <code>rbroken_03_3bar_vert</code>) สมการ Checksum ของ EAN-13 กำหนดว่า <code>Σ<sub>i=1</sub><sup>13</sup> w<sub>i</sub> · d<sub>i</sub> ≡ 0 (mod 10)</code> โดยน้ำหนัก <code>w<sub>i</sub> ∈ {{1, 3}}</code> เนื่องจาก <code>gcd(1, 10) = gcd(3, 10) = 1</code> จึงมีตัวผกผันการคูณใน mod 10 เสมอ (<code>3⁻¹ ≡ 7 (mod 10)</code>) ทำให้สามารถแก้สมการหาหลักที่หายไปได้คำตอบเดียวโดยตรง ภายใต้เงื่อนไข <strong>Physical White-Tear Contradiction Guard</strong> (ห้ามทายช่องขาวล้วนที่มีแท่งหมึกจริงหลงเหลือขัดแย้งกับแม่แบบ) และจำกัดเฉพาะ Region ที่ผ่าน Primary Alignment เพื่อรับประกัน <strong>0 False Positives</strong></li>
    </ul>

    <div class="fig">
      <img src="{imgs['steps']}" alt="Step-by-Step Pipeline Diagram" style="max-height: 92mm;">
      <div class="fig-cap">รูปที่ 2: การทำงานทีละขั้นตอนบนภาพเดียวกัน (<code>rbroken_03_3bar_vert</code> — ภาพจริง S25 Ultra ที่ถูกลบ 3 เส้นแนวตั้ง): (1) Coarse-to-Fine Bounding Box, (2) Structure Tensor Coherency, (3) Morph + CCA, (4) 0°–360° Align + Hough Deskew, (5) 21 Scanlines + Vertical Denoise, (6) 1D Adaptive Signal และการแก้สมการ Mod-10 กู้คืนหลักที่ 3 ได้รหัส <strong>8854060607011</strong></div>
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
    <p style="font-size: 8.4pt; color: #475569;"><em>*หมายเหตุ: Baseline มีเวลาเฉลี่ย 60.6 ms เนื่องจากล้มเหลวตั้งแต่ด่าน Localization และหยุดทำงานเร็ว (Early-reject) ใน 85.7% ของภาพ Test ขณะที่การวัดความเร็วที่ยุติธรรมแบบ Apples-to-Apples บนภาพ S25 Ultra 9MP แสดงในตาราง Speed Ablation ด้านล่าง</em></p>

    <h2>4.1 การทดสอบลดเวลาประมวลผลบนภาพถ่าย 9MP (Coarse-to-Fine Speed Ablation)</h2>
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
    <h2>4.3 การทดสอบพารามิเตอร์แบบควบคุม (Controlled Parameter Studies)</h2>
    <p>เพื่อพิสูจน์ขอบเขตความสามารถเชิงปริมาณนอกเหนือจากชุด Test เราทดสอบภาพถ่ายจริง 4 ภาพฐานภายใต้การปรับค่าระดับความเสียหายทีละขั้น: (A) ลบเส้นบาร์โค้ดแนวตั้งเพิ่มจาก 0 ถึง 5 เส้น และ (B) เพิ่ม Gaussian Noise ตั้งแต่ σ=0 ถึง σ=80 ผลลัพธ์ดังแสดงในรูปที่ 3:</p>
    <ul>
      <li><strong>Sweep A — Broken Bars (0–5 เส้น):</strong> Baseline ตกเหลือ <strong>0% ทันทีที่ขาด 1 เส้น</strong> (<code>{sb['baseline_acc']}</code>) ขณะที่ Ours ทำได้ <strong>100%, 75%, 75%, 50%, 25%, 0%</strong> ตามลำดับ และเริ่มแตะขีดจำกัดเมื่อขาด ≥5 เส้น (ข้ามหลายหลักพร้อมกัน)</li>
      <li><strong>Sweep B — Gaussian Noise (σ=0..80):</strong> Baseline ได้เพียง <code>{sn['baseline_acc']}</code> ขณะที่ Ours รักษาความแม่นยำ <strong>100% → 75% (σ=20) → 25% (σ=40–60)</strong> ด้วย Vertical-Only Blur และ Adaptive Thresholding</li>
    </ul>

    <div class="fig">
      <img src="{imgs['study']}" alt="Parameter Studies" style="max-height: 53mm;">
      <div class="fig-cap">รูปที่ 3: กราฟ Parameter Studies เปรียบเทียบ Baseline กับ Ours เมื่อเพิ่มจำนวนเส้นที่ขาด (ซ้าย) และเพิ่มสัญญาณรบกวน Gaussian Noise σ (ขวา)</div>
    </div>

    <h2>5. การวิเคราะห์กรณีล้มเหลวและข้อจำกัด (Failure Case Analysis)</h2>
    <p>ในชุดข้อมูล 50 ภาพ เรากำหนดชุด Failure Cases จำนวน 7 ภาพ (3 ภาพถ่ายจริงที่ล้มเหลว + 4 ภาพวิกฤตสังเคราะห์) เพื่อตรวจสอบความซื่อสัตย์ของระบบ (Strict Rejection): <strong>ทุกภาพในหมวดนี้ถูกปฏิเสธอย่างถูกต้อง (Predicted = Rejected, False Positives = 0)</strong></p>

    <div class="fig">
      <img src="{imgs['failures']}" alt="3 Actual Real-World Failures" style="max-height: 41mm;">
      <div class="fig-cap">รูปที่ 4: ตัวอย่างภาพถ่ายจริง 3 ภาพที่ไม่ผ่าน พร้อมระบุ Stage และสาเหตุความล้มเหลวเชิงคลาสสิกอย่างชัดเจน</div>
    </div>

    <table style="font-size: 7.9pt;">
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
    <h2>5.1 ตารางสรุปรูปแบบความล้มเหลวและการแก้ไขเชิงวิศวกรรม (F1–F4 Engineering Matrix)</h2>
    <table>
      <tr>
        <th class="left">Failure Mode</th>
        <th class="left">อาการที่พบ</th>
        <th class="left">สาเหตุหลัก (Root Cause)</th>
        <th class="left">การแก้ไขแบบ Classical DIP &amp; ข้อจำกัดที่เหลือ</th>
      </tr>
      <tr>
        <td class="left"><strong>F1: Guard &amp; Partial Wipe</strong></td>
        <td class="left">ขอบ Start/End เสียหาย ทำให้สกัด 95 โมดูลผิดพลาด</td>
        <td class="left">ตัวถอดรหัสเดิมอ้างอิงเฉพาะขอบนอกซ้าย-ขวา (<code>101</code>)</td>
        <td class="left">ใช้ Center-Guard <code>01010</code> Matched Filter + Projection (ผ่าน <code>rbroken_11/12</code>)</td>
      </tr>
      <tr>
        <td class="left"><strong>F2: 45° / 90° Orientation</strong></td>
        <td class="left">บาร์โค้ดแนวตั้งหรือทแยงไม่ถูกล้อมกรอบ</td>
        <td class="left"><code>|Gx|-|Gy|</code> สูญเสียสัญญาณที่มุม 45° และเป็นลบที่ 90°</td>
        <td class="left">ใช้ Structure Tensor Coherency 360° (ผ่าน <strong>8/8 = 100%</strong> ในหมวด 04)</td>
      </tr>
      <tr>
        <td class="left"><strong>F3: Heavy Grain &amp; Cuts</strong></td>
        <td class="left">Gaussian blur 2D ทำให้เส้นเล็ก <code>1T</code> กลืนกัน</td>
        <td class="left">Kernel แนวนอนผสมขอบขาว-ดำที่ความถี่สูง</td>
        <td class="left">ใช้ Vertical-only <code>(1, k_v)</code> + 21-line fusion + Mod-10 (กู้คืน <code>rbroken_03</code>)</td>
      </tr>
      <tr>
        <td class="left"><strong>F4: Defocus / Severe Break</strong></td>
        <td class="left">เบลอหนักมาก (σ≥12) หรือขาด ≥5 เส้น / ข้าม 2+ หลัก</td>
        <td class="left">ข้อมูลความถี่สูงหายถาวรเกินขีดจำกัด Nyquist &amp; Mod-10</td>
        <td class="left">Contradiction Gate + Primary Checksum ป้องกัน <strong>0 False Positives</strong></td>
      </tr>
    </table>

    <h2>6. ระบบ Web Studio แบบโต้ตอบ (Interactive 5-Stage Web Studio)</h2>
    <p>นอกเหนือจาก Pipeline และชุดประเมินผล ทีม 007x ได้พัฒนา <code>app.py</code> เพื่อเป็น Web Studio สำหรับสาธิตการทำงานทุกขั้นตอนแบบโต้ตอบที่ <code>http://127.0.0.1:8080</code> โดยผู้ใช้งานสามารถเลือกภาพจากชุดข้อมูล Option B ทั้ง 50 ภาพ หรืออัปโหลดภาพถ่ายจากสมาร์ตโฟนเพื่อตรวจสอบผลลัพธ์ของแต่ละ Stage (Coherency map, Morph mask, Hough deskew angle, 21-scanline intensity plot และ Tier-1/2/3 recovery status) ได้แบบเรียลไทม์</p>

    <h2>7. สรุปผล แนวทางพัฒนาต่อ และบทบาทสมาชิก (Conclusion &amp; Future Work)</h2>
    <p><strong>สรุปผล:</strong> ระบบถอดรหัสบาร์โค้ด 1 มิติของ Team 007x พิสูจน์ให้เห็นว่าอัลกอริทึม Classical DIP ที่ออกแบบสอดคล้องกับโครงสร้างเชิงกายภาพของสัญญาณบาร์โค้ด (360° Structure Tensor + Coarse-to-Fine Scale + Anisotropic Vertical Denoise + Algebraic Mod-10 Recovery) สามารถแก้ปัญหาทั้ง 3 ด้านที่ได้รับคำแนะนำจากอาจารย์ได้จริง โดยเพิ่มความแม่นยำบน Held-out Test เป็น <strong>{ot['decoding_acc']:.1f}%</strong> (จาก {bt['decoding_acc']:.1f}%), เร่งความเร็วบนภาพถ่ายจริง 9MP <strong>{sp['speedup_x']:.1f} เท่า</strong> (เหลือเฉลี่ย <strong>{sp['mean_coarse_ms']:.1f} ms</strong>) และมีความน่าเชื่อถือ Checksum Integrity <strong>100.0% (0 False Positives)</strong></p>
    <p><strong>แนวทางพัฒนาต่อ (Future Work):</strong> (1) เพิ่ม 1D Wiener / Blind Deconvolution ใน Stage 4 เพื่อกู้คืนภาพ Defocus เช่น Skechers shelf tag, (2) เพิ่มตาราง Lookup สำหรับ Code-128 และ EAN-8 ใน Stage 5 เพื่อรองรับป้ายสินค้าหลายมาตรฐาน</p>

    <table>
      <tr><th class="left">สมาชิกทีม 007x</th><th>รหัสนักศึกษา</th><th class="left">หน้าที่และความรับผิดชอบหลัก</th></tr>
      <tr><td class="left">นาย กรณ์ดนัย ป้องสุพรรณ (Korndanai Pongsuparn)</td><td>66080502216</td><td class="left">ออกแบบ Stage 1–3 (Coarse-to-Fine, 360° Structure Tensor, Hough), Option B Real Dataset และ Benchmark Ablation</td></tr>
      <tr><td class="left">นาย กัมปนาท สวงโท (Kampanart Suangtho)</td><td>66080502218</td><td class="left">ออกแบบ Stage 4–5 (Vertical Denoise, 21-Line Fusion, Mod-10 Erasure Recovery), Web Studio, Poster A0 และ Report</td></tr>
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
