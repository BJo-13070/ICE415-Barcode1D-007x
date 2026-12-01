"""
Comprehensive Evaluation, Parameter Studies & Poster Figure Generator — Team 007x (KMUTT)
Evaluates Baseline vs Ours separately on Dev (18) and Held-out Test (32) splits,
runs controlled Missing-Bar (0..5 bars) and Noise (sigma 0..80) parameter studies,
and generates all publication-grade figures for the A0 Poster & 6-Page Report.
"""

import json
import os
import time
from typing import Any, Dict, List, Tuple
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import BarcodePipeline, PipelineConfig, compute_iou
from generate_dataset import _barcode_axes, _draw_oriented_cut, resize_max_side


# ICE415 Course Palette
TEAL = "#0d9488"
AMBER = "#d97706"
RED = "#dc2626"
SLATE = "#0f172a"
GRAY_BG = "#f8fafc"
BORDER = "#cbd5e1"


def _eval_split(
    pipe: BarcodePipeline,
    manifest: List[Dict[str, Any]],
    test_dir: str,
    label: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in manifest:
        img_path = os.path.join(test_dir, item["rel_path"])
        bgr = cv2.imread(img_path)
        t0 = time.perf_counter()
        res = pipe.run(bgr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        cand = res["stage2"].get("best_candidate")
        pred_bbox = cand["bbox"] if cand else (0, 0, 0, 0)
        iou = compute_iou(pred_bbox, tuple(item["ground_truth_bbox"])) if cand else 0.0
        localized_ok = iou >= 0.45

        pred_code = res["stage5"].get("code")
        succ = bool(res["stage5"].get("success"))
        decoded_ok = succ and (pred_code == item["ground_truth_code"])
        false_positive = succ and (pred_code != item["ground_truth_code"])

        rows.append(
            {
                "id": item["id"],
                "filename": item["filename"],
                "rel_path": item["rel_path"],
                "category": item["category"],
                "category_name": item["category_name"],
                "split": item["split"],
                "source_type": item.get("source_type", "real"),
                "is_failure_case": item["is_failure_case"],
                "description": item["description"],
                "ground_truth_code": item["ground_truth_code"],
                "predicted_code": pred_code,
                "iou": round(iou, 3),
                "localized_ok": localized_ok,
                "decoded_ok": decoded_ok,
                "false_positive": false_positive,
                "recovery_mode": res["stage5"].get("recovery_mode", "none"),
                "detected_angle_deg": res["stage3"].get("detected_angle_deg", 0.0),
                "valid_scanlines": res["stage5"].get("valid_scanlines_count", 0),
                "total_scanlines": res["stage5"].get("total_scanlines", 0),
                "elapsed_ms": round(elapsed_ms, 1),
                "error": res["stage5"].get("error"),
            }
        )

    def summarize(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        norm = [r for r in subset if not r["is_failure_case"]]
        fails = [r for r in subset if r["is_failure_case"]]
        fp_cnt = sum(1 for r in subset if r["false_positive"])
        return {
            "total": len(subset),
            "normal_count": len(norm),
            "failure_count": len(fails),
            "localization_acc": round(sum(r["localized_ok"] for r in norm) / max(1, len(norm)) * 100.0, 1),
            "decoding_acc": round(sum(r["decoded_ok"] for r in norm) / max(1, len(norm)) * 100.0, 1),
            "mean_iou": round(float(np.mean([r["iou"] for r in norm])) if norm else 0.0, 3),
            "checksum_integrity": round((1.0 - fp_cnt / max(1, len(subset))) * 100.0, 1),
            "false_positives": fp_cnt,
            "mean_ms": round(float(np.mean([r["elapsed_ms"] for r in norm])) if norm else 0.0, 1),
            "median_ms": round(float(np.median([r["elapsed_ms"] for r in norm])) if norm else 0.0, 1),
        }

    dev_rows = [r for r in rows if r["split"] == "dev"]
    test_rows = [r for r in rows if r["split"] == "test"]
    summary = {
        "method": label,
        "all": summarize(rows),
        "dev": summarize(dev_rows),
        "test": summarize(test_rows),
    }
    return rows, summary


def run_parameter_studies(
    manifest: List[Dict[str, Any]], test_dir: str
) -> Dict[str, Any]:
    """
    Run controlled reproducible parameter studies on 4 crisp real S25 Ultra bases:
      Study A: Missing 0..5 vertical bars (Baseline vs Ours)
      Study B: Gaussian ISO Noise sigma=0..80 (Baseline vs Ours)
    """
    base_pipe = BarcodePipeline(PipelineConfig.baseline())
    ours_pipe = BarcodePipeline(PipelineConfig())

    base_ids = [
        "real_14_glade_can",
        "real_11_interpharma_box",
        "real_10_kleankare_box",
        "real_07_raitip_pepper",
    ]
    bases = []
    for bid in base_ids:
        item = next(m for m in manifest if m["id"] == bid)
        img = cv2.imread(os.path.join(test_dir, item["rel_path"]))
        res = ours_pipe.run(img)
        cand = res["stage2"]["best_candidate"]
        bx, by, bw, bh = cand["bbox"]
        H, W = img.shape[:2]
        cx, cy = bx + bw // 2, by + bh // 2
        half = 520
        x0 = max(0, min(W - 2 * half, cx - half))
        y0 = max(0, min(H - 2 * half, cy - half))
        x1 = min(W, x0 + 2 * half)
        y1 = min(H, y0 + 2 * half)
        img_s = img[y0:y1, x0:x1].copy()
        bbox_s = (bx - x0, by - y0, bw, bh)
        pts_s = cand["orig_box_pts"].astype(np.float32) - np.array([x0, y0], dtype=np.float32)
        c, u_w, u_h, sw, sh = _barcode_axes(pts_s, float(cand.get("long_axis_deg", 0.0)))
        sbx, sby, sbw, sbh = bbox_s
        patch = img_s[max(0, sby) : sby + sbh, max(0, sbx) : sbx + sbw]
        white_col = tuple(int(v) for v in np.percentile(patch.reshape(-1, 3), 92, axis=0))
        bases.append((item["ground_truth_code"], img_s, c, u_w, u_h, sw, sh, white_col))

    # Study A: Missing 0..5 bars
    bars_sweep = [0, 1, 2, 3, 4, 5]
    study_bars = {"bars": bars_sweep, "baseline_acc": [], "ours_acc": []}
    for n_bars in bars_sweep:
        b_ok, o_ok = 0, 0
        for gt, img_s, c, u_w, u_h, sw, sh, white_col in bases:
            test_im = img_s.copy()
            if n_bars > 0:
                wf = float(n_bars) / 95.0
                _draw_oriented_cut(test_im, c, u_w, u_h, 0.28, 0.28 + wf, -0.05, 1.05, sw, sh, white_col)
            rb = base_pipe.run(test_im)
            ro = ours_pipe.run(test_im)
            b_ok += int(bool(rb["stage5"].get("success")) and rb["stage5"].get("code") == gt)
            o_ok += int(bool(ro["stage5"].get("success")) and ro["stage5"].get("code") == gt)
        study_bars["baseline_acc"].append(round(b_ok / len(bases) * 100.0, 1))
        study_bars["ours_acc"].append(round(o_ok / len(bases) * 100.0, 1))

    # Study B: Noise sigma sweep
    rng = np.random.default_rng(2026)
    sigmas = [0, 20, 40, 60, 80]
    study_noise = {"sigma": sigmas, "baseline_acc": [], "ours_acc": []}
    for sig in sigmas:
        b_ok, o_ok = 0, 0
        for gt, img_s, *_ in bases:
            if sig == 0:
                test_im = img_s.copy()
            else:
                noise = rng.normal(0.0, float(sig), img_s.shape).astype(np.float32)
                test_im = np.clip(img_s.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            rb = base_pipe.run(test_im)
            ro = ours_pipe.run(test_im)
            b_ok += int(bool(rb["stage5"].get("success")) and rb["stage5"].get("code") == gt)
            o_ok += int(bool(ro["stage5"].get("success")) and ro["stage5"].get("code") == gt)
        study_noise["baseline_acc"].append(round(b_ok / len(bases) * 100.0, 1))
        study_noise["ours_acc"].append(round(o_ok / len(bases) * 100.0, 1))

    return {"missing_bars": study_bars, "gaussian_noise": study_noise}


def run_speed_ablation(manifest: List[Dict[str, Any]], test_dir: str) -> Dict[str, Any]:
    """Apples-to-apples 4K (9MP) runtime ablation: Native Full-Res vs Coarse-to-Fine (max_loc_dim=1100)."""
    target_ids = ["real_14_glade_can", "real_11_interpharma_box", "real_13_pink_pouch"]
    no_ctf = BarcodePipeline(PipelineConfig(max_loc_dim=0, enable_full_orientation=True))
    ctf = BarcodePipeline(PipelineConfig())

    rows = []
    for tid in target_ids:
        item = next(m for m in manifest if m["id"] == tid)
        bgr = cv2.imread(os.path.join(test_dir, item["rel_path"]))
        if bgr is None:
            continue
        # Warmup once on first image so NumPy/OpenCV JIT/caches don't skew timing
        if not rows:
            _ = ctf.run(bgr)
        t0 = time.perf_counter()
        r_no = no_ctf.run(bgr)
        t_no = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        r_yes = ctf.run(bgr)
        t_yes = (time.perf_counter() - t1) * 1000.0
        rows.append({
            "id": tid,
            "filename": item["filename"],
            "shape": f"{bgr.shape[1]}x{bgr.shape[0]}",
            "no_coarse_ms": round(t_no, 1),
            "coarse_ms": round(t_yes, 1),
            "no_coarse_ok": bool(r_no["stage5"].get("success")) and r_no["stage5"].get("code") == item["ground_truth_code"],
            "coarse_ok": bool(r_yes["stage5"].get("success")) and r_yes["stage5"].get("code") == item["ground_truth_code"],
            "speedup": round(t_no / max(1.0, t_yes), 1),
        })

    mean_no = float(np.mean([r["no_coarse_ms"] for r in rows])) if rows else 0.0
    mean_yes = float(np.mean([r["coarse_ms"] for r in rows])) if rows else 0.0
    return {
        "samples": rows,
        "mean_no_coarse_ms": round(mean_no, 1),
        "mean_coarse_ms": round(mean_yes, 1),
        "speedup_x": round(mean_no / max(1.0, mean_yes), 1),
    }


# =============================================================================
# PUBLICATION-GRADE FIGURES FOR POSTER & REPORT
# =============================================================================
def save_poster_2x3_grid(manifest: List[Dict[str, Any]], test_dir: str, out_path: str) -> None:
    picks = [
        ("real_14_glade_can", "1. Raw S25 Ultra (90 deg Curved)"),
        ("real_13_pink_pouch", "2. Raw S25 Ultra (Cluttered Tilt)"),
        ("real_02_spray_bottle", "3. Raw Photo (Dark Background)"),
        ("rnoise_04_gauss70", "4. Heavy ISO Noise (sigma=70)"),
        ("rbroken_03_3bar_vert", "5. Broken Barcode (3 Bars Cut)"),
        ("rshadow_02_glare_spot", "6. Specular Glare & Shadow"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.6), dpi=240)
    fig.patch.set_facecolor("#ffffff")
    for ax, (item_id, title) in zip(axes.flat, picks):
        item = next(m for m in manifest if m["id"] == item_id)
        im = cv2.imread(os.path.join(test_dir, item["rel_path"]))
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        bx, by, bw, bh = item["ground_truth_bbox"]
        cv2.rectangle(rgb, (bx, by), (bx + bw, by + bh), (13, 148, 136), max(3, int(max(rgb.shape[:2]) / 300)))
        ax.imshow(rgb)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=SLATE, pad=5)
        ax.axis("off")
    plt.tight_layout(pad=0.8)
    plt.savefig(out_path, facecolor="#ffffff")
    plt.close(fig)


def save_poster_step_by_step(manifest: List[Dict[str, Any]], test_dir: str, out_path: str) -> None:
    """Show the SAME real S25 Ultra broken-3-bar image passing through every stage."""
    item = next(m for m in manifest if m["id"] == "rbroken_03_3bar_vert")
    bgr = cv2.imread(os.path.join(test_dir, item["rel_path"]))
    pipe = BarcodePipeline(PipelineConfig())
    res = pipe.run(bgr)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8), dpi=240)
    fig.patch.set_facecolor("#ffffff")

    # 1. Input + Localized Box
    ax = axes[0, 0]
    ax.imshow(cv2.cvtColor(res["annotated"], cv2.COLOR_BGR2RGB))
    ax.set_title("1. Input + Coarse-to-Fine Box", fontsize=10, fontweight="bold", color=SLATE)
    ax.axis("off")

    # 2. Stage 2: Structure Tensor Coherency Map
    ax = axes[0, 1]
    ax.imshow(res["stage2"]["g_diff"], cmap="viridis")
    ax.set_title("2. Structure Tensor Coherency", fontsize=10, fontweight="bold", color=TEAL)
    ax.axis("off")

    # 3. Stage 2: Morph Closing + Opening
    ax = axes[0, 2]
    ax.imshow(res["stage2"]["opened"], cmap="gray")
    ax.set_title("3. Morph Clean + CCA Filter", fontsize=10, fontweight="bold", color=TEAL)
    ax.axis("off")

    # 4. Stage 3: Canny + Hough Deskew
    ax = axes[1, 0]
    ax.imshow(cv2.cvtColor(res["stage3"]["hough_vis"], cv2.COLOR_BGR2RGB))
    ang = res["stage3"]["detected_angle_deg"]
    ax.set_title(f"4. 0-360° Align + Hough ({ang:+.1f}°)", fontsize=10, fontweight="bold", color=TEAL)
    ax.axis("off")

    # 5. Stage 4: Deskewed ROI + 21 Scanlines
    ax = axes[1, 1]
    dvis = cv2.cvtColor(res["stage3"]["deskewed_roi"], cv2.COLOR_GRAY2RGB)
    dw = dvis.shape[1]
    for st in res["stage4"]["strips"]:
        cv2.line(dvis, (0, st["y_center"]), (dw, st["y_center"]), (13, 148, 136), 1)
    ax.imshow(dvis)
    ax.set_title("5. Vertical Denoise + 21 Lines", fontsize=10, fontweight="bold", color=TEAL)
    ax.axis("off")

    # 6. Stage 5: 1D Signal + Recovered Output
    ax = axes[1, 2]
    prof = res["stage4"]["primary_profile"]
    thr = res["stage4"]["primary_thresh"]
    bin1 = res["stage4"]["primary_binary"]
    xs = np.arange(len(prof))
    ax.plot(xs, prof, color="#0284c7", lw=1.1, label="1D Signal f(x)")
    ax.plot(xs, thr, color=AMBER, lw=1.1, ls="--", label="Adaptive T(x)")
    ax.fill_between(xs, 0, 255, where=(bin1 == 1), color=TEAL, alpha=0.18)
    ax.set_ylim(0, 260)
    ax.set_xlim(0, max(10, len(prof)))
    code = res["stage5"].get("code", "-")
    rmode = res["stage5"].get("recovery_mode", "-")
    ax.set_title(f"6. Decoded: {code} ({rmode})", fontsize=10, fontweight="bold", color=TEAL)
    ax.tick_params(labelsize=7.5)
    ax.legend(loc="lower right", fontsize=7)

    plt.tight_layout(pad=0.8)
    plt.savefig(out_path, facecolor="#ffffff")
    plt.close(fig)


def save_poster_param_study(
    studies: Dict[str, Any],
    speed_ablation: Dict[str, Any],
    ours_test: Dict[str, Any],
    base_test: Dict[str, Any],
    out_path: str,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4), dpi=250)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Missing 0..5 Bars
    bars = studies["missing_bars"]["bars"]
    b_bar = studies["missing_bars"]["baseline_acc"]
    o_bar = studies["missing_bars"]["ours_acc"]
    ax1.plot(bars, b_bar, marker="s", lw=2.2, color="#64748b", ls="--", label="Baseline (Otsu, 1-line)")
    ax1.plot(bars, o_bar, marker="o", lw=2.8, color=AMBER, label="Ours (3-Tier Recovery)")
    ax1.fill_between(bars, b_bar, o_bar, color=AMBER, alpha=0.12)
    for x, y in zip(bars, o_bar):
        ax1.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, fontweight="bold", color=SLATE)
    ax1.set_title("A. Broken Barcode Recovery (Missing 0-5 Bars)", fontsize=10.5, fontweight="bold", color=SLATE)
    ax1.set_xlabel("Missing Vertical Bars (Modules)", fontsize=9.5, color=SLATE)
    ax1.set_ylabel("Exact Decode Rate (%)", fontsize=9.5, color=SLATE)
    ax1.set_ylim(-5, 118)
    ax1.set_xticks(bars)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower left", fontsize=8.5)

    # Panel B: Gaussian Noise Sweep + Speed Callout
    sigs = studies["gaussian_noise"]["sigma"]
    b_noi = studies["gaussian_noise"]["baseline_acc"]
    o_noi = studies["gaussian_noise"]["ours_acc"]
    ax2.plot(sigs, b_noi, marker="s", lw=2.2, color="#64748b", ls="--", label="Baseline")
    ax2.plot(sigs, o_noi, marker="o", lw=2.8, color=TEAL, label="Ours (Vertical Denoise + Fusion)")
    ax2.fill_between(sigs, b_noi, o_noi, color=TEAL, alpha=0.12)
    for x, y in zip(sigs, o_noi):
        ax2.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, fontweight="bold", color=SLATE)
    ax2.set_title("B. Gaussian Noise Robustness (sigma = 0 to 80)", fontsize=10.5, fontweight="bold", color=SLATE)
    ax2.set_xlabel("Noise Std Dev (sigma)", fontsize=9.5, color=SLATE)
    ax2.set_ylabel("Exact Decode Rate (%)", fontsize=9.5, color=SLATE)
    ax2.set_ylim(-5, 118)
    ax2.set_xticks(sigs)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=8.5)

    sp = speed_ablation["speedup_x"]
    fig.suptitle(
        f"9MP Speedup: {speed_ablation['mean_no_coarse_ms']:.0f} ms -> {speed_ablation['mean_coarse_ms']:.0f} ms ({sp:.1f}x Faster) | Held-out Test: {base_test['decoding_acc']:.1f}% -> {ours_test['decoding_acc']:.1f}%",
        fontsize=10.5,
        fontweight="bold",
        color=AMBER,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, facecolor="#ffffff")
    plt.close(fig)


def save_poster_failures(manifest: List[Dict[str, Any]], test_dir: str, out_path: str) -> None:
    """Render 3 actual real-world failing inputs with Stage-level failure callouts."""
    picks = [
        ("real_03_nivea_bottle", "1. Nivea Roll-On\n(Stage 2/4: Glare + Overprint)"),
        ("20261201_225900.jpg", "2. Skechers Shelf UPC-A\n(Stage 4/5: Defocus Blurs 1T)"),
        ("20261201_225906.jpg", "3. Code-128 Plushie Tag\n(Stage 5: Non-EAN13 Rejected)"),
    ]
    pipe = BarcodePipeline(PipelineConfig())
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.2), dpi=240)
    fig.patch.set_facecolor("#ffffff")

    for ax, (key, title) in zip(axes, picks):
        item = next(m for m in manifest if m["id"] == key or m["filename"] == key)
        bgr = cv2.imread(os.path.join(test_dir, item["rel_path"]))
        res = pipe.run(bgr)
        rgb = cv2.cvtColor(res["annotated"], cv2.COLOR_BGR2RGB)
        # Zoom slightly around GT bbox so the reader sees why it failed clearly!
        bx, by, bw, bh = item["ground_truth_bbox"]
        H, W = rgb.shape[:2]
        pad_x, pad_y = int(max(120, bw * 0.7)), int(max(120, bh * 0.7))
        x0, y0 = max(0, bx - pad_x), max(0, by - pad_y)
        x1, y1 = min(W, bx + bw + pad_x), min(H, by + bh + pad_y)
        crop = rgb[y0:y1, x0:x1]
        ax.imshow(crop)
        pred = res["stage5"].get("code") or "REJECTED (None)"
        ax.set_title(f"{title}\nOutput: {pred}", fontsize=9.5, fontweight="bold", color=RED, pad=5)
        ax.axis("off")

    plt.tight_layout(pad=0.8)
    plt.savefig(out_path, facecolor="#ffffff")
    plt.close(fig)


def save_category_chart(ours_rows: List[Dict[str, Any]], base_rows: List[Dict[str, Any]], out_path: str) -> None:
    cats = [
        ("00_real_samples", "1. Real Photos\n(Untouched)"),
        ("02_real_heavy_noise", "2. Real Heavy\nNoise"),
        ("03_real_broken_1to4bars", "3. Broken\n1-4 Bars"),
        ("04_real_shadow_and_skew", "4. Shadow &\nSkew 45-180°"),
    ]
    labels, b_rates, o_rates = [], [], []
    for ck, lbl in cats:
        bo = [r for r in base_rows if r["category"] == ck and not r["is_failure_case"]]
        oo = [r for r in ours_rows if r["category"] == ck and not r["is_failure_case"]]
        if not oo:
            continue
        labels.append(lbl)
        b_rates.append(sum(r["decoded_ok"] for r in bo) / len(bo) * 100.0)
        o_rates.append(sum(r["decoded_ok"] for r in oo) / len(oo) * 100.0)

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    r1 = ax.bar(x - w / 2, b_rates, w, label="Baseline (Otsu, 1-line, No Recovery)", color="#94a3b8")
    r2 = ax.bar(x + w / 2, o_rates, w, label="Ours (Team 007x: 360° + Vertical Denoise + 3-Tier Recovery)", color=TEAL)
    ax.set_ylabel("Exact Decode Accuracy (%)", fontsize=10, fontweight="bold", color=SLATE)
    ax.set_title("Baseline vs Ours Accuracy Across Real-Centric Benchmark Categories", fontsize=11.5, fontweight="bold", color=SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, color=SLATE)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=9)
    for rect in list(r1) + list(r2):
        h = rect.get_height()
        ax.annotate(f"{h:.0f}%", (rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color=SLATE)
    plt.tight_layout()
    plt.savefig(out_path, facecolor="#ffffff")
    plt.close(fig)


def run_evaluation(project_dir: str) -> Dict[str, Any]:
    test_dir = os.path.join(project_dir, "test_images")
    out_dir = os.path.join(project_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(test_dir, "ground_truth.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    print("Running Ours (Team 007x Pipeline)...")
    ours_rows, ours_sum = _eval_split(BarcodePipeline(PipelineConfig()), manifest, test_dir, "Ours (Team 007x)")

    print("Running Baseline (Original Single-Scale Otsu 1-Line)...")
    base_rows, base_sum = _eval_split(BarcodePipeline(PipelineConfig.baseline()), manifest, test_dir, "Baseline")

    print("Running Controlled Parameter Studies (Missing 0-5 Bars & Noise sigma=0..80)...")
    studies = run_parameter_studies(manifest, test_dir)

    print("Running 9MP Coarse-to-Fine Speed Ablation...")
    speed_ablation = run_speed_ablation(manifest, test_dir)

    print("Generating Poster & Report Figures...")
    save_poster_2x3_grid(manifest, test_dir, os.path.join(out_dir, "poster_fig_2x3_grid.png"))
    save_poster_step_by_step(manifest, test_dir, os.path.join(out_dir, "poster_fig_step_by_step.png"))
    save_poster_param_study(studies, speed_ablation, ours_sum["test"], base_sum["test"], os.path.join(out_dir, "poster_fig_param_study.png"))
    save_poster_failures(manifest, test_dir, os.path.join(out_dir, "poster_fig_failures.png"))
    save_category_chart(ours_rows, base_rows, os.path.join(out_dir, "benchmark_summary.png"))

    results_payload = {
        "team": "007x",
        "university": "King Mongkut's University of Technology Thonburi (KMUTT)",
        "total_images": len(manifest),
        "dev_images": ours_sum["dev"]["total"],
        "test_images": ours_sum["test"]["total"],
        "baseline_summary": base_sum,
        "ours_summary": ours_sum,
        "parameter_studies": studies,
        "speed_ablation": speed_ablation,
        "ours_results": ours_rows,
        "baseline_results": base_rows,
    }
    with open(os.path.join(out_dir, "evaluation_results.json"), "w", encoding="utf-8") as f:
        json.dump(results_payload, f, ensure_ascii=False, indent=2)

    # Write clean Markdown report
    bt, ot = base_sum["test"], ours_sum["test"]
    speedup = speed_ablation["speedup_x"]
    md = [
        "# รายงานผลการทดสอบระบบค้นหาและถอดรหัสบาร์โค้ด 1 มิติ (Team 007x - KMUTT)",
        "",
        "## 1. สรุปผลเปรียบเทียบ Baseline vs Ours บนชุด Held-out Test (ไม่ปะปนชุด Dev)",
        f"- **จำนวนชุดข้อมูลทั้งหมด:** {len(manifest)} ภาพ (Dev Tuning: {ours_sum['dev']['total']} ภาพ | Held-out Test: {ours_sum['test']['total']} ภาพ)",
        f"- **Baseline (Single-Scale Otsu, 1-Scanline):** Decode = **{bt['decoding_acc']}%**, Loc = **{bt['localization_acc']}%**, Mean Time = `{bt['mean_ms']} ms`, Checksum Integrity = **{bt['checksum_integrity']}%**",
        f"- **Ours (Team 007x):** Decode = **{ot['decoding_acc']}%**, Loc = **{ot['localization_acc']}%**, Mean Time = **`{ot['mean_ms']} ms`** (Median `{ot['median_ms']} ms`), Checksum Integrity = **{ot['checksum_integrity']}%**",
        f"- **9MP Coarse-to-Fine Speed Ablation (`max_loc_dim=0` -> `1100`):** `{speed_ablation['mean_no_coarse_ms']} ms` -> **`{speed_ablation['mean_coarse_ms']} ms`** (**{speedup}x Faster**)",
        "",
        "## 2. ผลการทดสอบรายภาพ (Ours)",
        "",
        "| Split | หมวดหมู่ | ไฟล์ | GT | Pred | IoU | Mode | ms | สถานะ |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: |",
    ]
    for r in ours_rows:
        st = "PASS" if r["decoded_ok"] else ("FAILURE CASE" if r["is_failure_case"] else "MISS")
        md.append(
            f"| {r['split']} | {r['category']} | `{r['filename']}` | `{r['ground_truth_code']}` | `{r['predicted_code'] or '-'}` | `{r['iou']:.2f}` | `{r['recovery_mode']}` | `{r['elapsed_ms']:.1f}` | **{st}** |"
        )
    with open(os.path.join(out_dir, "evaluation_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("\n=== HELD-OUT TEST SUMMARY ===")
    print(f"Baseline: Dec={bt['decoding_acc']}%, Loc={bt['localization_acc']}%, Mean={bt['mean_ms']}ms, FP={bt['false_positives']}")
    print(f"Ours    : Dec={ot['decoding_acc']}%, Loc={ot['localization_acc']}%, Mean={ot['mean_ms']}ms (Med {ot['median_ms']}ms, {speedup}x faster), FP={ot['false_positives']}")
    print(f"Studies : Missing Bars={studies['missing_bars']} | Noise={studies['gaussian_noise']}")
    return results_payload


if __name__ == "__main__":
    proj_dir = os.path.dirname(os.path.abspath(__file__))
    run_evaluation(proj_dir)
