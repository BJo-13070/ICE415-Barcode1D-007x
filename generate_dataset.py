"""
Option B Real-Centric 1D Barcode Dataset Generator — Team 007x (KMUTT)
Course: ICE415 Introduction to Image Processing

Builds a 50-image benchmark derived 100% from real product photographs
(3 original real photos + 13 Samsung Galaxy S25 Ultra photos = 16 untouched real photos,
plus 34 physically degraded real-photo variants at 1200px max side):
  1. 00_real_samples         - 16 untouched real product photos (13 normal + 3 real failure cases)
  2. 02_real_heavy_noise     - 10 heavy-noise real-base photos (Gaussian ISO, Salt&Pepper, Speckle, Low-light)
  3. 03_real_broken_1to4bars - 12 physical tear/missing-bar real-base photos (1-4 bars, diagonal, partial, guards)
  4. 04_real_shadow_and_skew -  8 uneven shadow, specular glare, low-contrast, and +-45/180 deg skew variants
  5. 05_failure_cases        -  4 severe real-base failure cases (+ 3 real untouched = 7 total failure cases)

Assigns stratified dev (tuning, 18 images) / test (held-out, 32 images) splits in ground_truth.json.
"""

import json
import os
import shutil
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np

from src.pipeline import BarcodePipeline, PipelineConfig


# Ground truth definitions for all 16 untouched real photos in 00_real_samples/
REAL_SAMPLES_SPEC: List[Tuple[str, str, str, float, bool, str, str]] = [
    # (id, filename, gt_code, expected_angle, is_failure_case, split, description)
    (
        "real_01_est_can",
        "real_01_est_can.jpg",
        "8850486100884",
        0.0,
        False,
        "dev",
        "กระป๋อง est Zato (ผิวโค้งอะลูมิเนียม + กราฟิกคลื่น)",
    ),
    (
        "real_02_spray_bottle",
        "real_02_spray_bottle.jpg",
        "8851932431088",
        0.0,
        False,
        "test",
        "ขวดสเปรย์ Axe สีดำ (บาร์โค้ดบนพื้นเข้ม + ตัวอักษรไทยข้างเคียง)",
    ),
    (
        "real_03_nivea_bottle",
        "real_03_nivea_bottle.jpg",
        "8850029816173",
        -57.0,
        True,
        "test",
        "Failure Case จริง: ขวดโรลออน Nivea (แสงสะท้อน Glare + ข้อความพิมพ์ทับ + ขวดโค้ง)",
    ),
    (
        "real_04_soffell_spray",
        "20261201_225722.jpg",
        "8992772065177",
        70.0,
        False,
        "test",
        "S25 Ultra: ขวดสเปรย์ Soffell ใส เอียง + กลับด้านบนโต๊ะไม้",
    ),
    (
        "real_05_chili_sauce",
        "20261201_225730.jpg",
        "8851954103116",
        90.0,
        False,
        "dev",
        "S25 Ultra: ขวดซอสพริกภูเขาทอง แนวตั้ง 90 องศา ผิวโค้ง",
    ),
    (
        "real_06_ajinomoto_sauce",
        "20261201_225735.jpg",
        "8850250003977",
        -84.0,
        False,
        "test",
        "S25 Ultra: ขวดซอสอายิโนะโมโตะ แนวตั้ง ผิวโค้งมันวาว",
    ),
    (
        "real_07_raitip_pepper",
        "20261201_225744.jpg",
        "8851683002667",
        85.0,
        False,
        "dev",
        "S25 Ultra: ขวดพริกไทยไร่ทิพย์ขนาดเล็ก แนวตั้ง ผิวโค้ง",
    ),
    (
        "real_08_focus_spray",
        "20261201_225756.jpg",
        "8859095816377",
        90.0,
        False,
        "test",
        "S25 Ultra: ขวดสเปรย์ Focus สีฟ้า บาร์โค้ดขนาดเล็กบนขวดโค้ง",
    ),
    (
        "real_09_fineline_bottle",
        "20261201_225803.jpg",
        "8851989030401",
        -83.0,
        False,
        "test",
        "S25 Ultra: ขวด Fineline สีชมพู มี QR Code อยู่ติดกัน",
    ),
    (
        "real_10_kleankare_box",
        "20261201_225814.jpg",
        "8854060607011",
        0.0,
        False,
        "dev",
        "S25 Ultra: กล่องน้ำยาล้างตา Klean&Kare พื้นน้ำเงินเข้ม",
    ),
    (
        "real_11_interpharma_box",
        "20261201_225818.jpg",
        "8851102004111",
        -10.0,
        False,
        "test",
        "S25 Ultra: กล่องยาหยอดตา Inter Pharma เอียง -10 องศา",
    ),
    (
        "real_12_nivea_glass",
        "20261201_225823.jpg",
        "4005808828869",
        -28.0,
        False,
        "dev",
        "S25 Ultra: ขวดแก้ว Nivea เอียงฉลากโค้ง แท่ง 1T คอนทราสต์ต่ำ",
    ),
    (
        "real_13_pink_pouch",
        "20261201_225841.jpg",
        "8850046151301",
        -28.0,
        False,
        "test",
        "S25 Ultra: ซองสีชมพู บาร์โค้ดสีน้ำเงิน มีสายกระเป๋าพาดใกล้เคียง",
    ),
    (
        "real_14_glade_can",
        "20261201_225849.jpg",
        "8850175023708",
        -88.0,
        False,
        "test",
        "S25 Ultra: กระป๋องสเปรย์ Glade แนวตั้ง 90 องศา ผิวโค้ง",
    ),
    (
        "real_15_skechers_upca_fail",
        "20261201_225900.jpg",
        "0198376990381",
        -7.0,
        True,
        "test",
        "Failure Case จริง: กล่องรองเท้า Skechers (UPC-A) กล้องโฟกัสชั้นวางทำให้บาร์โค้ดหลุดโฟกัส+แสงน้อย",
    ),
    (
        "real_16_code128_reject_fail",
        "20261201_225906.jpg",
        "CODE128_REJECT",
        -52.0,
        True,
        "dev",
        "Failure Case จริง: ป้ายรหัส Code-128 (นอกมาตรฐาน EAN-13) ระบบต้องปฏิเสธไม่ปล่อยเลขมั่ว",
    ),
]

# Approximate fallback bboxes for the few raw photos where auto-loc didn't decode
FALLBACK_RAW_BBOXES: Dict[str, List[int]] = {
    "real_01_est_can.jpg": [305, 395, 275, 105],
    "real_02_spray_bottle.jpg": [340, 465, 290, 140],
    "real_03_nivea_bottle.jpg": [363, 454, 182, 57],
    "20261201_225722.jpg": [1129, 3047, 236, 410],
    "20261201_225730.jpg": [1080, 1780, 260, 440],
    "20261201_225756.jpg": [1180, 1250, 190, 520],
    "20261201_225823.jpg": [1010, 2020, 420, 310],
    "20261201_225900.jpg": [1186, 960, 610, 283],
    "20261201_225906.jpg": [1985, 770, 433, 517],
}


def resize_max_side(img: np.ndarray, bbox: Tuple[int, int, int, int], max_side: int = 1200):
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img.copy(), tuple(bbox), 1.0
    sc = float(max_side) / float(m)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    new_bbox = tuple(int(round(v * sc)) for v in bbox)
    return resized, new_bbox, sc


def rotate_image_and_bbox(
    img: np.ndarray, bbox: Tuple[int, int, int, int], angle_deg: float
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    H, W = img.shape[:2]
    center = (W / 2.0, H / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos, sin = np.abs(M[0, 0]), np.abs(M[0, 1])
    new_W, new_H = int((H * sin) + (W * cos)), int((H * cos) + (W * sin))
    M[0, 2] += (new_W / 2.0) - center[0]
    M[1, 2] += (new_H / 2.0) - center[1]

    bg = tuple(int(v) for v in np.median(img.reshape(-1, 3), axis=0))
    rotated = cv2.warpAffine(img, M, (new_W, new_H), borderMode=cv2.BORDER_CONSTANT, borderValue=bg)

    bx, by, bw, bh = bbox
    corners = np.array(
        [[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]], dtype=np.float32
    )
    rot_corners = M.dot(np.hstack([corners, np.ones((4, 1), dtype=np.float32)]).T).T
    min_x, max_x = int(np.floor(np.min(rot_corners[:, 0]))), int(np.ceil(np.max(rot_corners[:, 0])))
    min_y, max_y = int(np.floor(np.min(rot_corners[:, 1]))), int(np.ceil(np.max(rot_corners[:, 1])))
    new_bbox = (
        max(0, min_x),
        max(0, min_y),
        max(1, min(new_W - max(0, min_x), max_x - max(0, min_x))),
        max(1, min(new_H - max(0, min_y), max_y - max(0, min_y))),
    )
    return rotated, new_bbox


def _barcode_axes(pts: np.ndarray, bar_angle_deg: float):
    """
    Given rotated box corners (4x2) and bar normal angle (in degrees, along barcode width),
    compute center, width vector u_w (across bars), height vector u_h (along bars), and extents.
    """
    cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
    rad = np.radians(bar_angle_deg)
    u_w = np.array([np.cos(rad), np.sin(rad)], dtype=np.float32)
    u_h = np.array([-np.sin(rad), np.cos(rad)], dtype=np.float32)
    rel = pts - np.array([cx, cy], dtype=np.float32)
    pw = rel @ u_w
    ph = rel @ u_h
    span_w = max(40.0, float(np.max(pw) - np.min(pw)))
    span_h = max(20.0, float(np.max(ph) - np.min(ph)))
    return np.array([cx, cy], dtype=np.float32), u_w, u_h, span_w, span_h


def _draw_oriented_cut(
    img: np.ndarray,
    center: np.ndarray,
    u_w: np.ndarray,
    u_h: np.ndarray,
    w_frac0: float,
    w_frac1: float,
    h_frac0: float,
    h_frac1: float,
    span_w: float,
    span_h: float,
    color: Tuple[int, int, int],
) -> None:
    """Fill a quadrilateral tear/cut aligned strictly to the real barcode's local axes."""
    w0 = (w_frac0 - 0.5) * span_w
    w1 = (w_frac1 - 0.5) * span_w
    h0 = (h_frac0 - 0.5) * span_h
    h1 = (h_frac1 - 0.5) * span_h
    poly = np.array(
        [
            center + w0 * u_w + h0 * u_h,
            center + w1 * u_w + h0 * u_h,
            center + w1 * u_w + h1 * u_h,
            center + w0 * u_w + h1 * u_h,
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(img, poly, color)


def generate_all_dataset(base_dir: str) -> List[Dict[str, Any]]:
    os.makedirs(base_dir, exist_ok=True)
    # Remove old synthetic folders if they exist so dataset is cleanly Option B real-centric
    for old_dir in ("01_clean", "02_skewed", "03_noisy", "04_shadow"):
        old_p = os.path.join(base_dir, old_dir)
        if os.path.isdir(old_p):
            shutil.rmtree(old_p)

    new_cats = [
        "00_real_samples",
        "02_real_heavy_noise",
        "03_real_broken_1to4bars",
        "04_real_shadow_and_skew",
        "05_failure_cases",
    ]
    for cat in new_cats:
        cat_p = os.path.join(base_dir, cat)
        if cat != "00_real_samples" and os.path.isdir(cat_p):
            shutil.rmtree(cat_p)
        os.makedirs(cat_p, exist_ok=True)

    pipe = BarcodePipeline(PipelineConfig())
    manifest: List[Dict[str, Any]] = []
    rng = np.random.default_rng(415007)

    # Cached base info for generating degraded real-photo variants
    real_bases: Dict[str, Dict[str, Any]] = {}

    # =========================================================================
    # 1. 00_real_samples (16 Untouched Real Product Photographs)
    # =========================================================================
    for rid, fname, code, exp_ang, is_fail, split, desc in REAL_SAMPLES_SPEC:
        rel_path = f"00_real_samples/{fname}"
        full_p = os.path.join(base_dir, rel_path)
        img = cv2.imread(full_p)
        assert img is not None, f"Missing real sample: {full_p}"

        res = pipe.run(img)
        if res["stage5"].get("success") and res["stage5"].get("code") == code and res["stage2"].get("best_candidate"):
            cand = res["stage2"]["best_candidate"]
            bbox = list(cand["bbox"])
            pts = cand["orig_box_pts"].astype(np.float32)
            bar_ang = float(cand.get("long_axis_deg", exp_ang))
            real_bases[rid] = {
                "img": img,
                "code": code,
                "bbox": tuple(bbox),
                "pts": pts,
                "bar_ang": bar_ang,
            }
        else:
            bbox = list(FALLBACK_RAW_BBOXES.get(fname, [100, 100, 200, 100]))

        manifest.append(
            {
                "id": rid,
                "filename": fname,
                "rel_path": rel_path,
                "category": "00_real_samples",
                "category_name": "1. Real Untouched Photos (ภาพถ่ายสินค้าจริง)",
                "ground_truth_code": code,
                "ground_truth_bbox": bbox,
                "expected_angle": exp_ang,
                "is_failure_case": is_fail,
                "split": split,
                "source_type": "real_untouched",
                "description": desc,
            }
        )

    # Helper to extract a 1:1 native-resolution product view (~1040x1040 around the product & barcode)
    # preserving true S25 Ultra pixel density (~3-5 px/module) without sub-Nyquist downscaling.
    def get_scaled_base(base_id: str):
        info = real_bases[base_id]
        im = info["img"]
        H, W = im.shape[:2]
        bx, by, bw, bh = info["bbox"]
        if max(H, W) <= 1200:
            img_s, bbox_s, pts_s = im.copy(), (bx, by, bw, bh), info["pts"].copy()
        else:
            cx, cy = bx + bw // 2, by + bh // 2
            half = 520
            x0 = max(0, min(W - 2 * half, cx - half))
            y0 = max(0, min(H - 2 * half, cy - half))
            x1 = min(W, x0 + 2 * half)
            y1 = min(H, y0 + 2 * half)
            img_s = im[y0:y1, x0:x1].copy()
            bbox_s = (bx - x0, by - y0, bw, bh)
            pts_s = info["pts"].copy() - np.array([x0, y0], dtype=np.float32)

        c, u_w, u_h, sw, sh = _barcode_axes(pts_s, info["bar_ang"])
        sbx, sby, sbw, sbh = bbox_s
        patch = img_s[max(0, sby) : sby + sbh, max(0, sbx) : sbx + sbw]
        white_col = tuple(int(v) for v in np.percentile(patch.reshape(-1, 3), 92, axis=0)) if patch.size else (240, 240, 240)
        return img_s, bbox_s, c, u_w, u_h, sw, sh, white_col

    # =========================================================================
    # 2. 02_real_heavy_noise (10 Heavy-Noise Real-Base Photos)
    # =========================================================================
    noise_specs = [
        ("rnoise_01_gauss25", "real_14_glade_can", "gauss25", "dev", "Real Glade + Gaussian ISO Noise (sigma=25)"),
        ("rnoise_02_gauss40", "real_11_interpharma_box", "gauss40", "test", "Real InterPharma + Heavy Gaussian Noise (sigma=40)"),
        ("rnoise_03_gauss55", "real_10_kleankare_box", "gauss55", "test", "Real Klean&Kare + Severe Gaussian Noise (sigma=55)"),
        ("rnoise_04_gauss70", "real_07_raitip_pepper", "gauss70", "test", "Real Raitip + Extreme Gaussian ISO Noise (sigma=70)"),
        ("rnoise_05_sp4", "real_09_fineline_bottle", "sp4", "dev", "Real Fineline + Salt & Pepper Impulse Noise (4%)"),
        ("rnoise_06_sp8", "real_13_pink_pouch", "sp8", "test", "Real Pink Pouch + Salt & Pepper Noise (8%)"),
        ("rnoise_07_sp15", "real_14_glade_can", "sp15", "test", "Real Glade + Dense Salt & Pepper Noise (15%)"),
        ("rnoise_08_speckle20", "real_06_ajinomoto_sauce", "speckle20", "dev", "Real Ajinomoto + Multiplicative Speckle (sigma=0.20)"),
        ("rnoise_09_speckle30", "real_11_interpharma_box", "speckle30", "test", "Real InterPharma + Heavy Speckle Sensor Noise (sigma=0.30)"),
        ("rnoise_10_lowlight_iso", "real_02_spray_bottle", "lowlight_iso", "test", "Real Axe Bottle + Low-Light Underexposure & High-ISO Grain"),
    ]

    for nid, bid, ntype, split, desc in noise_specs:
        img_s, bbox_s, _, _, _, _, _, _ = get_scaled_base(bid)
        code = real_bases[bid]["code"]
        if ntype.startswith("gauss"):
            sig = float(ntype.replace("gauss", ""))
            noise = rng.normal(0.0, sig, img_s.shape).astype(np.float32)
            out = np.clip(img_s.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        elif ntype.startswith("speckle"):
            sig = float(ntype.replace("speckle", "")) / 100.0
            sp = rng.normal(1.0, sig, img_s.shape).astype(np.float32)
            out = np.clip(img_s.astype(np.float32) * sp, 0, 255).astype(np.uint8)
        elif ntype.startswith("sp"):
            pct = float(ntype.replace("sp", "")) / 100.0
            out = img_s.copy()
            sp = rng.random(out.shape[:2])
            out[sp < pct * 0.5] = 0
            out[sp > 1.0 - pct * 0.5] = 255
        else:  # lowlight_iso
            noise = rng.normal(0.0, 24.0, img_s.shape).astype(np.float32)
            out = np.clip(img_s.astype(np.float32) * 0.42 + 15.0 + noise, 0, 255).astype(np.uint8)

        fname = f"{nid}.jpg"
        rel_path = f"02_real_heavy_noise/{fname}"
        cv2.imwrite(os.path.join(base_dir, rel_path), out, [cv2.IMWRITE_JPEG_QUALITY, 94])
        manifest.append(
            {
                "id": nid,
                "filename": fname,
                "rel_path": rel_path,
                "category": "02_real_heavy_noise",
                "category_name": "2. Real Heavy Noise (ภาพจริงมี Noise สูง)",
                "ground_truth_code": code,
                "ground_truth_bbox": list(bbox_s),
                "expected_angle": 0.0,
                "is_failure_case": False,
                "split": split,
                "source_type": "real_degraded_noise",
                "description": desc,
            }
        )

    # =========================================================================
    # 3. 03_real_broken_1to4bars (12 Broken/Missing 1-4 Bars Real-Base Photos)
    # =========================================================================
    broken_specs = [
        ("rbroken_01_1bar_vert", "real_14_glade_can", "vert_1mod", "dev", "Real Glade: ขาดแนวตั้งตลอดแท่ง 1 โมดูล (1 เส้น)"),
        ("rbroken_02_2bar_vert", "real_11_interpharma_box", "vert_2mod", "test", "Real InterPharma: ขาดแนวตั้งตลอดแท่ง 2 โมดูล (2 เส้น)"),
        ("rbroken_03_3bar_vert", "real_10_kleankare_box", "vert_3mod", "test", "Real Klean&Kare: ขาดแนวตั้งตลอดแท่ง 3 โมดูล (3 เส้น)"),
        ("rbroken_04_4bar_vert", "real_14_glade_can", "vert_4mod", "test", "Real Glade: ขาดแนวตั้งตลอดแท่ง 4 โมดูล (4 เส้น)"),
        ("rbroken_05_diag_6px", "real_07_raitip_pepper", "diag_6", "dev", "Real Raitip: รอยฉีกเฉียงพาดทุกเส้นสแกน 6px"),
        ("rbroken_06_diag_10px", "real_11_interpharma_box", "diag_10", "test", "Real InterPharma: รอยฉีกเฉียงพาดทุกเส้นสแกน 10px"),
        ("rbroken_07_diag_14px", "real_09_fineline_bottle", "diag_14", "test", "Real Fineline: รอยฉีกเฉียงหนาพาดทุกเส้นสแกน 14px"),
        ("rbroken_08_partial_3bar", "real_13_pink_pouch", "partial_top", "dev", "Real Pink Pouch: รอยเปื้อน/ขาดครึ่งบนกว้าง ~4 เส้น"),
        ("rbroken_09_partial_4bar", "real_06_ajinomoto_sauce", "partial_bot", "test", "Real Ajinomoto: รอยขาดครึ่งล่างกว้าง ~4 เส้น"),
        ("rbroken_10_horiz_cut30", "real_14_glade_can", "horiz_30", "dev", "Real Glade: ขาดแนวนอนกลางแท่ง 30% ของความสูง"),
        ("rbroken_11_start_guard_1bar", "real_11_interpharma_box", "guard_start", "test", "Real InterPharma: ขอบ Start Guard ซ้ายขาด 1-2 เส้น"),
        ("rbroken_12_end_guard_2bar", "real_10_kleankare_box", "guard_end", "test", "Real Klean&Kare: ขอบ End Guard ขวาขาด 2 เส้น"),
    ]

    for br_id, bid, btype, split, desc in broken_specs:
        img_s, bbox_s, c, u_w, u_h, sw, sh, white_col = get_scaled_base(bid)
        code = real_bases[bid]["code"]
        out = img_s.copy()

        # 1 module ~ span_w / 95
        mod_frac = 1.0 / 95.0
        if btype.startswith("vert_"):
            n_mod = int(btype.replace("vert_", "").replace("mod", ""))
            # Place tear cleanly inside 1 digit (~0.31 of barcode width)
            wf = n_mod * mod_frac
            _draw_oriented_cut(out, c, u_w, u_h, 0.28, 0.28 + wf, -0.05, 1.05, sw, sh, white_col)
        elif btype.startswith("diag_"):
            thick = int(btype.replace("diag_", ""))
            p0 = (c - 0.48 * sw * u_w - 0.35 * sh * u_h).astype(int)
            p1 = (c + 0.48 * sw * u_w + 0.35 * sh * u_h).astype(int)
            cv2.line(out, tuple(p0), tuple(p1), white_col, thick, cv2.LINE_AA)
        elif btype == "partial_top":
            _draw_oriented_cut(out, c, u_w, u_h, 0.22, 0.34, -0.05, 0.50, sw, sh, white_col)
        elif btype == "partial_bot":
            _draw_oriented_cut(out, c, u_w, u_h, 0.62, 0.74, 0.50, 1.05, sw, sh, white_col)
        elif btype == "horiz_30":
            _draw_oriented_cut(out, c, u_w, u_h, -0.03, 1.03, 0.35, 0.65, sw, sh, white_col)
        elif btype == "guard_start":
            _draw_oriented_cut(out, c, u_w, u_h, -0.02, 0.022, -0.05, 1.05, sw, sh, white_col)
        elif btype == "guard_end":
            _draw_oriented_cut(out, c, u_w, u_h, 0.975, 1.02, -0.05, 1.05, sw, sh, white_col)

        fname = f"{br_id}.jpg"
        rel_path = f"03_real_broken_1to4bars/{fname}"
        cv2.imwrite(os.path.join(base_dir, rel_path), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        manifest.append(
            {
                "id": br_id,
                "filename": fname,
                "rel_path": rel_path,
                "category": "03_real_broken_1to4bars",
                "category_name": "3. Real Broken 1-4 Bars (บาร์โค้ดขาด 1-4 เส้น)",
                "ground_truth_code": code,
                "ground_truth_bbox": list(bbox_s),
                "expected_angle": 0.0,
                "is_failure_case": False,
                "split": split,
                "source_type": "real_degraded_broken",
                "description": desc,
            }
        )

    # =========================================================================
    # 4. 04_real_shadow_and_skew (8 Uneven Shadow, Glare & Skew Real-Base Photos)
    # =========================================================================
    sh_specs = [
        ("rshadow_01_diag_shadow", "real_11_interpharma_box", "diag_sh", 0.0, "dev", "Real InterPharma + Diagonal Shadow Gradient"),
        ("rshadow_02_glare_spot", "real_14_glade_can", "glare", 0.0, "test", "Real Glade + Specular Glare Hotspot near Barcode"),
        ("rshadow_03_low_contrast", "real_10_kleankare_box", "low_c", 0.0, "test", "Real Klean&Kare + Low-Contrast Dim Illumination"),
        ("rshadow_04_venetian", "real_01_est_can", "stripes", 0.0, "dev", "Real Est Can + Venetian Shadow Stripes"),
        ("rskew_05_plus45", "real_11_interpharma_box", "none", 45.0, "test", "Real InterPharma Rotated +45 deg"),
        ("rskew_06_minus45", "real_14_glade_can", "none", -45.0, "dev", "Real Glade Rotated -45 deg"),
        ("rskew_07_upside180", "real_10_kleankare_box", "none", 180.0, "test", "Real Klean&Kare Upside-Down 180 deg"),
        ("rskew_08_tilt35_shadow", "real_07_raitip_pepper", "diag_sh", 35.0, "test", "Real Raitip + Diagonal Shadow & +35 deg Tilt"),
    ]

    for sid, bid, eff, ang, split, desc in sh_specs:
        img_s, bbox_s, c, _, _, _, _, _ = get_scaled_base(bid)
        code = real_bases[bid]["code"]
        H, W = img_s.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        out = img_s.copy()

        if eff == "diag_sh":
            mask = 1.0 - 0.62 / (1.0 + np.exp(-((xx - c[0]) - 0.7 * (yy - c[1])) / 35.0))
            out = np.clip(out.astype(np.float32) * mask[..., None], 0, 255).astype(np.uint8)
        elif eff == "glare":
            glare = 115.0 * np.exp(-((xx - (c[0] - 40)) ** 2 + (yy - c[1]) ** 2) / (2.0 * (95.0 ** 2)))
            out = np.clip(out.astype(np.float32) + glare[..., None], 0, 255).astype(np.uint8)
        elif eff == "low_c":
            out = np.clip((out.astype(np.float32) - 120.0) * 0.35 + 95.0, 0, 255).astype(np.uint8)
        elif eff == "stripes":
            bands = 0.72 + 0.28 * np.sin(yy / 20.0)
            out = np.clip(out.astype(np.float32) * bands[..., None], 0, 255).astype(np.uint8)

        if abs(ang) > 0.1:
            out, bbox_s = rotate_image_and_bbox(out, bbox_s, ang)

        fname = f"{sid}.jpg"
        rel_path = f"04_real_shadow_and_skew/{fname}"
        cv2.imwrite(os.path.join(base_dir, rel_path), out, [cv2.IMWRITE_JPEG_QUALITY, 94])
        manifest.append(
            {
                "id": sid,
                "filename": fname,
                "rel_path": rel_path,
                "category": "04_real_shadow_and_skew",
                "category_name": "4. Real Shadow & Skew (แสงเงาและมุมเอียง)",
                "ground_truth_code": code,
                "ground_truth_bbox": list(bbox_s),
                "expected_angle": ang,
                "is_failure_case": False,
                "split": split,
                "source_type": "real_degraded_illum_skew",
                "description": desc,
            }
        )

    # =========================================================================
    # 5. 05_failure_cases (4 Severe Real-Base Failures + 3 Raw Failures = 7 Total)
    # =========================================================================
    fail_specs = [
        ("rfail_01_motion_blur25", "real_11_interpharma_box", "mblur", "dev", "Failure Case: Motion Blur รุนแรง (k=25px >> 1T) ทำลายความถี่สูงของแท่ง"),
        ("rfail_02_defocus_sigma12", "real_14_glade_can", "defocus", "test", "Failure Case: Out-of-Focus Gaussian Blur (sigma=12px) กลบ Guard"),
        ("rfail_03_torn_40pct", "real_10_kleankare_box", "torn40", "test", "Failure Case: ฉลากขาดหาย 40% ของความกว้าง (>4 หลัก + Center Guard)"),
        ("rfail_04_extreme_lowres", "real_09_fineline_bottle", "lowres", "dev", "Failure Case: ภาพความละเอียดต่ำมาก (0.15x -> 1T < 0.8px ต่ำกว่า Nyquist)"),
    ]

    for fid, bid, ftype, split, desc in fail_specs:
        img_s, bbox_s, c, u_w, u_h, sw, sh, white_col = get_scaled_base(bid)
        code = real_bases[bid]["code"]
        out = img_s.copy()

        if ftype == "mblur":
            k = 25
            kern = np.zeros((k, k), dtype=np.float32)
            kern[k // 2, :] = 1.0 / k
            out = cv2.filter2D(out, -1, kern)
        elif ftype == "defocus":
            out = cv2.GaussianBlur(out, (45, 45), 12.0)
        elif ftype == "torn40":
            _draw_oriented_cut(out, c, u_w, u_h, 0.25, 0.65, -0.05, 1.05, sw, sh, white_col)
        elif ftype == "lowres":
            h, w = out.shape[:2]
            out = cv2.resize(out, (max(40, int(w * 0.15)), max(40, int(h * 0.15))), interpolation=cv2.INTER_AREA)
            bbox_s = tuple(int(round(v * 0.15)) for v in bbox_s)

        fname = f"{fid}.jpg"
        rel_path = f"05_failure_cases/{fname}"
        cv2.imwrite(os.path.join(base_dir, rel_path), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        manifest.append(
            {
                "id": fid,
                "filename": fname,
                "rel_path": rel_path,
                "category": "05_failure_cases",
                "category_name": "5. Failure Cases (กรณีศึกษาความล้มเหลว)",
                "ground_truth_code": code,
                "ground_truth_bbox": list(bbox_s),
                "expected_angle": 0.0,
                "is_failure_case": True,
                "split": split,
                "source_type": "real_degraded_failure",
                "description": desc,
            }
        )

    manifest_path = os.path.join(base_dir, "ground_truth.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    n_dev = sum(1 for m in manifest if m["split"] == "dev")
    n_test = sum(1 for m in manifest if m["split"] == "test")
    n_fail = sum(1 for m in manifest if m["is_failure_case"])
    print(f"Generated Option B Real-Centric Dataset: {len(manifest)} images (dev={n_dev}, test={n_test}, failure_cases={n_fail})")
    return manifest


if __name__ == "__main__":
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_images")
    generate_all_dataset(base)
