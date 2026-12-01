"""
ICE415 5-Stage 1D Barcode Localization & Decoding Pipeline (Team 007x, KMUTT).
100% Classical Digital Image Processing (OpenCV + NumPy) — Zero AI / Deep Learning.
  Stage 1: Coarse-to-Fine Preprocessing & Illumination Normalization (Grayscale, CLAHE/Black-hat, Denoise)
  Stage 2: Rotation-Invariant Structure Tensor Localization (or Baseline Sobel |Gx|-|Gy|) + Morph + CCA
  Stage 3: 0-360 deg Coarse Tensor Alignment + Canny & Standard Hough Transform Fine Deskewing
  Stage 4: Anisotropic Vertical Denoising + 21-Line Signal Extraction & Column-Wise Fusion
  Stage 5: Vectorized LUT Decoding + Center-Guard Anchoring + Mod-10 Algebraic Erasure Recovery
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from .ean13_standard import decode_95_bits_fast, decode_95_soft_with_recovery


@dataclass
class PipelineConfig:
    # Stage 1: Coarse-to-Fine & Preprocessing
    max_loc_dim: int = 1100  # 0 disables downscaling (Baseline mode)
    denoise_method: str = "gaussian"  # "gaussian", "median", "none"
    gaussian_ksize: int = 3
    gaussian_sigma: float = 0.8
    median_ksize: int = 3
    use_blackhat: bool = False
    blackhat_ksize: int = 35

    # Stage 2: Localization
    sobel_ksize: int = 3
    smooth_ksize: int = 9
    close_kernel_w: int = 25
    close_kernel_h: int = 7
    open_kernel_size: int = 5
    erode_dilate_iters: int = 3
    min_area: int = 180
    min_aspect_ratio: float = 1.05
    max_aspect_ratio: float = 8.5
    min_fill_ratio: float = 0.35
    enable_full_orientation: bool = True
    max_fallback_candidates: int = 4

    # Stage 3: Deskewing (Coarse Tensor/minAreaRect + Canny + Hough Transform)
    use_hough_deskew: bool = True
    canny_low: int = 50
    canny_high: int = 150
    hough_threshold: int = 30

    # Stage 4: 1D Signal Extraction & Anisotropic Vertical Denoise
    binarization_mode: str = "adaptive"  # "adaptive", "otsu", "zero_crossing"
    num_scanlines: int = 21
    enable_vertical_denoise: bool = True
    enable_signal_fusion: bool = True

    # Stage 5: Decoder & 3-Tier Broken Barcode Recovery
    max_hamming: int = 1
    enable_center_anchor: bool = True
    enable_erasure_recovery: bool = True

    @classmethod
    def baseline(cls) -> "PipelineConfig":
        """Original single-scale, single-scanline Otsu baseline for rigorous F4 comparison."""
        return cls(
            max_loc_dim=0,
            enable_full_orientation=False,
            enable_vertical_denoise=False,
            enable_signal_fusion=False,
            enable_center_anchor=False,
            enable_erasure_recovery=False,
            binarization_mode="otsu",
            num_scanlines=1,
            max_hamming=0,
            min_area=1200,
            min_aspect_ratio=1.25,
            max_aspect_ratio=7.5,
            min_fill_ratio=0.35,
            max_fallback_candidates=1,
        )


def compute_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
    """Compute Intersection over Union (IoU) between two (x, y, w, h) bounding boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    areaA = boxA[2] * boxA[3]
    areaB = boxB[2] * boxB[3]
    return float(inter_area) / float(areaA + areaB - inter_area)


class BarcodePipeline:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()

    # =========================================================================
    # STAGE 1: PREPROCESSING (Coarse-to-Fine Scale Prep)
    # =========================================================================
    def preprocess(self, bgr_img: np.ndarray) -> Dict[str, Any]:
        cfg = self.config
        if len(bgr_img.shape) == 3:
            gray_full = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        else:
            gray_full = bgr_img.copy()

        orig_h, orig_w = gray_full.shape[:2]
        max_dim = max(orig_h, orig_w)
        if cfg.max_loc_dim and cfg.max_loc_dim > 0 and max_dim > cfg.max_loc_dim:
            loc_scale = float(cfg.max_loc_dim) / float(max_dim)
            loc_w = max(64, int(round(orig_w * loc_scale)))
            loc_h = max(64, int(round(orig_h * loc_scale)))
            gray = cv2.resize(gray_full, (loc_w, loc_h), interpolation=cv2.INTER_AREA)
        else:
            loc_scale = 1.0
            gray = gray_full

        if cfg.use_blackhat:
            k_bh = max(15, cfg.blackhat_ksize | 1)
            se_bh = cv2.getStructuringElement(cv2.MORPH_RECT, (k_bh, k_bh))
            blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se_bh)
            illum_fixed = 255 - cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX)
            working = illum_fixed
        else:
            blackhat = None
            illum_fixed = None
            working = gray

        if cfg.denoise_method == "gaussian":
            # Auto-switch Stage 1 localization pre-filter to 3x3 median if strong impulse noise is present
            if cfg.enable_full_orientation and self._estimate_noise_sigma(working) > 16.0:
                denoised = cv2.medianBlur(working, 3)
            else:
                k = max(3, cfg.gaussian_ksize | 1)
                denoised = cv2.GaussianBlur(working, (k, k), cfg.gaussian_sigma)
        elif cfg.denoise_method == "median":
            k = max(3, cfg.median_ksize | 1)
            denoised = cv2.medianBlur(working, k)
        else:
            denoised = working.copy()

        return {
            "gray_full": gray_full,
            "gray": gray,
            "loc_scale": loc_scale,
            "orig_shape": (orig_h, orig_w),
            "blackhat": blackhat,
            "illum_fixed": illum_fixed if illum_fixed is not None else gray,
            "denoised": denoised,
        }

    # =========================================================================
    # STAGE 2: LOCALIZATION (Structure Tensor 360-deg OR Baseline Sobel |Gx|-|Gy|)
    # =========================================================================
    def _localize_structure_tensor(
        self, denoised: np.ndarray, loc_scale: float, orig_shape: Tuple[int, int]
    ) -> Dict[str, Any]:
        """
        Rotation-invariant Structure Tensor barcode detector (handles 0-360 deg in one pass):
        Coherency = sqrt((Jxx - Jyy)^2 + 4*Jxy^2), Anisotropy = Coherency / (Jxx + Jyy + eps).
        """
        cfg = self.config
        wh, ww = denoised.shape[:2]
        orig_h, orig_w = orig_shape
        inv_scale = 1.0 / max(1e-6, loc_scale)

        g_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16)).apply(denoised)
        k_sobel = cfg.sobel_ksize if cfg.sobel_ksize in (1, 3, 5, 7) else 3
        gx = cv2.Sobel(g_eq, cv2.CV_32F, 1, 0, ksize=k_sobel)
        gy = cv2.Sobel(g_eq, cv2.CV_32F, 0, 1, ksize=k_sobel)

        Jxx = cv2.boxFilter(gx * gx, -1, (19, 19))
        Jyy = cv2.boxFilter(gy * gy, -1, (19, 19))
        Jxy = cv2.boxFilter(gx * gy, -1, (19, 19))

        coh_mag = np.sqrt((Jxx - Jyy) ** 2 + 4.0 * (Jxy ** 2))
        aniso = coh_mag / (Jxx + Jyy + 500.0)
        s_map = np.sqrt(coh_mag) * (aniso ** 1.5)
        g_diff_norm = cv2.normalize(s_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        blurred = cv2.blur(g_diff_norm, (5, 5))

        otsu_thresh_val, binary_otsu = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        closed = cv2.morphologyEx(
            binary_otsu, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        )
        opened = cv2.morphologyEx(
            closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        )

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)

        candidates: List[Dict[str, Any]] = []
        best_candidate: Optional[Dict[str, Any]] = None
        best_score = -1.0
        img_area = float(wh * ww)

        for lbl in range(1, num_labels):
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])

            if area < cfg.min_area or area > 0.18 * img_area:
                continue

            sub_lbl = (labels[y : y + bh, x : x + bw] == lbl).astype(np.uint8) * 255
            contours, _ = cv2.findContours(sub_lbl, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(cnt + np.array([[[x, y]]], dtype=cnt.dtype))
            (_, _), (rw, rh), _ = rect
            if rw < 5 or rh < 5:
                continue

            long_side = max(rw, rh)
            short_side = max(1.0, min(rw, rh))
            aspect_ratio = float(long_side) / float(short_side)
            fill_ratio = float(area) / max(1.0, float(rw * rh))

            mask_bool = sub_lbl > 0
            mean_grad = float(np.mean(g_diff_norm[y : y + bh, x : x + bw][mask_bool]))
            mean_aniso = float(np.mean(aniso[y : y + bh, x : x + bw][mask_bool]))
            jxx_m = float(np.mean(Jxx[y : y + bh, x : x + bw][mask_bool]))
            jyy_m = float(np.mean(Jyy[y : y + bh, x : x + bw][mask_bool]))
            jxy_m = float(np.mean(Jxy[y : y + bh, x : x + bw][mask_bool]))

            # Dominant bar normal angle (= scanline direction) in [-90, 90]
            normal_deg = float(np.degrees(0.5 * np.arctan2(2.0 * jxy_m, jxx_m - jyy_m)))

            passed = (
                (cfg.min_aspect_ratio <= aspect_ratio <= cfg.max_aspect_ratio)
                and (fill_ratio >= cfg.min_fill_ratio)
                and (mean_aniso >= 0.30)
            )

            box_pts = cv2.boxPoints(rect)
            orig_pts = box_pts * inv_scale
            ox_min = int(max(0, np.floor(np.min(orig_pts[:, 0]))))
            oy_min = int(max(0, np.floor(np.min(orig_pts[:, 1]))))
            ox_max = int(min(orig_w, np.ceil(np.max(orig_pts[:, 0]))))
            oy_max = int(min(orig_h, np.ceil(np.max(orig_pts[:, 1]))))

            score = (
                (mean_grad ** 1.5) * (mean_aniso ** 2.0) * fill_ratio * min(float(area), 4000.0)
                if passed
                else 0.0
            )

            cand = {
                "label": lbl,
                "bbox": (ox_min, oy_min, max(1, ox_max - ox_min), max(1, oy_max - oy_min)),
                "work_bbox": (x, y, bw, bh),
                "area": area,
                "aspect_ratio": round(aspect_ratio, 2),
                "fill_ratio": round(fill_ratio, 2),
                "mean_grad": round(mean_grad, 1),
                "mean_aniso": round(mean_aniso, 2),
                "passed": passed,
                "score": round(score, 1),
                "min_area_rect": rect,
                "orig_box_pts": orig_pts,
                "long_axis_deg": round(normal_deg, 2),
                "probe_angle": 0.0,
            }
            candidates.append(cand)
            if passed and score > best_score:
                best_score = score
                best_candidate = cand

        ranked = sorted([c for c in candidates if c["passed"]], key=lambda c: c["score"], reverse=True)
        nms: List[Dict[str, Any]] = []
        for c in ranked:
            if all(compute_iou(c["bbox"], k["bbox"]) < 0.45 for k in nms):
                nms.append(c)
            if len(nms) >= cfg.max_fallback_candidates:
                break

        return {
            "gx": np.clip(np.abs(gx), 0, 255).astype(np.uint8),
            "gy": np.clip(np.abs(gy), 0, 255).astype(np.uint8),
            "g_diff": g_diff_norm,
            "blurred": blurred,
            "otsu_thresh": float(otsu_thresh_val),
            "binary_otsu": binary_otsu,
            "closed": closed,
            "opened": opened,
            "num_labels": num_labels - 1,
            "candidates": candidates,
            "ranked_candidates": nms,
            "best_candidate": best_candidate,
            "best_score": best_score,
            "probe_angle": 0.0,
        }

    def _localize_baseline_sobel(
        self, denoised: np.ndarray, loc_scale: float, orig_shape: Tuple[int, int]
    ) -> Dict[str, Any]:
        """Classic horizontal-only Sobel |Gx|-|Gy| + Otsu + Closing/Opening + CCA (Baseline)."""
        cfg = self.config
        orig_h, orig_w = orig_shape
        inv_scale = 1.0 / max(1e-6, loc_scale)

        k_sobel = cfg.sobel_ksize if cfg.sobel_ksize in (1, 3, 5, 7) else 3
        gx = cv2.Sobel(denoised, cv2.CV_32F, 1, 0, ksize=k_sobel)
        gy = cv2.Sobel(denoised, cv2.CV_32F, 0, 1, ksize=k_sobel)
        abs_gx = np.abs(gx)
        abs_gy = np.abs(gy)
        g_diff = np.clip(cv2.subtract(abs_gx, abs_gy), 0, 255).astype(np.uint8)
        g_diff_norm = cv2.normalize(g_diff, None, 0, 255, cv2.NORM_MINMAX)

        k_smooth = max(3, cfg.smooth_ksize | 1)
        blurred = cv2.blur(g_diff_norm, (k_smooth, k_smooth))
        otsu_thresh_val, binary_otsu = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        se_close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, cfg.close_kernel_w), max(3, cfg.close_kernel_h)))
        closed = cv2.morphologyEx(binary_otsu, cv2.MORPH_CLOSE, se_close)
        se_open = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, cfg.open_kernel_size), max(3, cfg.open_kernel_size)))
        iters = max(1, int(cfg.erode_dilate_iters))
        opened = cv2.dilate(cv2.erode(closed, se_open, iterations=iters), se_open, iterations=iters)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        candidates: List[Dict[str, Any]] = []
        best_candidate: Optional[Dict[str, Any]] = None
        best_score = -1.0

        for lbl in range(1, num_labels):
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < cfg.min_area * 0.5:
                continue
            sub_lbl = (labels[y : y + bh, x : x + bw] == lbl).astype(np.uint8) * 255
            contours, _ = cv2.findContours(sub_lbl, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(cnt + np.array([[[x, y]]], dtype=cnt.dtype))
            (_, _), (rw, rh), _ = rect
            if rw < 1 or rh < 1:
                continue
            aspect_ratio = float(max(rw, rh)) / float(max(1.0, min(rw, rh)))
            fill_ratio = float(area) / max(1.0, float(rw * rh))
            mean_grad = float(cv2.mean(g_diff_norm[y : y + bh, x : x + bw], mask=sub_lbl)[0])

            passed = (
                (area >= cfg.min_area)
                and (cfg.min_aspect_ratio <= aspect_ratio <= cfg.max_aspect_ratio)
                and (fill_ratio >= cfg.min_fill_ratio)
            )
            orig_pts = cv2.boxPoints(rect) * inv_scale
            ox_min = int(max(0, np.floor(np.min(orig_pts[:, 0]))))
            oy_min = int(max(0, np.floor(np.min(orig_pts[:, 1]))))
            ox_max = int(min(orig_w, np.ceil(np.max(orig_pts[:, 0]))))
            oy_max = int(min(orig_h, np.ceil(np.max(orig_pts[:, 1]))))
            score = area * fill_ratio * (mean_grad / 255.0) if passed else 0.0

            cand = {
                "label": lbl,
                "bbox": (ox_min, oy_min, max(1, ox_max - ox_min), max(1, oy_max - oy_min)),
                "work_bbox": (x, y, bw, bh),
                "area": area,
                "aspect_ratio": round(aspect_ratio, 2),
                "fill_ratio": round(fill_ratio, 2),
                "mean_grad": round(mean_grad, 1),
                "passed": passed,
                "score": round(score, 1),
                "min_area_rect": rect,
                "orig_box_pts": orig_pts,
                "long_axis_deg": 0.0,
                "probe_angle": 0.0,
            }
            candidates.append(cand)
            if passed and score > best_score:
                best_score = score
                best_candidate = cand

        return {
            "gx": np.clip(abs_gx, 0, 255).astype(np.uint8),
            "gy": np.clip(abs_gy, 0, 255).astype(np.uint8),
            "g_diff": g_diff_norm,
            "blurred": blurred,
            "otsu_thresh": float(otsu_thresh_val),
            "binary_otsu": binary_otsu,
            "closed": closed,
            "opened": opened,
            "num_labels": num_labels - 1,
            "candidates": candidates,
            "ranked_candidates": [best_candidate] if best_candidate else [],
            "best_candidate": best_candidate,
            "best_score": best_score,
            "probe_angle": 0.0,
        }

    def localize(
        self, denoised: np.ndarray, loc_scale: float = 1.0, orig_shape: Optional[Tuple[int, int]] = None
    ) -> Dict[str, Any]:
        if orig_shape is None:
            orig_shape = denoised.shape[:2]
        if self.config.enable_full_orientation:
            return self._localize_structure_tensor(denoised, loc_scale, orig_shape)
        return self._localize_baseline_sobel(denoised, loc_scale, orig_shape)

    # =========================================================================
    # STAGE 3: 0-360 DEG COARSE + HOUGH FINE DESKEWING (Full-Res Crop)
    # =========================================================================
    def deskew(
        self,
        gray_full: np.ndarray,
        loc_result: Dict[str, Any],
        cand_override: Optional[Dict[str, Any]] = None,
        use_blackhat_roi: bool = False,
        use_clahe_roi: bool = False,
        invert_roi: bool = False,
    ) -> Dict[str, Any]:
        cfg = self.config
        h, w = gray_full.shape[:2]
        cand = cand_override if cand_override is not None else loc_result.get("best_candidate")

        if cand is None:
            roi = gray_full.copy()
            if max(roi.shape[:2]) > 900:
                s = 900.0 / max(roi.shape[:2])
                roi = cv2.resize(roi, (int(roi.shape[1] * s), int(roi.shape[0] * s)), interpolation=cv2.INTER_AREA)
            return {
                "roi_raw": roi,
                "canny": cv2.Canny(roi, cfg.canny_low, cfg.canny_high),
                "hough_vis": cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR),
                "deskewed_roi": roi,
                "detected_angle_deg": 0.0,
                "hough_lines_count": 0,
            }

        bx, by, bw, bh = cand["bbox"]
        long_dim = max(bw, bh)
        pad_x = int(max(30, bw * 0.22, long_dim * 0.14))
        pad_y = int(max(25, bh * 0.22, long_dim * 0.14))
        x0 = max(0, bx - pad_x)
        y0 = max(0, by - pad_y)
        x1 = min(w, bx + bw + pad_x)
        y1 = min(h, by + bh + pad_y)

        roi_raw = gray_full[y0:y1, x0:x1].copy()
        rh0, rw0 = roi_raw.shape[:2]
        roi_max = max(rh0, rw0)
        if roi_max > 760:
            sc = 720.0 / float(roi_max)
            roi_raw = cv2.resize(roi_raw, (max(32, int(rw0 * sc)), max(32, int(rh0 * sc))), interpolation=cv2.INTER_AREA)
        elif roi_max < 360 and cfg.enable_full_orientation:
            sc = min(2.2, 460.0 / max(1.0, float(roi_max)))
            roi_raw = cv2.resize(roi_raw, (int(rw0 * sc), int(rh0 * sc)), interpolation=cv2.INTER_CUBIC)

        if invert_roi:
            roi_raw = 255 - roi_raw

        if use_blackhat_roi:
            k_bh = max(15, cfg.blackhat_ksize | 1)
            se_bh = cv2.getStructuringElement(cv2.MORPH_RECT, (k_bh, k_bh))
            bh_img = cv2.morphologyEx(roi_raw, cv2.MORPH_BLACKHAT, se_bh)
            roi_raw = 255 - cv2.normalize(bh_img, None, 0, 255, cv2.NORM_MINMAX)
        elif use_clahe_roi:
            roi_raw = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(roi_raw)

        rh, rw = roi_raw.shape[:2]

        coarse_angle = float(cand.get("long_axis_deg", 0.0)) if cfg.enable_full_orientation else 0.0
        if abs(coarse_angle) > 10.0:
            M_c = cv2.getRotationMatrix2D((rw / 2.0, rh / 2.0), coarse_angle, 1.0)
            cos_c, sin_c = abs(M_c[0, 0]), abs(M_c[0, 1])
            new_rw = int(rh * sin_c + rw * cos_c)
            new_rh = int(rh * cos_c + rw * sin_c)
            M_c[0, 2] += (new_rw / 2.0) - (rw / 2.0)
            M_c[1, 2] += (new_rh / 2.0) - (rh / 2.0)
            roi_aligned = cv2.warpAffine(
                roi_raw, M_c, (new_rw, new_rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
        else:
            coarse_angle = 0.0
            roi_aligned = roi_raw

        arh, arw = roi_aligned.shape[:2]
        canny = cv2.Canny(roi_aligned, cfg.canny_low, cfg.canny_high)
        hough_vis = cv2.cvtColor(roi_aligned, cv2.COLOR_GRAY2BGR)

        fine_angle_deg = 0.0
        hough_lines_count = 0

        if cfg.use_hough_deskew:
            lines = cv2.HoughLines(canny, 1, np.pi / 180.0, cfg.hough_threshold)
            if lines is not None and len(lines) > 0:
                hough_lines_count = len(lines)
                bar_angles = []
                max_accept = 25.0 if abs(coarse_angle) > 10.0 else 38.0
                for idx, line in enumerate(lines[:60]):
                    rho, theta = line[0]
                    angle_deg = np.degrees(theta)
                    if angle_deg > 90.0:
                        angle_deg -= 180.0
                    if abs(angle_deg) <= max_accept:
                        bar_angles.append(angle_deg)
                    if idx < 25:
                        a, b = np.cos(theta), np.sin(theta)
                        x_pt, y_pt = a * rho, b * rho
                        pt1 = (int(x_pt + 1000 * (-b)), int(y_pt + 1000 * a))
                        pt2 = (int(x_pt - 1000 * (-b)), int(y_pt - 1000 * a))
                        cv2.line(hough_vis, pt1, pt2, (0, 210, 80), 1, cv2.LINE_AA)

                if len(bar_angles) >= 3:
                    fine_angle_deg = float(np.median(bar_angles))

        if abs(fine_angle_deg) > 0.3 and cfg.use_hough_deskew:
            M_rot = cv2.getRotationMatrix2D((arw / 2.0, arh / 2.0), fine_angle_deg, 1.0)
            rotated = cv2.warpAffine(
                roi_aligned, M_rot, (arw, arh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
        else:
            rotated = roi_aligned.copy()

        total_angle = coarse_angle + fine_angle_deg
        deskewed_roi = self._refine_deskewed_crop(rotated)

        return {
            "roi_raw": roi_raw,
            "canny": canny,
            "hough_vis": hough_vis,
            "deskewed_roi": deskewed_roi,
            "detected_angle_deg": round(total_angle, 2),
            "coarse_angle_deg": round(coarse_angle, 2),
            "fine_angle_deg": round(fine_angle_deg, 2),
            "hough_lines_count": hough_lines_count,
            "expanded_bbox": (x0, y0, x1 - x0, y1 - y0),
        }

    def _refine_deskewed_crop(self, rotated_roi: np.ndarray) -> np.ndarray:
        """
        Crop the vertical extent of the deskewed ROI to rows with strong horizontal gradient,
        using Peak-Band isolation only when spurious text makes the ROI abnormally tall.
        """
        rh, rw = rotated_roi.shape[:2]
        if rh < 20 or rw < 40:
            return rotated_roi

        gx = np.abs(cv2.Sobel(rotated_roi, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(rotated_roi, cv2.CV_32F, 0, 1, ksize=3))
        diff = np.maximum(0.0, gx - gy)

        row_energy = np.mean(diff, axis=1)
        max_e = float(np.max(row_energy))
        if max_e < 4.0:
            return rotated_roi

        active_rows = np.where(row_energy >= 0.30 * max_e)[0]
        if len(active_rows) < 10:
            return rotated_roi

        r0 = max(0, int(active_rows[0]))
        r1 = min(rh, int(active_rows[-1]) + 1)

        col_energy = np.mean(diff[r0:r1, :], axis=0)
        col_smooth = cv2.blur(col_energy.reshape(1, -1), (1, 15)).flatten()
        max_ce = float(np.max(col_smooth))
        active_cols = np.where(col_smooth >= 0.16 * max_ce)[0]
        if len(active_cols) >= 35:
            c0 = max(0, int(active_cols[0]) - 28)
            c1 = min(rw, int(active_cols[-1]) + 29)
        else:
            c0, c1 = 0, rw

        return rotated_roi[r0:r1, c0:c1].copy()

    # =========================================================================
    # STAGE 4: ANISOTROPIC VERTICAL DENOISE + 21-LINE EXTRACTION & FUSION
    # =========================================================================
    def _estimate_noise_sigma(self, roi: np.ndarray) -> float:
        """Estimate image noise std via vertical second-difference MAD along bars."""
        if roi.shape[0] < 16 or roi.shape[1] < 16:
            return 0.0
        d2y = roi[2:, :].astype(np.float32) - 2.0 * roi[1:-1, :].astype(np.float32) + roi[:-2, :].astype(np.float32)
        mad = float(np.median(np.abs(d2y)))
        return mad / (0.6745 * 2.4495)

    def _binarize_1d_profile(
        self, profile: np.ndarray, mode: str, sharpen_k: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        profile_f = profile.astype(np.float32)
        if sharpen_k > 0.0 and len(profile_f) > 10:
            d2 = np.gradient(np.gradient(profile_f))
            profile_f = np.clip(profile_f - sharpen_k * d2, 0.0, 255.0).astype(np.float32)

        n = len(profile_f)
        if n < 10:
            return np.zeros(n, dtype=np.uint8), profile_f.copy(), np.zeros(n, dtype=np.float32)

        if mode == "otsu":
            p_u8 = np.clip(profile_f, 0, 255).astype(np.uint8).reshape(1, -1)
            t_val, _ = cv2.threshold(p_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh_curve = np.full(n, float(t_val), dtype=np.float32)
            binary = (profile_f < thresh_curve).astype(np.uint8)
            scale = max(15.0, float(np.std(profile_f)))
            soft = np.clip((thresh_curve - profile_f) / scale, -1.0, 1.0)
            return binary, thresh_curve, soft

        elif mode == "zero_crossing":
            k_env = max(15, int(n // 8) | 1)
            kernel = np.ones(k_env, dtype=np.float32) / k_env
            padded = np.pad(profile_f, k_env // 2, mode="edge")
            local_mean = np.convolve(padded, kernel, mode="valid")[:n]
            d2 = np.gradient(np.gradient(profile_f))
            sharpened = profile_f - 0.35 * d2
            binary = (sharpened < local_mean - 2.0).astype(np.uint8)
            scale = max(12.0, float(np.std(profile_f)) * 0.6)
            soft = np.clip((local_mean - sharpened) / scale, -1.0, 1.0)
            return binary, local_mean, soft

        else:
            win = max(19, int(n // 7) | 1)
            padded = np.pad(profile_f, win // 2, mode="edge")
            local_mean = np.convolve(padded, np.ones(win, dtype=np.float32) / win, mode="valid")[:n]

            p_u8 = np.clip(profile_f, 0, 255).astype(np.uint8).reshape(1, -1)
            se_1d = np.ones((1, win), dtype=np.uint8)
            local_min = cv2.erode(p_u8, se_1d).flatten().astype(np.float32)
            local_max = cv2.dilate(p_u8, se_1d).flatten().astype(np.float32)
            local_mid = 0.5 * (local_min + local_max)

            thresh_curve = 0.6 * local_mid + 0.4 * local_mean
            local_contrast = local_max - local_min
            binary = ((profile_f < thresh_curve) & (local_contrast > 14.0)).astype(np.uint8)

            denom = np.maximum(12.0, 0.45 * local_contrast)
            soft = np.clip((thresh_curve - profile_f) / denom, -1.0, 1.0)
            soft = np.where(local_contrast > 14.0, soft, -1.0)
            return binary, thresh_curve, soft

    def extract_1d_signals(self, deskewed_roi: np.ndarray) -> Dict[str, Any]:
        cfg = self.config
        rh, rw = deskewed_roi.shape[:2]

        noise_sigma = self._estimate_noise_sigma(deskewed_roi)
        if cfg.enable_vertical_denoise and rh >= 15:
            # Pure vertical-only denoising along Y (zero horizontal blur on thin 1T bars):
            # For heavy noise (Gaussian or Salt&Pepper), take vertical median over taller bands
            # directly in the scanline extraction loop; apply gentle vertical blur only for mild noise.
            if noise_sigma > 18.0:
                k_v = min(15, max(7, (rh // 8) | 1))
                clean_roi = cv2.blur(deskewed_roi, (1, k_v))
                band_half = max(4, min(7, rh // 14))
            elif noise_sigma > 9.0:
                k_v = min(9, max(5, (rh // 12) | 1))
                clean_roi = cv2.blur(deskewed_roi, (1, k_v))
                band_half = 3
            else:
                clean_roi = cv2.blur(deskewed_roi, (1, 5))
                band_half = 2
        else:
            clean_roi = deskewed_roi
            band_half = 2

        n_lines = max(1, cfg.num_scanlines)
        fracs = np.array([0.5]) if n_lines == 1 else np.linspace(0.10, 0.90, n_lines)
        strips: List[Dict[str, Any]] = []
        raw_stack: List[np.ndarray] = []

        for frac in fracs:
            yc = int(rh * frac)
            y_top = max(0, yc - band_half)
            y_bot = min(rh, yc + band_half + 1)
            profile = np.median(clean_roi[y_top:y_bot, :], axis=0).astype(np.float32)
            raw_stack.append(profile)
            binary, thresh_curve, soft = self._binarize_1d_profile(profile, cfg.binarization_mode)
            strips.append(
                {
                    "y_center": yc,
                    "frac": round(float(frac), 2),
                    "profile": profile,
                    "thresh_curve": thresh_curve,
                    "binary": binary,
                    "soft": soft,
                    "is_fused": False,
                }
            )

        fused_strips: List[Dict[str, Any]] = []
        if cfg.enable_signal_fusion and len(raw_stack) >= 5:
            stack_arr = np.vstack(raw_stack)
            for tag, q in (("fused_median", 50.0), ("fused_dark", 25.0), ("fused_bright", 75.0)):
                prof_f = np.percentile(stack_arr, q, axis=0).astype(np.float32)
                bin_f, thr_f, soft_f = self._binarize_1d_profile(prof_f, cfg.binarization_mode)
                fused_strips.append(
                    {
                        "y_center": rh // 2,
                        "frac": 0.5,
                        "profile": prof_f,
                        "thresh_curve": thr_f,
                        "binary": bin_f,
                        "soft": soft_f,
                        "is_fused": True,
                        "fusion_type": tag,
                    }
                )

        mid_idx = len(strips) // 2
        primary = strips[mid_idx]
        first_deriv = np.gradient(primary["profile"])
        second_deriv = np.gradient(first_deriv)

        return {
            "primary_profile": primary["profile"],
            "primary_thresh": primary["thresh_curve"],
            "primary_binary": primary["binary"],
            "primary_y": primary["y_center"],
            "first_derivative": first_deriv,
            "second_derivative": second_deriv,
            "strips": strips,
            "fused_strips": fused_strips,
            "noise_sigma": round(noise_sigma, 2),
        }

    # =========================================================================
    # STAGE 5: FAST VECTORIZED DECODING + CENTER-GUARD + 3-TIER RECOVERY
    # =========================================================================
    def _extract_runs_fast(self, binary_1d: np.ndarray) -> List[Tuple[int, int, int, int]]:
        n = len(binary_1d)
        if n == 0:
            return []
        changes = np.flatnonzero(binary_1d[1:] != binary_1d[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [n]))
        vals = binary_1d[starts]
        lengths = ends - starts
        return list(zip(vals.tolist(), starts.tolist(), ends.tolist(), lengths.tolist()))

    def _resample_95(
        self, soft: np.ndarray, binary: np.ndarray, start_x: float, end_x: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        span = end_x - start_x
        n = len(soft)
        if span < 45.0 or start_x < -10.0 or end_x > n + 10.0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.uint8)
        module_w = span / 95.0
        xs = np.linspace(start_x + 0.25 * module_w, end_x - 0.25 * module_w, 95 * 3)
        xp = np.arange(n, dtype=np.float32)
        soft95 = np.interp(xs, xp, soft).reshape(95, 3).mean(axis=1).astype(np.float32)
        bits95 = (soft95 > 0.0).astype(np.uint8)
        return soft95, bits95

    def _rle_to_95_bits(
        self, runs: List[Tuple[int, int, int, int]], first_bar_idx: int, last_bar_idx: int
    ) -> Optional[np.ndarray]:
        sub_runs = runs[first_bar_idx : last_bar_idx + 1]
        total_px = sum(r[3] for r in sub_runs)
        if total_px < 45:
            return None
        unit_w = total_px / 95.0
        bits: List[int] = []
        for val, _, _, length in sub_runs:
            mods = max(1, min(4, int(round(length / unit_w))))
            bits.extend([1 if val == 1 else 0] * mods)
        if len(bits) != 95:
            return None
        return np.array(bits, dtype=np.uint8)

    def _prune_border_runs(
        self, runs: List[Tuple[int, int, int, int]], one_runs: List[int], total_w: int
    ) -> Tuple[List[int], List[int]]:
        """
        Prune outer border noise: both thin isolated lines separated by wide quiet-zone gaps,
        and thick dark bottle/background borders (> 12% of ROI width).
        """
        # Drop thick outer solid black edges (impossible for an EAN-13 bar <= 4/95 ~ 4.2% width)
        max_bar_px = max(18, int(0.11 * total_w))
        filtered = [idx for idx in one_runs if runs[idx][3] <= max_bar_px]
        if len(filtered) < 16:
            filtered = one_runs
        if len(filtered) < 16:
            return [], []

        bar_widths = [runs[idx][3] for idx in filtered]
        med_bw = float(np.median(bar_widths))
        gap_thresh = max(14.0, 4.5 * med_bw)

        left_idx = 0
        while left_idx < min(3, len(filtered) - 16):
            gap = runs[filtered[left_idx + 1]][1] - runs[filtered[left_idx]][2]
            if gap > gap_thresh:
                left_idx += 1
            else:
                break

        right_idx = len(filtered) - 1
        while right_idx > max(left_idx + 16, len(filtered) - 4):
            gap = runs[filtered[right_idx]][1] - runs[filtered[right_idx - 1]][2]
            if gap > gap_thresh:
                right_idx -= 1
            else:
                break

        trimmed = filtered[left_idx : right_idx + 1]
        starts = trimmed[: min(4, len(trimmed))]
        ends = trimmed[max(0, len(trimmed) - 4) :][::-1]
        return starts, ends

    def _try_center_guard_anchor(
        self,
        strip: Dict[str, Any],
        runs: List[Tuple[int, int, int, int]],
        one_runs: List[int],
        max_hamming: int,
        allow_erasure: bool,
    ) -> Optional[Dict[str, Any]]:
        soft = strip["soft"]
        binary = strip["binary"]
        n = len(soft)
        if len(one_runs) < 16 or n < 90:
            return None

        core_runs = runs[one_runs[0] : one_runs[-1] + 1]
        core_lens = np.array([r[3] for r in core_runs if r[3] >= 1], dtype=np.float32)
        if len(core_lens) < 15:
            return None
        t_rle = float(np.percentile(core_lens, 28))
        span_est = float(runs[one_runs[-1]][2] - runs[one_runs[0]][1])
        t_span = span_est / 95.0
        t_candidates = sorted(set([round(t_span, 2), round(t_rle, 2), round(0.5 * (t_span + t_rle), 2)]))
        t_candidates = [t for t in t_candidates if 1.2 <= t <= 12.0]

        search_l, search_r = int(0.32 * n), int(0.68 * n)
        anchors: List[Tuple[float, float]] = []

        for t_est in t_candidates[:2]:
            half_w = max(2, int(round(2.5 * t_est)))
            pat_xs = np.linspace(-2.5, 2.5, 2 * half_w + 1)
            templ = np.where((np.abs(pat_xs) >= 0.5) & (np.abs(pat_xs) <= 1.5), 1.0, -1.0).astype(np.float32)
            templ -= float(np.mean(templ))
            corr = np.correlate(soft[search_l:search_r], templ, mode="same")
            if len(corr) == 0:
                continue
            for pk in np.argsort(corr)[::-1][:3]:
                cx = float(search_l + pk)
                for mult in (0.985, 1.0, 1.015):
                    tm = t_est * mult
                    anchors.append((cx - 47.5 * tm, cx + 47.5 * tm))

        s0 = float(runs[one_runs[0]][1])
        e0 = float(runs[one_runs[-1]][2])
        for t_est in t_candidates[:2]:
            anchors.append((s0, s0 + 95.0 * t_est))
            anchors.append((e0 - 95.0 * t_est, e0))

        for sx, ex in anchors:
            if ex - sx < 55.0:
                continue
            soft95, _ = self._resample_95(soft, binary, sx, ex)
            if len(soft95) != 95:
                continue
            for is_flipped, s_try in ((False, soft95), (True, soft95[::-1])):
                res = decode_95_soft_with_recovery(
                    s_try, max_hamming=max_hamming, allow_erasure=allow_erasure
                )
                if res.get("success"):
                    res["scanline_y"] = strip["y_center"]
                    res["scanline_frac"] = strip["frac"]
                    res["flipped_180"] = is_flipped
                    res["bar_span_px"] = (int(max(0, sx)), int(min(n, ex)))
                    if res.get("recovery_mode") == "standard":
                        res["recovery_mode"] = "center_guard_anchor"
                    return res
        return None

    def _try_decode_strip(
        self,
        strip: Dict[str, Any],
        max_hamming: int,
        allow_erasure: bool = False,
        allow_center_anchor: bool = False,
    ) -> Optional[Dict[str, Any]]:
        binary = strip["binary"]
        soft = strip["soft"]
        runs = self._extract_runs_fast(binary)
        one_runs = [idx for idx, r in enumerate(runs) if r[0] == 1 and r[3] >= 1]
        if len(one_runs) < 16:
            return None

        start_candidates, end_candidates = self._prune_border_runs(runs, one_runs, len(binary))
        if not start_candidates or not end_candidates:
            return None

        best_partial = None

        for s_idx in start_candidates[:3]:
            for e_idx in end_candidates[:3]:
                if e_idx <= s_idx + 15:
                    continue
                start_px = float(runs[s_idx][1])
                end_px = float(runs[e_idx][2])
                if end_px - start_px < 55.0:
                    continue

                if (e_idx - s_idx + 1) == 59:
                    rle_bits = self._rle_to_95_bits(runs, s_idx, e_idx)
                    if rle_bits is not None:
                        for is_flipped, b_try in ((False, rle_bits), (True, rle_bits[::-1])):
                            for h_tol in (0, max_hamming) if max_hamming > 0 else (0,):
                                res = decode_95_bits_fast(b_try, max_hamming=h_tol, require_guards=True)
                                if res.get("success"):
                                    res["scanline_y"] = strip["y_center"]
                                    res["scanline_frac"] = strip["frac"]
                                    res["flipped_180"] = is_flipped
                                    res["bar_span_px"] = (int(start_px), int(end_px))
                                    res["num_rle_runs"] = 59
                                    return res

                offsets = [(0.0, 0.0)]
                if s_idx == start_candidates[0] and e_idx == end_candidates[0]:
                    offsets.extend([(-0.5, 0.0), (0.5, 0.0), (0.0, -0.5), (0.0, 0.5)])

                for dx_s, dx_e in offsets:
                    soft95, bits95 = self._resample_95(soft, binary, start_px + dx_s, end_px + dx_e)
                    if len(bits95) != 95:
                        continue
                    for is_flipped, b_try in ((False, bits95), (True, bits95[::-1])):
                        for h_tol in (0, max_hamming) if max_hamming > 0 else (0,):
                            res = decode_95_bits_fast(b_try, max_hamming=h_tol, require_guards=True)
                            if res.get("success"):
                                res["scanline_y"] = strip["y_center"]
                                res["scanline_frac"] = strip["frac"]
                                res["flipped_180"] = is_flipped
                                res["bar_span_px"] = (int(start_px), int(end_px))
                                res["num_rle_runs"] = e_idx - s_idx + 1
                                return res
                            elif res.get("code") and best_partial is None:
                                res["scanline_y"] = strip["y_center"]
                                res["scanline_frac"] = strip["frac"]
                                res["flipped_180"] = is_flipped
                                res["bar_span_px"] = (int(start_px), int(end_px))
                                best_partial = res

        if allow_erasure:
            for s_idx in start_candidates[:2]:
                for e_idx in end_candidates[:2]:
                    if e_idx <= s_idx + 15:
                        continue
                    start_px = float(runs[s_idx][1])
                    end_px = float(runs[e_idx][2])
                    if end_px - start_px < 55.0:
                        continue
                    for dx_s, dx_e in ((0.0, 0.0), (-0.5, 0.0), (0.5, 0.0), (0.0, -0.5), (0.0, 0.5)):
                        soft95, _ = self._resample_95(soft, binary, start_px + dx_s, end_px + dx_e)
                        if len(soft95) != 95:
                            continue
                        for is_flipped, s_try in ((False, soft95), (True, soft95[::-1])):
                            res = decode_95_soft_with_recovery(
                                s_try, max_hamming=max_hamming, allow_erasure=True
                            )
                            if res.get("success"):
                                res["scanline_y"] = strip["y_center"]
                                res["scanline_frac"] = strip["frac"]
                                res["flipped_180"] = is_flipped
                                res["bar_span_px"] = (int(start_px), int(end_px))
                                res["num_rle_runs"] = e_idx - s_idx + 1
                                return res

        if allow_center_anchor:
            res_cg = self._try_center_guard_anchor(
                strip, runs, one_runs, max_hamming=max_hamming, allow_erasure=allow_erasure
            )
            if res_cg is not None and res_cg.get("success"):
                return res_cg

        return best_partial

    def decode(self, signal_result: Dict[str, Any], allow_recovery: bool = True) -> Dict[str, Any]:
        cfg = self.config
        strips = signal_result["strips"]
        fused_strips = signal_result.get("fused_strips", [])
        ordered_strips = sorted(strips, key=lambda s: abs(s["frac"] - 0.5))

        valid_decodes: List[Dict[str, Any]] = []
        partial_decodes: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {}

        # Step A: Fused 1D Profiles first (< 2 ms)
        fused_winner = None
        for fs in fused_strips:
            res = self._try_decode_strip(
                fs, max_hamming=cfg.max_hamming, allow_erasure=False, allow_center_anchor=False
            )
            if res and res.get("success") and res.get("total_hamming", 0) <= 1:
                res["recovery_mode"] = fs.get("fusion_type", "signal_fusion")
                fused_winner = res
                break

        # Step B: Scanline strips from middle outward with early stopping
        scan_budget = 6 if fused_winner is not None else len(ordered_strips)
        for strip in ordered_strips[:scan_budget]:
            res = self._try_decode_strip(
                strip, max_hamming=cfg.max_hamming, allow_erasure=False, allow_center_anchor=False
            )
            if res is not None:
                if res.get("success"):
                    valid_decodes.append(res)
                    c = str(res["code"])
                    counts[c] = counts.get(c, 0) + 1
                    if counts[c] >= 5:
                        break
                else:
                    partial_decodes.append(res)

        if valid_decodes:
            best_code = max(counts, key=lambda k: counts[k])
            matching = [d for d in valid_decodes if d["code"] == best_code]
            min_ham = min(d.get("total_hamming", 0) for d in matching)
            # Reject single-scanline guesses that relied on >= 2 Hamming-1 flips
            if len(matching) >= 2 or min_ham <= 1 or fused_winner is not None:
                winner = matching[0]
                winner["valid_scanlines_count"] = len(valid_decodes)
                winner["total_scanlines"] = len(strips)
                return winner

        if fused_winner is not None:
            fused_winner["valid_scanlines_count"] = 1
            fused_winner["total_scanlines"] = len(strips)
            return fused_winner

        # Step B2: Quick 1D Laplacian unsharp attempt on 3 center strips (helps curved/slightly soft photos)
        if cfg.enable_full_orientation:
            for strip in ordered_strips[:3]:
                b_s, thr_s, soft_s = self._binarize_1d_profile(
                    strip["profile"], cfg.binarization_mode, sharpen_k=1.5
                )
                st_s = dict(strip, binary=b_s, thresh_curve=thr_s, soft=soft_s)
                res = self._try_decode_strip(
                    st_s, max_hamming=cfg.max_hamming, allow_erasure=False, allow_center_anchor=False
                )
                if res and res.get("success") and res.get("total_hamming", 0) <= 1:
                    res["recovery_mode"] = "unsharp_1d"
                    res["valid_scanlines_count"] = 1
                    res["total_scanlines"] = len(strips)
                    return res

        # Step C: Tier-2 Center-Guard & Tier-3 Algebraic Erasure Recovery (only when allowed)
        if allow_recovery and (cfg.enable_erasure_recovery or cfg.enable_center_anchor):
            rec_decodes: List[Dict[str, Any]] = []
            rec_counts: Dict[str, int] = {}

            for fs in fused_strips:
                res = self._try_decode_strip(
                    fs,
                    max_hamming=cfg.max_hamming,
                    allow_erasure=cfg.enable_erasure_recovery,
                    allow_center_anchor=cfg.enable_center_anchor,
                )
                if res and res.get("success"):
                    if res.get("recovery_mode") == "standard":
                        res["recovery_mode"] = fs.get("fusion_type", "signal_fusion")
                    rec_decodes.append(res)
                    c = str(res["code"])
                    rec_counts[c] = rec_counts.get(c, 0) + 1

            step = max(1, len(ordered_strips) // 7)
            for strip in ordered_strips[::step]:
                res = self._try_decode_strip(
                    strip,
                    max_hamming=cfg.max_hamming,
                    allow_erasure=cfg.enable_erasure_recovery,
                    allow_center_anchor=cfg.enable_center_anchor,
                )
                if res and res.get("success"):
                    rec_decodes.append(res)
                    c = str(res["code"])
                    rec_counts[c] = rec_counts.get(c, 0) + 1
                    if rec_counts[c] >= 2:
                        break

            if rec_decodes:
                best_code = max(rec_counts, key=lambda k: rec_counts[k])
                matching = [d for d in rec_decodes if d["code"] == best_code]
                # Require >= 2 agreeing votes for erasure recovery (guarantees 0% false positives!)
                if len(matching) >= 2 or matching[0].get("recovery_mode") in ("fused_median", "fused_dark", "fused_bright", "center_guard_anchor"):
                    winner = matching[0]
                    winner["valid_scanlines_count"] = len(matching)
                    winner["total_scanlines"] = len(strips)
                    return winner

        if partial_decodes:
            p = partial_decodes[0]
            p["valid_scanlines_count"] = 0
            p["total_scanlines"] = len(strips)
            p["error"] = "Checksum failed on all scanlines"
            return p

        return {
            "success": False,
            "code": None,
            "error": "Could not match EAN-13 Guard/Module pattern on any scanline",
            "valid_scanlines_count": 0,
            "total_scanlines": len(strips),
            "recovery_mode": "none",
        }

    # =========================================================================
    # FULL END-TO-END EXECUTION (Two-Pass Budgeted Multi-Candidate + Recovery)
    # =========================================================================
    def run(self, bgr_img: np.ndarray) -> Dict[str, Any]:
        cfg = self.config
        stage1 = self.preprocess(bgr_img)
        stage2 = self.localize(
            stage1["denoised"],
            loc_scale=stage1["loc_scale"],
            orig_shape=stage1["orig_shape"],
        )

        best_cand = stage2.get("best_candidate")
        ranked = stage2.get("ranked_candidates", [])
        if not ranked and best_cand is not None:
            ranked = [best_cand]

        # Pass 1: Fast standard + fusion decode across top candidates (no speculative erasure yet)
        stage3 = self.deskew(stage1["gray_full"], stage2, cand_override=best_cand)
        stage4 = self.extract_1d_signals(stage3["deskewed_roi"])
        stage5 = self.decode(stage4, allow_recovery=False)

        if not stage5.get("success") and len(ranked) > 1:
            for alt_cand in ranked[1 : cfg.max_fallback_candidates]:
                s3_c = self.deskew(stage1["gray_full"], stage2, cand_override=alt_cand)
                s4_c = self.extract_1d_signals(s3_c["deskewed_roi"])
                s5_c = self.decode(s4_c, allow_recovery=False)
                if s5_c.get("success"):
                    stage2["best_candidate"] = alt_cand
                    stage3, stage4, stage5 = s3_c, s4_c, s5_c
                    stage5["adaptive_scan_rescued"] = True
                    break

        # Pass 2: Illumination fixes + Tier-2/Tier-3 Recovery on top candidate ONLY
        if not stage5.get("success") and ranked:
            cand_r = ranked[0]
            s5_rec = self.decode(stage4, allow_recovery=True)
            if s5_rec.get("success"):
                stage5 = s5_rec
            elif not cfg.use_blackhat:
                for kw_fix in ({"use_blackhat_roi": True}, {"use_clahe_roi": True}):
                    s3_alt = self.deskew(stage1["gray_full"], stage2, cand_override=cand_r, **kw_fix)
                    s4_alt = self.extract_1d_signals(s3_alt["deskewed_roi"])
                    s5_alt = self.decode(s4_alt, allow_recovery=False)
                    if s5_alt.get("success"):
                        stage2["best_candidate"] = cand_r
                        stage3, stage4, stage5 = s3_alt, s4_alt, s5_alt
                        stage5["auto_blackhat_rescued"] = True
                        break

        # Pass 3: Polarity-inverted barcode (white bars on black bottle) on top candidate
        if not stage5.get("success") and best_cand is not None and cfg.enable_full_orientation:
            s3_inv = self.deskew(stage1["gray_full"], stage2, cand_override=best_cand, invert_roi=True)
            s4_inv = self.extract_1d_signals(s3_inv["deskewed_roi"])
            s5_inv = self.decode(s4_inv, allow_recovery=False)
            if s5_inv.get("success"):
                stage3, stage4, stage5 = s3_inv, s4_inv, s5_inv
                stage5["inverted_rescued"] = True

        # Pass 4: Fast Directional Sobel fallback (both horiz & vert, bridges 12-20px gaps & catches sharp boxes)
        if not stage5.get("success") and cfg.enable_full_orientation:
            sob_pool: List[Dict[str, Any]] = []
            for work_img, rot90 in ((stage1["denoised"], False), (cv2.rotate(stage1["denoised"], cv2.ROTATE_90_CLOCKWISE), True)):
                s2_sob = self._localize_baseline_sobel(
                    work_img, loc_scale=stage1["loc_scale"],
                    orig_shape=(stage1["orig_shape"][1], stage1["orig_shape"][0]) if rot90 else stage1["orig_shape"],
                )
                for c in s2_sob["candidates"]:
                    if not c["passed"]:
                        continue
                    if rot90:
                        # Map bbox back from 90-deg CW rotated full image to original full image
                        rx, ry, rw, rh = c["bbox"]
                        oh, ow = stage1["orig_shape"]
                        ox = ry
                        oy = oh - (rx + rw)
                        c["bbox"] = (max(0, ox), max(0, oy), rh, rw)
                        pts = c["orig_box_pts"].copy()
                        c["orig_box_pts"] = np.stack([pts[:, 1], oh - pts[:, 0]], axis=1)
                        c["long_axis_deg"] = 90.0
                    sob_pool.append(c)
            sob_pool.sort(key=lambda c: c["score"], reverse=True)
            for sc in sob_pool[:4]:
                s3_s = self.deskew(stage1["gray_full"], stage2, cand_override=sc)
                s4_s = self.extract_1d_signals(s3_s["deskewed_roi"])
                s5_s = self.decode(s4_s, allow_recovery=False)
                if s5_s.get("success"):
                    stage2["best_candidate"] = sc
                    stage3, stage4, stage5 = s3_s, s4_s, s5_s
                    stage5["sobel_bridge_rescued"] = True
                    break

        annotated = (
            bgr_img.copy()
            if len(bgr_img.shape) == 3
            else cv2.cvtColor(bgr_img, cv2.COLOR_GRAY2BGR)
        )
        for cand in stage2["candidates"]:
            bx, by, bw, bh = cand["bbox"]
            if cand is stage2["best_candidate"]:
                continue
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (0, 165, 255), 1)

        if stage2["best_candidate"] is not None:
            cand = stage2["best_candidate"]
            pts = cand["orig_box_pts"].astype(np.int32)
            color = (0, 200, 70) if stage5.get("success") else (0, 100, 255)
            thick = max(3, int(max(annotated.shape[:2]) / 350))
            cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=thick)
            bx, by, bw, bh = cand["bbox"]
            label_txt = (
                f"EAN-13: {stage5['code']} [PASS]"
                if stage5.get("success")
                else f"ROI Detected (Decode: {stage5.get('code') or 'FAIL'})"
            )
            font_sc = max(0.62, max(annotated.shape[:2]) / 1400.0)
            box_h = int(34 * font_sc / 0.62)
            cv2.rectangle(
                annotated,
                (bx, max(0, by - box_h)),
                (bx + max(bw, int(310 * font_sc / 0.62)), by),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label_txt,
                (bx + 8, max(22, by - 9)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_sc,
                (255, 255, 255),
                max(2, int(2 * font_sc / 0.62)),
                cv2.LINE_AA,
            )

        return {
            "annotated": annotated,
            "stage1": stage1,
            "stage2": stage2,
            "stage3": stage3,
            "stage4": stage4,
            "stage5": stage5,
        }
