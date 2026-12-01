# รายงานผลการทดสอบระบบค้นหาและถอดรหัสบาร์โค้ด 1 มิติ (Team 007x - KMUTT)

## 1. สรุปผลเปรียบเทียบ Baseline vs Ours บนชุด Held-out Test (ไม่ปะปนชุด Dev)
- **จำนวนชุดข้อมูลทั้งหมด:** 50 ภาพ (Dev Tuning: 18 ภาพ | Held-out Test: 32 ภาพ)
- **Baseline (Single-Scale Otsu, 1-Scanline):** Decode = **14.3%**, Loc = **50.0%**, Mean Time = `60.6 ms`, Checksum Integrity = **100.0%**
- **Ours (Team 007x):** Decode = **60.7%**, Loc = **89.3%**, Mean Time = **`165.1 ms`** (Median `134.4 ms`), Checksum Integrity = **100.0%**
- **9MP Coarse-to-Fine Speed Ablation (`max_loc_dim=0` -> `1100`):** `452.8 ms` -> **`53.3 ms`** (**8.5x Faster**)

## 2. ผลการทดสอบรายภาพ (Ours)

| Split | หมวดหมู่ | ไฟล์ | GT | Pred | IoU | Mode | ms | สถานะ |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| dev | 00_real_samples | `real_01_est_can.jpg` | `8850486100884` | `8850486100884` | `1.00` | `fused_dark` | `76.9` | **PASS** |
| test | 00_real_samples | `real_02_spray_bottle.jpg` | `8851932431088` | `8851932431088` | `1.00` | `standard` | `159.2` | **PASS** |
| test | 00_real_samples | `real_03_nivea_bottle.jpg` | `8850029816173` | `-` | `0.00` | `none` | `116.0` | **FAILURE CASE** |
| test | 00_real_samples | `20261201_225722.jpg` | `8992772065177` | `-` | `0.00` | `none` | `202.2` | **MISS** |
| dev | 00_real_samples | `20261201_225730.jpg` | `8851954103116` | `-` | `0.00` | `none` | `193.5` | **MISS** |
| test | 00_real_samples | `20261201_225735.jpg` | `8850250003977` | `8850250003977` | `1.00` | `standard` | `160.9` | **PASS** |
| dev | 00_real_samples | `20261201_225744.jpg` | `8851683002667` | `8851683002667` | `1.00` | `standard` | `187.8` | **PASS** |
| test | 00_real_samples | `20261201_225756.jpg` | `8859095816377` | `-` | `0.00` | `none` | `148.8` | **MISS** |
| test | 00_real_samples | `20261201_225803.jpg` | `8851989030401` | `8851989030401` | `1.00` | `standard` | `202.5` | **PASS** |
| dev | 00_real_samples | `20261201_225814.jpg` | `8854060607011` | `8854060607011` | `1.00` | `standard` | `148.9` | **PASS** |
| test | 00_real_samples | `20261201_225818.jpg` | `8851102004111` | `8851102004111` | `1.00` | `standard` | `54.0` | **PASS** |
| dev | 00_real_samples | `20261201_225823.jpg` | `4005808828869` | `-` | `0.17` | `none` | `213.9` | **MISS** |
| test | 00_real_samples | `20261201_225841.jpg` | `8850046151301` | `8850046151301` | `1.00` | `standard` | `55.2` | **PASS** |
| test | 00_real_samples | `20261201_225849.jpg` | `8850175023708` | `8850175023708` | `1.00` | `standard` | `52.9` | **PASS** |
| test | 00_real_samples | `20261201_225900.jpg` | `0198376990381` | `-` | `0.89` | `none` | `276.8` | **FAILURE CASE** |
| dev | 00_real_samples | `20261201_225906.jpg` | `CODE128_REJECT` | `-` | `0.00` | `none` | `158.5` | **FAILURE CASE** |
| dev | 02_real_heavy_noise | `rnoise_01_gauss25.jpg` | `8850175023708` | `8850175023708` | `0.74` | `standard` | `62.0` | **PASS** |
| test | 02_real_heavy_noise | `rnoise_02_gauss40.jpg` | `8851102004111` | `-` | `0.59` | `none` | `351.2` | **MISS** |
| test | 02_real_heavy_noise | `rnoise_03_gauss55.jpg` | `8854060607011` | `-` | `0.73` | `none` | `348.0` | **MISS** |
| test | 02_real_heavy_noise | `rnoise_04_gauss70.jpg` | `8851683002667` | `-` | `0.73` | `none` | `315.8` | **MISS** |
| dev | 02_real_heavy_noise | `rnoise_05_sp4.jpg` | `8851989030401` | `-` | `0.67` | `none` | `324.9` | **MISS** |
| test | 02_real_heavy_noise | `rnoise_06_sp8.jpg` | `8850046151301` | `-` | `0.81` | `none` | `376.3` | **MISS** |
| test | 02_real_heavy_noise | `rnoise_07_sp15.jpg` | `8850175023708` | `-` | `0.75` | `none` | `317.2` | **MISS** |
| dev | 02_real_heavy_noise | `rnoise_08_speckle20.jpg` | `8850250003977` | `8850250003977` | `0.71` | `standard` | `65.7` | **PASS** |
| test | 02_real_heavy_noise | `rnoise_09_speckle30.jpg` | `8851102004111` | `-` | `0.60` | `none` | `313.7` | **MISS** |
| test | 02_real_heavy_noise | `rnoise_10_lowlight_iso.jpg` | `8851932431088` | `8851932431088` | `0.96` | `standard` | `48.2` | **PASS** |
| dev | 03_real_broken_1to4bars | `rbroken_01_1bar_vert.jpg` | `8850175023708` | `8850175023708` | `0.71` | `standard` | `285.2` | **PASS** |
| test | 03_real_broken_1to4bars | `rbroken_02_2bar_vert.jpg` | `8851102004111` | `-` | `0.64` | `none` | `317.5` | **MISS** |
| test | 03_real_broken_1to4bars | `rbroken_03_3bar_vert.jpg` | `8854060607011` | `8854060607011` | `0.78` | `erasure_1digit` | `120.1` | **PASS** |
| test | 03_real_broken_1to4bars | `rbroken_04_4bar_vert.jpg` | `8850175023708` | `9858275023708` | `0.75` | `none` | `308.3` | **MISS** |
| dev | 03_real_broken_1to4bars | `rbroken_05_diag_6px.jpg` | `8851683002667` | `8851683002667` | `0.41` | `standard` | `55.9` | **PASS** |
| test | 03_real_broken_1to4bars | `rbroken_06_diag_10px.jpg` | `8851102004111` | `8851102004111` | `0.60` | `standard` | `49.8` | **PASS** |
| test | 03_real_broken_1to4bars | `rbroken_07_diag_14px.jpg` | `8851989030401` | `-` | `0.54` | `none` | `305.5` | **MISS** |
| dev | 03_real_broken_1to4bars | `rbroken_08_partial_3bar.jpg` | `8850046151301` | `8850046151301` | `0.86` | `standard` | `54.7` | **PASS** |
| test | 03_real_broken_1to4bars | `rbroken_09_partial_4bar.jpg` | `8850250003977` | `8850250003977` | `0.71` | `standard` | `58.4` | **PASS** |
| dev | 03_real_broken_1to4bars | `rbroken_10_horiz_cut30.jpg` | `8850175023708` | `8850175023708` | `0.27` | `standard` | `43.8` | **PASS** |
| test | 03_real_broken_1to4bars | `rbroken_11_start_guard_1bar.jpg` | `8851102004111` | `8851102004111` | `0.61` | `standard` | `48.4` | **PASS** |
| test | 03_real_broken_1to4bars | `rbroken_12_end_guard_2bar.jpg` | `8854060607011` | `8854060607011` | `0.78` | `standard` | `46.6` | **PASS** |
| dev | 04_real_shadow_and_skew | `rshadow_01_diag_shadow.jpg` | `8851102004111` | `8851102004111` | `0.60` | `standard` | `43.7` | **PASS** |
| test | 04_real_shadow_and_skew | `rshadow_02_glare_spot.jpg` | `8850175023708` | `8850175023708` | `0.75` | `standard` | `48.0` | **PASS** |
| test | 04_real_shadow_and_skew | `rshadow_03_low_contrast.jpg` | `8854060607011` | `8854060607011` | `0.78` | `standard` | `46.2` | **PASS** |
| dev | 04_real_shadow_and_skew | `rshadow_04_venetian.jpg` | `8850486100884` | `8850486100884` | `0.00` | `standard` | `157.5` | **PASS** |
| test | 04_real_shadow_and_skew | `rskew_05_plus45.jpg` | `8851102004111` | `8851102004111` | `0.42` | `fused_dark` | `60.6` | **PASS** |
| dev | 04_real_shadow_and_skew | `rskew_06_minus45.jpg` | `8850175023708` | `8850175023708` | `0.82` | `standard` | `52.8` | **PASS** |
| test | 04_real_shadow_and_skew | `rskew_07_upside180.jpg` | `8854060607011` | `8854060607011` | `0.78` | `standard` | `56.0` | **PASS** |
| test | 04_real_shadow_and_skew | `rskew_08_tilt35_shadow.jpg` | `8851683002667` | `8851683002667` | `0.57` | `standard` | `51.7` | **PASS** |
| dev | 05_failure_cases | `rfail_01_motion_blur25.jpg` | `8851102004111` | `-` | `0.00` | `none` | `142.0` | **FAILURE CASE** |
| test | 05_failure_cases | `rfail_02_defocus_sigma12.jpg` | `8850175023708` | `-` | `0.34` | `none` | `105.5` | **FAILURE CASE** |
| test | 05_failure_cases | `rfail_03_torn_40pct.jpg` | `8854060607011` | `-` | `0.27` | `none` | `114.8` | **FAILURE CASE** |
| dev | 05_failure_cases | `rfail_04_extreme_lowres.jpg` | `8851989030401` | `-` | `0.15` | `none` | `68.8` | **FAILURE CASE** |
