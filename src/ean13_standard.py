"""
EAN-13 / UPC-A Barcode Standard Definitions, Fast LUT Matching, and
Modulo-10 Algebraic Erasure Recovery Utilities.
Used for Stage 5 (1D Barcode Decoding) and Dataset Generation.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# L-code (odd parity), G-code (even parity), R-code (even parity, bitwise NOT of L-code)
L_CODES: Dict[int, str] = {
    0: "0001101",
    1: "0011001",
    2: "0010011",
    3: "0111101",
    4: "0100011",
    5: "0110001",
    6: "0101111",
    7: "0111011",
    8: "0110111",
    9: "0001011",
}

G_CODES: Dict[int, str] = {
    0: "0100111",
    1: "0110011",
    2: "0011011",
    3: "0100001",
    4: "0011101",
    5: "0111001",
    6: "0000101",
    7: "0010001",
    8: "0001001",
    9: "0010111",
}

R_CODES: Dict[int, str] = {
    0: "1110010",
    1: "1100110",
    2: "1101100",
    3: "1000010",
    4: "1011100",
    5: "1001110",
    6: "1010000",
    7: "1000100",
    8: "1001000",
    9: "1110100",
}

# First digit determines the L/G parity pattern of the 6 left-hand digits
FIRST_DIGIT_PARITY: Dict[int, str] = {
    0: "LLLLLL",
    1: "LLGLGG",
    2: "LLGGLG",
    3: "LLGGGL",
    4: "LGLLGG",
    5: "LGGLLG",
    6: "LGGGLL",
    7: "LGLGLG",
    8: "LGLGGL",
    9: "LGGLGL",
}

PARITY_TO_FIRST_DIGIT: Dict[str, int] = {v: k for k, v in FIRST_DIGIT_PARITY.items()}

# Reverse lookups
L_LOOKUP: Dict[str, int] = {v: k for k, v in L_CODES.items()}
G_LOOKUP: Dict[str, int] = {v: k for k, v in G_CODES.items()}
R_LOOKUP: Dict[str, int] = {v: k for k, v in R_CODES.items()}


def bits_to_rle(bits: str) -> Tuple[int, ...]:
    """Convert a binary string into run-length tuple."""
    runs = []
    cur = bits[0]
    count = 0
    for b in bits:
        if b == cur:
            count += 1
        else:
            runs.append(count)
            cur = b
            count = 1
    runs.append(count)
    return tuple(runs)


L_RLE_LOOKUP: Dict[Tuple[int, ...], int] = {bits_to_rle(v): k for k, v in L_CODES.items()}
G_RLE_LOOKUP: Dict[Tuple[int, ...], int] = {bits_to_rle(v): k for k, v in G_CODES.items()}
R_RLE_LOOKUP: Dict[Tuple[int, ...], int] = {bits_to_rle(v): k for k, v in R_CODES.items()}


# =============================================================================
# Precomputed Bipolar Template Matrices {-1.0, +1.0} & Fast 7-bit Integer LUTs
# =============================================================================
def _build_bipolar_mat(code_dict: Dict[int, str]) -> np.ndarray:
    mat = np.empty((10, 7), dtype=np.float32)
    for d in range(10):
        mat[d] = [1.0 if ch == "1" else -1.0 for ch in code_dict[d]]
    return mat


L_MAT: np.ndarray = _build_bipolar_mat(L_CODES)
G_MAT: np.ndarray = _build_bipolar_mat(G_CODES)
R_MAT: np.ndarray = _build_bipolar_mat(R_CODES)
BIT_WEIGHTS_7: np.ndarray = np.array([64, 32, 16, 8, 4, 2, 1], dtype=np.int32)

# 128-entry LUTs indexed by 7-bit integer: (digit, hamming_dist) or None
L_LUT: List[Optional[Tuple[int, int]]] = [None] * 128
G_LUT: List[Optional[Tuple[int, int]]] = [None] * 128
R_LUT: List[Optional[Tuple[int, int]]] = [None] * 128
# Combined LG LUT for max_hamming <= 1: (digit, parity_char, hamming_dist)
LG_LUT_H0: List[Optional[Tuple[int, str, int]]] = [None] * 128
LG_LUT_H1: List[Optional[Tuple[int, str, int]]] = [None] * 128
R_LUT_H0: List[Optional[Tuple[int, str, int]]] = [None] * 128
R_LUT_H1: List[Optional[Tuple[int, str, int]]] = [None] * 128


def _init_luts() -> None:
    l_ints = {int(v, 2): k for k, v in L_CODES.items()}
    g_ints = {int(v, 2): k for k, v in G_CODES.items()}
    r_ints = {int(v, 2): k for k, v in R_CODES.items()}

    for x in range(128):
        # Single-table LUTs (best within hamming <= 2)
        for tbl, lut in ((l_ints, L_LUT), (g_ints, G_LUT), (r_ints, R_LUT)):
            if x in tbl:
                lut[x] = (tbl[x], 0)
            else:
                best_d, best_h = -1, 99
                for pat, dig in tbl.items():
                    h = (x ^ pat).bit_count()
                    if h < best_h:
                        best_h, best_d = h, dig
                if best_h <= 2:
                    lut[x] = (best_d, best_h)

        # Exact H0
        if x in l_ints:
            LG_LUT_H0[x] = (l_ints[x], "L", 0)
        elif x in g_ints:
            LG_LUT_H0[x] = (g_ints[x], "G", 0)
        if x in r_ints:
            R_LUT_H0[x] = (r_ints[x], "R", 0)

        # Hamming <= 1
        if LG_LUT_H0[x] is not None:
            LG_LUT_H1[x] = LG_LUT_H0[x]
        else:
            best = None
            best_h = 99
            for label, tbl in (("L", l_ints), ("G", g_ints)):
                for pat, dig in tbl.items():
                    h = (x ^ pat).bit_count()
                    if h < best_h:
                        best_h = h
                        best = (dig, label, h)
            if best_h <= 1:
                LG_LUT_H1[x] = best

        if R_LUT_H0[x] is not None:
            R_LUT_H1[x] = R_LUT_H0[x]
        else:
            best_r = None
            best_rh = 99
            for pat, dig in r_ints.items():
                h = (x ^ pat).bit_count()
                if h < best_rh:
                    best_rh = h
                    best_r = (dig, "R", h)
            if best_rh <= 1:
                R_LUT_H1[x] = best_r


_init_luts()


def compute_ean13_checksum(digits12: str) -> int:
    """
    Compute Modulo-10 Check Digit for the first 12 digits of an EAN-13 barcode.
    Odd positions (0-indexed even: 0,2,4,6,8,10) have weight 1.
    Even positions (0-indexed odd: 1,3,5,7,9,11) have weight 3.
    """
    assert len(digits12) == 12 and digits12.isdigit(), "Requires 12 numeric digits"
    total = 0
    for idx, ch in enumerate(digits12):
        weight = 1 if (idx % 2 == 0) else 3
        total += int(ch) * weight
    return (10 - (total % 10)) % 10


def verify_ean13_checksum(code13: str) -> Dict[str, object]:
    """Verify 13-digit EAN code and return full calculation breakdown for UI/Reporting."""
    if len(code13) != 13 or not code13.isdigit():
        return {"valid": False, "reason": "Not 13 digits"}
    digits12 = code13[:12]
    actual_check = int(code13[12])
    odd_sum = sum(int(digits12[i]) for i in range(0, 12, 2))
    even_sum = sum(int(digits12[i]) for i in range(1, 12, 2))
    weighted_sum = odd_sum + 3 * even_sum
    expected_check = (10 - (weighted_sum % 10)) % 10
    return {
        "valid": actual_check == expected_check,
        "odd_sum": odd_sum,
        "even_sum": even_sum,
        "weighted_sum": weighted_sum,
        "expected_check": expected_check,
        "actual_check": actual_check,
    }


def encode_ean13_bits(code13: str) -> str:
    """
    Encode a 13-digit EAN-13 string into its 95-module binary string ('1' = black bar, '0' = white space).
    """
    if len(code13) == 12:
        code13 = code13 + str(compute_ean13_checksum(code13))
    assert len(code13) == 13 and code13.isdigit(), "Invalid EAN-13 code"

    first_digit = int(code13[0])
    parity_pattern = FIRST_DIGIT_PARITY[first_digit]
    left_digits = [int(c) for c in code13[1:7]]
    right_digits = [int(c) for c in code13[7:13]]

    bits = ["101"]  # Start guard
    for d, p in zip(left_digits, parity_pattern):
        bits.append(L_CODES[d] if p == "L" else G_CODES[d])
    bits.append("01010")  # Center guard
    for d in right_digits:
        bits.append(R_CODES[d])
    bits.append("101")  # End guard

    full_bits = "".join(bits)
    assert len(full_bits) == 95
    return full_bits


def _match_7bit_code(
    bits7: str, allowed_tables: List[Tuple[str, Dict[str, int]]], max_hamming: int = 1
) -> Tuple[Optional[int], Optional[str], int]:
    """Match a 7-bit string against allowed lookup tables."""
    for label, table in allowed_tables:
        if bits7 in table:
            return table[bits7], label, 0
    if max_hamming <= 0:
        return None, None, 999

    best_digit = None
    best_label = None
    best_dist = 999
    for label, table in allowed_tables:
        for pattern, digit in table.items():
            dist = sum(1 for a, b in zip(bits7, pattern) if a != b)
            if dist < best_dist:
                best_dist = dist
                best_digit = digit
                best_label = label

    if best_dist <= max_hamming:
        return best_digit, best_label, best_dist
    return None, None, best_dist


def _format_code_result(
    code13: str,
    parity_str: str,
    start_guard: str,
    center_guard: str,
    end_guard: str,
    guards_ok: bool,
    left_details: List[Dict[str, Any]],
    right_details: List[Dict[str, Any]],
    bits95: str,
    checksum_info: Dict[str, object],
    require_guards: bool = True,
    recovery_mode: str = "standard",
    recovered_positions: Optional[List[int]] = None,
) -> Dict[str, Any]:
    is_upca = code13.startswith("0")
    return {
        "success": bool(checksum_info["valid"]) and (guards_ok if require_guards else True),
        "code": code13,
        "symbology": "UPC-A (EAN-13)" if is_upca else "EAN-13",
        "is_upca": is_upca,
        "upca_code": code13[1:] if is_upca else None,
        "first_digit": int(code13[0]),
        "parity_pattern": parity_str,
        "start_guard": start_guard,
        "center_guard": center_guard,
        "end_guard": end_guard,
        "guards_ok": guards_ok,
        "left_details": left_details,
        "right_details": right_details,
        "checksum": checksum_info,
        "bits95": bits95,
        "recovery_mode": recovery_mode,
        "recovered_positions": recovered_positions or [],
    }


def decode_95_bits_fast(
    bits_arr: np.ndarray, max_hamming: int = 1, require_guards: bool = True
) -> Dict[str, Any]:
    """
    Ultra-fast LUT-based decoder operating directly on a length-95 uint8/bool numpy array.
    """
    if len(bits_arr) != 95:
        return {"success": False, "error": f"Expected 95 modules, got {len(bits_arr)}"}

    sg_err = int(bits_arr[0] != 1) + int(bits_arr[1] != 0) + int(bits_arr[2] != 1)
    cg_err = (
        int(bits_arr[45] != 0)
        + int(bits_arr[46] != 1)
        + int(bits_arr[47] != 0)
        + int(bits_arr[48] != 1)
        + int(bits_arr[49] != 0)
    )
    eg_err = int(bits_arr[92] != 1) + int(bits_arr[93] != 0) + int(bits_arr[94] != 1)
    guards_ok = (sg_err <= 1) and (cg_err <= 1) and (eg_err <= 1)
    if require_guards and not guards_ok:
        return {"success": False, "error": "Guard pattern mismatch", "guards_ok": False}

    # Pack 12 7-bit chunks into integers [0..127] in vectorized form
    left_chunks = bits_arr[3:45].reshape(6, 7) @ BIT_WEIGHTS_7
    right_chunks = bits_arr[50:92].reshape(6, 7) @ BIT_WEIGHTS_7

    lg_lut = LG_LUT_H0 if max_hamming == 0 else LG_LUT_H1
    r_lut = R_LUT_H0 if max_hamming == 0 else R_LUT_H1

    left_digits: List[str] = []
    parity_chars: List[str] = []
    left_ints: List[int] = []
    left_hams: List[int] = []

    for i in range(6):
        m = lg_lut[int(left_chunks[i])]
        if m is None:
            return {"success": False, "error": f"Left digit {i+1} unintelligible", "guards_ok": guards_ok}
        dig, par, dist = m
        left_digits.append(str(dig))
        parity_chars.append(par)
        left_ints.append(dig)
        left_hams.append(dist)

    parity_str = "".join(parity_chars)
    if parity_str not in PARITY_TO_FIRST_DIGIT:
        return {"success": False, "error": f"Invalid left parity pattern: {parity_str}", "guards_ok": guards_ok}
    first_digit = str(PARITY_TO_FIRST_DIGIT[parity_str])

    right_digits: List[str] = []
    right_ints: List[int] = []
    right_hams: List[int] = []
    for i in range(6):
        m = r_lut[int(right_chunks[i])]
        if m is None:
            return {"success": False, "error": f"Right digit {i+1} unintelligible", "guards_ok": guards_ok}
        dig, _, dist = m
        right_digits.append(str(dig))
        right_ints.append(dig)
        right_hams.append(dist)

    code13 = first_digit + "".join(left_digits) + "".join(right_digits)
    checksum_info = verify_ean13_checksum(code13)
    if not checksum_info["valid"]:
        bits95 = "".join("1" if b else "0" for b in bits_arr.tolist())
        return {
            "success": False,
            "code": code13,
            "error": "Checksum failed",
            "guards_ok": guards_ok,
            "checksum": checksum_info,
            "bits95": bits95,
        }

    # Build full diagnostic dictionary only when checksum passes
    bits95 = "".join("1" if b else "0" for b in bits_arr.tolist())
    left_details = [
        {
            "pos": i + 1,
            "bits": bits95[3 + i * 7 : 3 + (i + 1) * 7],
            "digit": left_ints[i],
            "type": parity_chars[i],
            "hamming": left_hams[i],
        }
        for i in range(6)
    ]
    right_details = [
        {
            "pos": i + 7,
            "bits": bits95[50 + i * 7 : 50 + (i + 1) * 7],
            "digit": right_ints[i],
            "type": "R",
            "hamming": right_hams[i],
        }
        for i in range(6)
    ]
    res_dict = _format_code_result(
        code13=code13,
        parity_str=parity_str,
        start_guard=bits95[0:3],
        center_guard=bits95[45:50],
        end_guard=bits95[92:95],
        guards_ok=guards_ok,
        left_details=left_details,
        right_details=right_details,
        bits95=bits95,
        checksum_info=checksum_info,
        require_guards=require_guards,
        recovery_mode="standard",
    )
    res_dict["total_hamming"] = sum(left_hams) + sum(right_hams)
    return res_dict


def decode_95_modules(
    bits95: str, max_hamming: int = 1, require_guards: bool = True
) -> Dict[str, object]:
    """
    Decode a 95-character binary string ('1' and '0') into an EAN-13 result dictionary.
    Fixes guard verification: requires valid guards when require_guards=True.
    """
    if len(bits95) != 95:
        return {"success": False, "error": f"Expected 95 modules, got {len(bits95)}"}
    if max_hamming <= 1:
        arr = np.fromiter((1 if c == "1" else 0 for c in bits95), dtype=np.uint8, count=95)
        return decode_95_bits_fast(arr, max_hamming=max_hamming, require_guards=require_guards)

    start_guard = bits95[0:3]
    center_guard = bits95[45:50]
    end_guard = bits95[92:95]
    guards_ok = (
        sum(1 for a, b in zip(start_guard, "101") if a != b) <= 1
        and sum(1 for a, b in zip(center_guard, "01010") if a != b) <= 1
        and sum(1 for a, b in zip(end_guard, "101") if a != b) <= 1
    )
    if require_guards and not guards_ok:
        return {"success": False, "error": "Guard pattern mismatch", "guards_ok": False}

    left_details, parity_chars, left_digits = [], [], []
    for i in range(6):
        chunk = bits95[3 + i * 7 : 3 + (i + 1) * 7]
        digit, parity, dist = _match_7bit_code(
            chunk, [("L", L_LOOKUP), ("G", G_LOOKUP)], max_hamming=max_hamming
        )
        if digit is None:
            return {"success": False, "error": f"Left digit {i+1} unintelligible ({chunk})", "guards_ok": guards_ok}
        left_digits.append(str(digit))
        parity_chars.append(parity)
        left_details.append({"pos": i + 1, "bits": chunk, "digit": digit, "type": parity, "hamming": dist})

    parity_str = "".join(parity_chars)
    if parity_str not in PARITY_TO_FIRST_DIGIT:
        return {"success": False, "error": f"Invalid left parity pattern: {parity_str}", "guards_ok": guards_ok}
    first_digit = str(PARITY_TO_FIRST_DIGIT[parity_str])

    right_details, right_digits = [], []
    for i in range(6):
        chunk = bits95[50 + i * 7 : 50 + (i + 1) * 7]
        digit, r_type, dist = _match_7bit_code(chunk, [("R", R_LOOKUP)], max_hamming=max_hamming)
        if digit is None:
            return {"success": False, "error": f"Right digit {i+1} unintelligible ({chunk})", "guards_ok": guards_ok}
        right_digits.append(str(digit))
        right_details.append({"pos": i + 7, "bits": chunk, "digit": digit, "type": r_type, "hamming": dist})

    code13 = first_digit + "".join(left_digits) + "".join(right_digits)
    checksum_info = verify_ean13_checksum(code13)
    return _format_code_result(
        code13=code13,
        parity_str=parity_str,
        start_guard=start_guard,
        center_guard=center_guard,
        end_guard=end_guard,
        guards_ok=guards_ok,
        left_details=left_details,
        right_details=right_details,
        bits95=bits95,
        checksum_info=checksum_info,
        require_guards=require_guards,
        recovery_mode="standard",
    )


# =============================================================================
# Tier 3: Soft-Bit Decoding & Modulo-10 Algebraic Erasure Recovery
# =============================================================================
def _solve_missing_digit_mod10(known_digits13: List[Optional[int]], missing_idx13: int) -> int:
    """
    Solve uniquely for a single missing digit in a 13-digit EAN-13 array [0..12]
    using the Modulo-10 checksum equation:
      sum_{i=0..11} w_i * d_i + d_12 == 0 (mod 10), where w_i = 1 (even i) or 3 (odd i).
    Since gcd(1, 10) = 1 and gcd(3, 10) = 1 (3^-1 == 7 mod 10), every single erasure
    has an exact, unique algebraic solution!
    """
    partial_sum = 0
    for i in range(12):
        if i == missing_idx13:
            continue
        w = 1 if (i % 2 == 0) else 3
        partial_sum += w * int(known_digits13[i])  # type: ignore[arg-type]

    if missing_idx13 == 12:
        return (10 - (partial_sum % 10)) % 10

    check_d = int(known_digits13[12])  # type: ignore[arg-type]
    rem = (10 - ((partial_sum + check_d) % 10)) % 10
    w_miss = 1 if (missing_idx13 % 2 == 0) else 3
    if w_miss == 1:
        return rem
    # 3 * d == rem (mod 10)  <=>  d == 7 * rem (mod 10)
    return (7 * rem) % 10


def _score_digit_candidates(soft_chunk: np.ndarray, bin_chunk: np.ndarray) -> Dict[str, Any]:
    """Score one 7-module chunk against L/G (or R) templates using soft correlation & Hamming."""
    # Soft correlation in [-7, +7]
    corr_l = L_MAT @ soft_chunk
    corr_g = G_MAT @ soft_chunk
    corr_r = R_MAT @ soft_chunk

    b_bipolar = np.where(bin_chunk > 0, 1.0, -1.0).astype(np.float32)
    ham_l = np.round((7.0 - (L_MAT @ b_bipolar)) * 0.5).astype(np.int32)
    ham_g = np.round((7.0 - (G_MAT @ b_bipolar)) * 0.5).astype(np.int32)
    ham_r = np.round((7.0 - (R_MAT @ b_bipolar)) * 0.5).astype(np.int32)

    return {
        "corr_l": corr_l,
        "corr_g": corr_g,
        "corr_r": corr_r,
        "ham_l": ham_l,
        "ham_g": ham_g,
        "ham_r": ham_r,
    }


def decode_95_soft_with_recovery(
    soft95: np.ndarray,
    max_hamming: int = 1,
    allow_erasure: bool = True,
) -> Dict[str, Any]:
    """
    Decode a 95-module continuous soft signal (float32 in [-1.0, +1.0], +1 = black bar, -1 = white space).
    1. Fast Path: Standard exact + Hamming<=max_hamming LUT decoding (requiring guards).
    2. Tier 3A: Single-Digit Algebraic Modulo-10 Erasure Recovery (1-3 missing bars in 1 digit).
    3. Tier 3B: Two-Digit Soft-Constrained Erasure Search (2-4 missing bars crossing 2 digits).
    """
    if len(soft95) != 95:
        return {"success": False, "error": f"Expected 95 modules, got {len(soft95)}"}

    soft95 = np.clip(np.asarray(soft95, dtype=np.float32), -1.0, 1.0)
    bits_arr = (soft95 > 0.0).astype(np.uint8)

    # Fast Path 1: Hamming 0 then Hamming <= max_hamming
    res0 = decode_95_bits_fast(bits_arr, max_hamming=0, require_guards=True)
    if res0.get("success"):
        return res0
    if max_hamming >= 1:
        res1 = decode_95_bits_fast(bits_arr, max_hamming=1, require_guards=True)
        if res1.get("success"):
            return res1

    if not allow_erasure:
        return res0 if res0.get("code") else {"success": False, "error": "Standard decode failed"}

    # Check Guard Consistency for Recovery:
    # At least 2 of 3 guards must be intact (<=1 total error across best 2 guards,
    # and at least 1 guard completely error-free).
    sg_err = int(bits_arr[0] != 1) + int(bits_arr[1] != 0) + int(bits_arr[2] != 1)
    cg_err = (
        int(bits_arr[45] != 0)
        + int(bits_arr[46] != 1)
        + int(bits_arr[47] != 0)
        + int(bits_arr[48] != 1)
        + int(bits_arr[49] != 0)
    )
    eg_err = int(bits_arr[92] != 1) + int(bits_arr[93] != 0) + int(bits_arr[94] != 1)
    guard_errs_sorted = sorted([sg_err, cg_err, eg_err])
    if guard_errs_sorted[0] > 0 or (guard_errs_sorted[0] + guard_errs_sorted[1]) > 1:
        return {"success": False, "error": "Insufficient intact guards for erasure recovery", "guards_ok": False}

    # Score all 12 encoded positions [0..5 = left, 6..11 = right]
    pos_info: List[Dict[str, Any]] = []
    for i in range(6):
        sc = soft95[3 + i * 7 : 3 + (i + 1) * 7]
        bc = bits_arr[3 + i * 7 : 3 + (i + 1) * 7]
        scores = _score_digit_candidates(sc, bc)
        dl = int(np.argmax(scores["corr_l"]))
        dg = int(np.argmax(scores["corr_g"]))
        if scores["corr_l"][dl] >= scores["corr_g"][dg]:
            best_d, best_p = dl, "L"
            best_c = float(scores["corr_l"][dl])
            best_h = int(scores["ham_l"][dl])
        else:
            best_d, best_p = dg, "G"
            best_c = float(scores["corr_g"][dg])
            best_h = int(scores["ham_g"][dg])
        pos_info.append({
            "slot": i,
            "side": "left",
            "best_digit": best_d,
            "best_parity": best_p,
            "best_corr": best_c,
            "best_ham": best_h,
            "scores": scores,
        })

    for i in range(6):
        sc = soft95[50 + i * 7 : 50 + (i + 1) * 7]
        bc = bits_arr[50 + i * 7 : 50 + (i + 1) * 7]
        scores = _score_digit_candidates(sc, bc)
        dr = int(np.argmax(scores["corr_r"]))
        pos_info.append({
            "slot": 6 + i,
            "side": "right",
            "best_digit": dr,
            "best_parity": "R",
            "best_corr": float(scores["corr_r"][dr]),
            "best_ham": int(scores["ham_r"][dr]),
            "scores": scores,
        })

    # Rank slots from weakest (most damaged) to strongest
    ranked_weak = sorted(range(12), key=lambda idx: (pos_info[idx]["best_corr"], -pos_info[idx]["best_ham"]))
    bits95 = "".join("1" if b else "0" for b in bits_arr.tolist())
    guards_ok_flag = (sg_err <= 1) and (cg_err <= 1) and (eg_err <= 1)

    # -------------------------------------------------------------------------
    # TIER 3A: Single-Digit Algebraic Modulo-10 Erasure Recovery
    # -------------------------------------------------------------------------
    miss_slot = ranked_weak[0]
    for _once in (0,):
        others = [j for j in range(12) if j != miss_slot]
        other_hams = [pos_info[j]["best_ham"] for j in others]
        other_corrs = [pos_info[j]["best_corr"] for j in others]
        if max(other_hams) > 0 or sum(other_hams) > 0 or float(np.mean(other_corrs)) < 3.4:
            continue

        candidates_1: List[Tuple[float, str, str, int, str]] = []
        if miss_slot >= 6:
            par_str = "".join(pos_info[j]["best_parity"] for j in range(6))
            if par_str in PARITY_TO_FIRST_DIGIT:
                d0 = PARITY_TO_FIRST_DIGIT[par_str]
                digits13: List[Optional[int]] = [d0] + [pos_info[j]["best_digit"] for j in range(12)]
                digits13[miss_slot + 1] = None
                solved_d = _solve_missing_digit_mod10(digits13, miss_slot + 1)
                digits13[miss_slot + 1] = solved_d
                code13 = "".join(str(x) for x in digits13)
                corr_val = float(pos_info[miss_slot]["scores"]["corr_r"][solved_d])
                candidates_1.append((corr_val, code13, par_str, solved_d, "R"))
        else:
            for d0, pat in FIRST_DIGIT_PARITY.items():
                valid_pat = True
                left_d_list: List[Optional[int]] = []
                pat_score = 0.0
                for j in range(6):
                    if j == miss_slot:
                        left_d_list.append(None)
                        continue
                    req_p = pat[j]
                    # Intact digits must strictly preserve their decoded parity (no L<->G flipping!)
                    if req_p != pos_info[j]["best_parity"]:
                        valid_pat = False
                        break
                    sc_j = pos_info[j]["scores"]
                    dig_j = pos_info[j]["best_digit"]
                    pat_score += pos_info[j]["best_corr"]
                    left_d_list.append(dig_j)
                if not valid_pat:
                    continue

                digits13 = [d0] + left_d_list + [pos_info[j]["best_digit"] for j in range(6, 12)]
                solved_d = _solve_missing_digit_mod10(digits13, miss_slot + 1)
                digits13[miss_slot + 1] = solved_d
                code13 = "".join(str(x) for x in digits13)
                req_p_miss = pat[miss_slot]
                miss_corr = float(
                    pos_info[miss_slot]["scores"]["corr_l" if req_p_miss == "L" else "corr_g"][solved_d]
                )
                candidates_1.append((pat_score + miss_corr, code13, pat, solved_d, req_p_miss))

        if candidates_1:
            candidates_1.sort(key=lambda x: x[0], reverse=True)
            best_score, code13, par_str, solved_d, solved_p = candidates_1[0]
            # Physical tear consistency check:
            # If the damaged chunk is a white tear (mostly white, mean < -0.15) yet still shows
            # an intact ink bar (soft > 0.35), the solved template MUST NOT predict white (-1) there!
            sc_miss = soft95[
                (3 + miss_slot * 7) if miss_slot < 6 else (50 + (miss_slot - 6) * 7) :
                (3 + (miss_slot + 1) * 7) if miss_slot < 6 else (50 + (miss_slot - 5) * 7)
            ]
            if solved_p == "L":
                templ_miss = L_MAT[solved_d]
            elif solved_p == "G":
                templ_miss = G_MAT[solved_d]
            else:
                templ_miss = R_MAT[solved_d]
            white_tear_contradiction = (
                float(np.mean(sc_miss)) < -0.10
                and bool(np.any((sc_miss > 0.0) & (templ_miss < 0.0)))
            )
            # Verify clear margin if multiple parity candidates existed and no physical contradiction
            if not white_tear_contradiction and (
                len(candidates_1) == 1 or (best_score - candidates_1[1][0]) >= 0.8
            ):
                chk = verify_ean13_checksum(code13)
                if chk["valid"]:
                    left_details = [
                        {
                            "pos": i + 1,
                            "bits": bits95[3 + i * 7 : 3 + (i + 1) * 7],
                            "digit": int(code13[i + 1]),
                            "type": par_str[i],
                            "hamming": pos_info[i]["best_ham"] if i != miss_slot else -1,
                            "recovered": (i == miss_slot),
                        }
                        for i in range(6)
                    ]
                    right_details = [
                        {
                            "pos": i + 7,
                            "bits": bits95[50 + i * 7 : 50 + (i + 1) * 7],
                            "digit": int(code13[i + 7]),
                            "type": "R",
                            "hamming": pos_info[6 + i]["best_ham"] if (6 + i) != miss_slot else -1,
                            "recovered": ((6 + i) == miss_slot),
                        }
                        for i in range(6)
                    ]
                    return _format_code_result(
                        code13=code13,
                        parity_str=par_str,
                        start_guard=bits95[0:3],
                        center_guard=bits95[45:50],
                        end_guard=bits95[92:95],
                        guards_ok=guards_ok_flag,
                        left_details=left_details,
                        right_details=right_details,
                        bits95=bits95,
                        checksum_info=chk,
                        require_guards=False,
                        recovery_mode="erasure_1digit",
                        recovered_positions=[miss_slot + 1],
                    )

    # -------------------------------------------------------------------------
    # TIER 3B: Two-Digit Soft-Constrained Erasure Recovery (2-4 missing bars)
    # -------------------------------------------------------------------------
    k1, k2 = ranked_weak[0], ranked_weak[1]
    if k1 > k2:
        k1, k2 = k2, k1
    others2 = [j for j in range(12) if j not in (k1, k2)]
    other2_hams = [pos_info[j]["best_ham"] for j in others2]
    other2_corrs = [pos_info[j]["best_corr"] for j in others2]

    # Strict gate: adjacent digits only, all 10 intact digits exact (0-Hamming),
    # high correlation, and >= 2 completely error-free guards.
    if (
        k2 == k1 + 1
        and sum(other2_hams) == 0
        and float(np.mean(other2_corrs)) >= 3.8
        and guard_errs_sorted[0] == 0
        and guard_errs_sorted[1] == 0
    ):
        candidates_2: List[Tuple[float, str, str]] = []
        for d0, pat in FIRST_DIGIT_PARITY.items():
            # Verify intact left digits match `pat`
            ok_left = True
            fixed_digits = [d0]
            base_score = 0.0
            for j in range(6):
                if j in (k1, k2):
                    fixed_digits.append(-1)
                    continue
                req_p = pat[j]
                if req_p != pos_info[j]["best_parity"]:
                    ok_left = False
                    break
                fixed_digits.append(pos_info[j]["best_digit"])
                base_score += pos_info[j]["best_corr"]
            if not ok_left:
                continue

            for j in range(6, 12):
                if j in (k1, k2):
                    fixed_digits.append(-1)
                else:
                    fixed_digits.append(pos_info[j]["best_digit"])
                    base_score += pos_info[j]["best_corr"]

            # Top-3 soft candidates for k1 and k2
            def top3_for(slot: int) -> List[Tuple[int, float]]:
                sc_s = pos_info[slot]["scores"]
                if slot < 6:
                    arr = sc_s["corr_l" if pat[slot] == "L" else "corr_g"]
                else:
                    arr = sc_s["corr_r"]
                top_idx = np.argsort(arr)[::-1][:3]
                return [(int(idx), float(arr[idx])) for idx in top_idx]

            cands_k1 = top3_for(k1)
            cands_k2 = top3_for(k2)
            for d1, s1 in cands_k1:
                for d2, s2 in cands_k2:
                    trial = list(fixed_digits)
                    trial[k1 + 1] = d1
                    trial[k2 + 1] = d2
                    code13 = "".join(str(x) for x in trial)
                    if verify_ean13_checksum(code13)["valid"]:
                        candidates_2.append((base_score + s1 + s2, code13, pat))

        if candidates_2:
            candidates_2.sort(key=lambda x: x[0], reverse=True)
            # Deduplicate by code13 keeping best score
            seen_codes: Dict[str, Tuple[float, str]] = {}
            for sc_val, c13, pstr in candidates_2:
                if c13 not in seen_codes:
                    seen_codes[c13] = (sc_val, pstr)
            unique_cands = sorted([(v[0], k, v[1]) for k, v in seen_codes.items()], reverse=True)
            best_sc, best_c13, best_pat = unique_cands[0]
            margin_ok = len(unique_cands) == 1 or (best_sc - unique_cands[1][0]) >= 1.2
            if margin_ok:
                chk = verify_ean13_checksum(best_c13)
                left_details = [
                    {
                        "pos": i + 1,
                        "bits": bits95[3 + i * 7 : 3 + (i + 1) * 7],
                        "digit": int(best_c13[i + 1]),
                        "type": best_pat[i],
                        "hamming": pos_info[i]["best_ham"] if i not in (k1, k2) else -1,
                        "recovered": (i in (k1, k2)),
                    }
                    for i in range(6)
                ]
                right_details = [
                    {
                        "pos": i + 7,
                        "bits": bits95[50 + i * 7 : 50 + (i + 1) * 7],
                        "digit": int(best_c13[i + 7]),
                        "type": "R",
                        "hamming": pos_info[6 + i]["best_ham"] if (6 + i) not in (k1, k2) else -1,
                        "recovered": ((6 + i) in (k1, k2)),
                    }
                    for i in range(6)
                ]
                return _format_code_result(
                    code13=best_c13,
                    parity_str=best_pat,
                    start_guard=bits95[0:3],
                    center_guard=bits95[45:50],
                    end_guard=bits95[92:95],
                    guards_ok=guards_ok_flag,
                    left_details=left_details,
                    right_details=right_details,
                    bits95=bits95,
                    checksum_info=chk,
                    require_guards=False,
                    recovery_mode="erasure_2digit",
                    recovered_positions=[k1 + 1, k2 + 1],
                )

    return {"success": False, "error": "Could not decode or recover EAN-13 pattern", "guards_ok": guards_ok_flag}
