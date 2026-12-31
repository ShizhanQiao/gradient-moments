#!/usr/bin/env python3
"""
Unified Layer 4 (OKLab Dominant Color + Global Optimal Assignment + 2-Opt Smoothness)
& Step 5 (On-Demand Original Fetch + Full-Res Privacy QA + Smart 1:1 Crop + HD Moments Tiles + review.html)
for gradient-moments skill.
"""
import argparse
import asyncio
import html
import json
import math
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

RE_ID = re.compile(r"(?<![0-9])[1-9][0-9]{5}(19|20)[0-9]{2}(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])[0-9]{3}[0-9Xx](?![0-9])")
RE_PHONE = re.compile(r"(?<![0-9])1[3-9][0-9]{9}(?![0-9])")
RE_BANK = re.compile(r"(?<![0-9])(62|4[0-9]|5[1-5])[0-9]{14,17}(?![0-9])")
RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RE_PLATE = re.compile(r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][·•\-\s]?[A-HJ-NP-Z0-9]{5,6}")
RE_CODE = re.compile(r"(验证码|动态码|校验码|取件码|密码)[:：\s]*[0-9A-Za-z]{4,8}")
PRIVACY_KEYWORDS = [
    "身份证", "公民身份", "银行卡", "收款码", "向商家付款", "微信支付", "支付宝",
    "发票", "纳税人识别号", "订单编号", "运单号", "快递单号", "收货人", "电子回单",
    "交易单号", "账单详情", "合同", "甲方", "乙方", "保密", "工资", "登机牌",
    "微信号", "扫一扫", "长按识别", "试穿请保留", "拆除不退不换",
]


def detect_privacy_flags(text: str, line_count: int):
    if not text:
        return []
    flags = set()
    if RE_ID.search(text): flags.add("id_card")
    if RE_PHONE.search(text): flags.add("phone")
    if RE_BANK.search(text): flags.add("bank_card")
    if RE_EMAIL.search(text): flags.add("email")
    if RE_PLATE.search(text): flags.add("license_plate")
    if RE_CODE.search(text): flags.add("verification_code")
    for kw in PRIVACY_KEYWORDS:
        if kw in text:
            flags.add(f"kw:{kw}")
    return sorted(flags)

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass


# ---------------- OKLab Color Science ----------------
def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)


def rgb_to_oklab(rgb: np.ndarray):
    lin = srgb_to_linear(rgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = np.cbrt(np.maximum(l, 0.0)), np.cbrt(np.maximum(m, 0.0)), np.cbrt(np.maximum(s, 0.0))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return L, a, b_


def oklab_to_rgb(L, a, b_):
    l_ = L + 0.3963377774 * a + 0.2158037573 * b_
    m_ = L - 0.1055613458 * a - 0.0638541728 * b_
    s_ = L - 0.0894841775 * a - 1.2914855480 * b_
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return linear_to_srgb(np.stack([r, g, b], axis=-1))


def oklab_to_hex(L: float, a: float, b: float) -> str:
    rgb = oklab_to_rgb(np.array([L]), np.array([a]), np.array([b]))[0]
    R, G, B = [int(round(float(v) * 255)) for v in rgb]
    return f"#{R:02x}{G:02x}{B:02x}"


_yy, _xx = np.mgrid[0:64, 0:64]
_SPATIAL_W = np.exp(-(((_xx - 31.5) / 26.0) ** 2 + ((_yy - 31.5) / 26.0) ** 2) * 0.5).astype(np.float32)


def extract_oklab_color(img_path: str) -> dict:
    im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
    w, h = im.size
    side = int(min(w, h) * 0.92)
    x0, y0 = (w - side) // 2, (h - side) // 2
    im = im.crop((x0, y0, x0 + side, y0 + side)).resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    L, a, b = rgb_to_oklab(arr)
    C = np.sqrt(a * a + b * b)
    H = np.degrees(np.arctan2(b, a)) % 360.0

    sw = _SPATIAL_W
    sw_sum = float(sw.sum())
    L_m, a_m, b_m = float((L * sw).sum() / sw_sum), float((a * sw).sum() / sw_sum), float((b * sw).sum() / sw_sum)
    cmask = (C > 0.032) & (L > 0.08) & (L < 0.96)
    if float((sw * cmask).sum() / sw_sum) >= 0.16:
        pw = sw * (C ** 1.3) * cmask
        bins = np.floor(H / 10.0).astype(np.int32) % 36
        hist = np.bincount(bins.ravel(), weights=pw.ravel(), minlength=36).astype(np.float64)
        hist_sm = 0.25 * np.roll(hist, -1) + 0.50 * hist + 0.25 * np.roll(hist, 1)
        peak_h = (int(np.argmax(hist_sm)) + 0.5) * 10.0
        dh = np.abs(((H - peak_h + 180.0) % 360.0) - 180.0)
        dmask = cmask & (dh <= 38.0)
        dw = sw * (C ** 1.15 + 0.02) * dmask
        dw_sum = float(dw.sum())
        if dw_sum > 1e-6:
            L_d, a_d, b_d = float((L * dw).sum() / dw_sum), float((a * dw).sum() / dw_sum), float((b * dw).sum() / dw_sum)
            alpha = min(0.75, max(0.30, float((sw * dmask).sum() / sw_sum) * 1.15))
            L_r = alpha * L_d + (1 - alpha) * L_m
            a_r = alpha * a_d + (1 - alpha) * a_m
            b_r = alpha * b_d + (1 - alpha) * b_m
        else:
            L_r, a_r, b_r = L_m, a_m, b_m
    else:
        L_r, a_r, b_r = L_m, a_m, b_m

    std_lab = math.sqrt(float((((L - L_r) ** 2 + (a - a_r) ** 2 + (b - b_r) ** 2) * sw).sum() / sw_sum))
    return {
        "ok_L": round(L_r, 5), "ok_a": round(a_r, 5), "ok_b": round(b_r, 5),
        "ok_C": round(math.hypot(a_r, b_r), 5),
        "ok_H": round(math.degrees(math.atan2(b_r, a_r)) % 360.0, 2),
        "purity": round(math.exp(-3.2 * std_lab), 4),
        "hex": oklab_to_hex(L_r, a_r, b_r),
    }


# ---------------- Gradient Target Map Builders ----------------
def build_gradient_maps(grid: int, pool_lab: np.ndarray, pool_C: np.ndarray, pool_H: np.ndarray):
    n = grid * grid
    denom = max(grid - 1, 1)
    vivid = pool_C > 0.045
    L_lo = float(np.percentile(pool_lab[:, 0], 14))
    L_hi = float(np.percentile(pool_lab[:, 0], 88))
    C_mid = float(np.percentile(pool_C[vivid], 65)) if vivid.sum() > 20 else 0.10

    def diag_stops(stops):
        st = np.array([x[0] for x in stops])
        slab = np.array([[L, C * math.cos(math.radians(H)), C * math.sin(math.radians(H))] for _, L, C, H in stops])
        out = np.zeros((n, 3), dtype=np.float64)
        for r in range(grid):
            for c in range(grid):
                t = (0.65 * r + 0.35 * c) / denom
                s = (c - r) / denom
                L_t = float(np.clip(np.interp(t, st, slab[:, 0]) + 0.055 * s, 0.34, 0.82))
                a_t = float(np.interp(t, st, slab[:, 1]))
                b_t = float(np.interp(t, st, slab[:, 2]))
                out[r * grid + c] = [L_t, a_t, b_t]
        return out

    b2r_stops = [
        (0.00, 0.48, 0.135, 250.0), (0.24, 0.63, 0.105, 232.0), (0.46, 0.70, 0.045, 200.0),
        (0.66, 0.72, 0.095,  76.0), (0.84, 0.63, 0.125,  48.0), (1.00, 0.54, 0.145,  26.0),
    ]
    r2b_stops = [(1.0 - t, L, C, H) for t, L, C, H in reversed(b2r_stops)]

    # Warm-to-cool horizontal spectrum
    w2c = np.zeros((n, 3), dtype=np.float64)
    for r in range(grid):
        v = r / denom
        for c in range(grid):
            u = c / denom
            h_deg = 28.0 + u * (268.0 - 28.0)
            dh = np.abs(((pool_H - h_deg + 180.0) % 360.0) - 180.0)
            near = pool_C[dh <= 35.0]
            lc = float(np.clip(np.percentile(near, 60) if len(near) >= 5 else 0.08, 0.04, 0.145))
            L_t = float(np.clip(L_hi - (L_hi - L_lo) * (0.10 + 0.78 * v) + 0.04 * math.cos(math.radians(h_deg - 90.0)), 0.28, 0.84))
            gscale = max(0.55, 1.0 - 1.5 * abs(L_t - 0.60) ** 2)
            w2c[r * grid + c] = [L_t, lc * gscale * math.cos(math.radians(h_deg)), lc * gscale * math.sin(math.radians(h_deg))]

    # 4-Corner Sunset-to-Ocean
    corners = [(0.56, 0.145, 32.0), (0.75, 0.130, 88.0), (0.55, 0.125, 145.0), (0.52, 0.140, 248.0)]
    clabs = []
    for tL, tC, tH in corners:
        dh = np.abs(((pool_H - tH + 180.0) % 360.0) - 180.0)
        sel = (dh <= 40.0) & (pool_C > 0.045)
        ideal = np.array([tL, tC * math.cos(math.radians(tH)), tC * math.sin(math.radians(tH))])
        clabs.append(0.35 * np.median(pool_lab[sel], axis=0) + 0.65 * ideal if sel.sum() >= 6 else ideal)
    tl, tr, bl, br = clabs
    s2o = np.zeros((n, 3), dtype=np.float64)
    for r in range(grid):
        v = r / denom
        for c in range(grid):
            u = c / denom
            s2o[r * grid + c] = (1 - u) * (1 - v) * tl + u * (1 - v) * tr + (1 - u) * v * bl + u * v * br

    # Adaptive Rainbow
    h_bins = np.floor(pool_H[vivid] / 10.0).astype(np.int32) % 36 if vivid.any() else np.array([0])
    h_hist = np.bincount(h_bins, weights=pool_C[vivid] if vivid.any() else np.array([1.0]), minlength=36).astype(np.float64)
    h_sm = 0.2 * np.roll(h_hist, -2) + 0.3 * np.roll(h_hist, -1) + 0.3 * h_hist + 0.2 * np.roll(h_hist, 1)
    start_h = ((int(np.argmin(h_sm)) + 0.5) * 10.0 + 25.0) % 360.0
    rb = np.zeros((n, 3), dtype=np.float64)
    for r in range(grid):
        for c in range(grid):
            t = (0.58 * r + 0.42 * c) / denom
            s = (0.42 * (denom - r) + 0.58 * c) / denom
            h_deg = (start_h + 305.0 * t) % 360.0
            dh = np.abs(((pool_H - h_deg + 180.0) % 360.0) - 180.0)
            near = pool_C[dh <= 35.0]
            lc = float(np.clip(np.percentile(near, 62) if len(near) >= 5 else C_mid * 0.7, 0.045, 0.155))
            L_t = float(np.clip(L_lo + (L_hi - L_lo) * (0.18 + 0.68 * s) + 0.06 * math.cos(math.radians(h_deg - 95.0)), 0.28, 0.84))
            gscale = max(0.55, 1.0 - 1.6 * abs(L_t - 0.62) ** 2)
            rb[r * grid + c] = [L_t, lc * gscale * math.cos(math.radians(h_deg)), lc * gscale * math.sin(math.radians(h_deg))]

    return {
        "blue-to-red": diag_stops(b2r_stops),
        "red-to-blue": diag_stops(r2b_stops),
        "warm-to-cool": w2c,
        "sunset-to-ocean": s2o,
        "rainbow": rb,
    }


def solve_grid(pool, pool_lab, pool_aes, pool_purity, pool_fav, emb_mat, targets, grid: int):
    n = grid * grid
    per_tile = grid // 3
    emb_sim = np.clip(emb_mat @ emb_mat.T, -1.0, 1.0)

    diff = pool_lab[:, None, :] - targets[None, :, :]
    color_dist = np.sqrt((0.80 * diff[..., 0]) ** 2 + (1.55 * diff[..., 1]) ** 2 + (1.55 * diff[..., 2]) ** 2)
    a_min, a_max = float(pool_aes.min()), float(pool_aes.max())
    a_norm = (pool_aes - a_min) / max(a_max - a_min, 1e-6)
    base_cost = color_dist + (0.085 * (1.0 - a_norm) + 0.040 * (1.0 - pool_purity) - 0.020 * pool_fav)[:, None]
    work_cost = base_cost.copy()

    dates = [p["datetime_str"][:10] for p in pool]
    times = [float(p["timestamp"]) for p in pool]
    max_per_day = max(2, n // 40)
    banned = set()

    for _ in range(25):
        row_ind, col_ind = linear_sum_assignment(work_cost)
        slot_to_idx = np.zeros(n, dtype=np.int32)
        for ri, cj in zip(row_ind, col_ind):
            slot_to_idx[cj] = ri

        to_ban = set()
        if len(pool) > n * 1.4:
            for u in range(n):
                iu = int(slot_to_idx[u])
                if iu in to_ban: continue
                for v in range(u + 1, n):
                    iv = int(slot_to_idx[v])
                    if iv in to_ban: continue
                    sim = float(emb_sim[iu, iv])
                    dt = abs(times[iu] - times[iv])
                    same_day = (dates[iu] == dates[iv])
                    if sim >= 0.86 or dt <= 1800.0 or (same_day and sim >= 0.76):
                        cu = float(base_cost[iu, u]) - 0.02 * a_norm[iu]
                        cv = float(base_cost[iv, v]) - 0.02 * a_norm[iv]
                        to_ban.add(iv if cu <= cv else iu)
            day_b = {}
            for u in range(n):
                iu = int(slot_to_idx[u])
                if iu in to_ban: continue
                day_b.setdefault(dates[iu], []).append((float(base_cost[iu, u]) - 0.02 * a_norm[iu], iu))
            for lst in day_b.values():
                if len(lst) > max_per_day:
                    lst.sort(key=lambda x: x[0])
                    for _, loser in lst[max_per_day:]:
                        to_ban.add(loser)
        if not to_ban or (len(pool) - len(banned) - len(to_ban) < n + 8):
            break
        for idx in to_ban:
            banned.add(idx)
            work_cost[idx, :] = 1e6

    # 2-opt neighbor smoothness refinement
    neighbors = [[] for _ in range(n)]
    for r in range(grid):
        for c in range(grid):
            u = r * grid + c
            for dr, dc, w in [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                              (-1, -1, 0.35), (-1, 1, 0.35), (1, -1, 0.35), (1, 1, 0.35)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid and 0 <= nc < grid:
                    cross = (r // per_tile != nr // per_tile) or (c // per_tile != nc // per_tile)
                    neighbors[u].append((nr * grid + nc, w * (1.15 if cross else 1.0)))

    def ldist(p1, p2):
        return math.sqrt((0.80 * (p1[0] - p2[0])) ** 2 + (1.55 * (p1[1] - p2[1])) ** 2 + (1.55 * (p1[2] - p2[2])) ** 2)

    def energy(slot, idx):
        p = pool_lab[idx]
        e = 0.65 * ldist(p, targets[slot])
        for nb, w in neighbors[slot]:
            e += w * ldist(p, pool_lab[slot_to_idx[nb]])
        return e

    improved, passes = True, 0
    while improved and passes < 25:
        improved = False
        passes += 1
        for u in range(n):
            for v in range(u + 1, n):
                iu, iv = slot_to_idx[u], slot_to_idx[v]
                b = energy(u, iu) + energy(v, iv)
                slot_to_idx[u], slot_to_idx[v] = iv, iu
                a = energy(u, iv) + energy(v, iu)
                if a + 1e-6 < b:
                    improved = True
                else:
                    slot_to_idx[u], slot_to_idx[v] = iu, iv

    edges = [ldist(pool_lab[slot_to_idx[u]], pool_lab[slot_to_idx[nb]]) for u in range(n) for nb, w in neighbors[u] if nb > u and w >= 1.0]
    t_err = float(np.mean([ldist(pool_lab[slot_to_idx[j]], targets[j]) for j in range(n)]))
    m_aes = float(np.mean(pool_aes[slot_to_idx]))
    score = float(np.mean(edges)) * 1.2 + t_err * 0.7 - m_aes * 0.12
    return slot_to_idx, base_cost, float(np.mean(edges)), t_err, m_aes, score


# ---------------- On-Demand Original Fetcher (iOS / Android / Folder) ----------------
def fetch_originals(photo_list, work_dir: Path) -> dict:
    orig_dir = work_dir / ".cache" / "originals_raw"
    orig_dir.mkdir(parents=True, exist_ok=True)
    res_map = {}

    ios_needed = []
    for p in photo_list:
        pk = p["pk"]
        stype = p.get("source_type", "folder")
        if stype == "folder" and p.get("local_path") and Path(p["local_path"]).exists():
            res_map[pk] = p["local_path"]
            continue
        stem = Path(p["filename"]).stem
        existing = list(orig_dir.glob(f"{pk}_{stem}.*"))
        if existing and existing[0].stat().st_size > 5000:
            res_map[pk] = str(existing[0])
            continue
        if stype == "android-adb" and p.get("remote_path"):
            outp = orig_dir / f"{pk}_{p['filename']}"
            r = subprocess.run(["adb", "pull", p["remote_path"], str(outp)], capture_output=True)
            res_map[pk] = str(outp) if (r.returncode == 0 and outp.exists()) else p["thumb_path"]
        elif stype == "ios-usb":
            ios_needed.append(p)
        else:
            res_map[pk] = p["thumb_path"]

    if ios_needed:
        async def _pull_ios():
            from pymobiledevice3.lockdown import create_using_usbmux
            from pymobiledevice3.services.afc import AfcService
            ld = await create_using_usbmux()
            afc = AfcService(ld)
            for p in ios_needed:
                pk, d, fn = p["pk"], p["directory"], p["filename"]
                stem = Path(fn).stem
                got = None
                for rp in [f"/PhotoData/Mutations/{d}/{stem}/Adjustments/FullSizeRender.jpg", f"/{d}/{fn}"]:
                    try:
                        data = await afc.get_file_contents(rp)
                        if data and len(data) > 5000:
                            outp = orig_dir / f"{pk}_{stem}{Path(rp).suffix or '.jpg'}"
                            outp.write_bytes(data)
                            got = str(outp)
                            break
                    except Exception:
                        continue
                res_map[pk] = got or p["thumb_path"]
        asyncio.run(_pull_ios())

    return res_map


# ---------------- Pure Cross-Platform Smart Crop & Render ----------------
_CASCADE = None
_CASCADE_INIT = False


def get_face_detector():
    global _CASCADE, _CASCADE_INIT
    if _CASCADE_INIT:
        return _CASCADE
    _CASCADE_INIT = True
    try:
        cls = getattr(cv2, "CascadeClassifier", None) or getattr(getattr(cv2, "objdetect", None), "CascadeClassifier", None)
        data_mod = getattr(cv2, "data", None)
        if cls and data_mod and hasattr(data_mod, "haarcascades"):
            xml_p = Path(data_mod.haarcascades) / "haarcascade_frontalface_default.xml"
            if xml_p.exists():
                det = cls(str(xml_p))
                if not det.empty():
                    _CASCADE = det
    except Exception:
        _CASCADE = None
    return _CASCADE


def smart_crop_cv(im: Image.Image, out_size: int):
    im = ImageOps.exif_transpose(im).convert("RGB")
    arr = np.asarray(im)
    h, w = arr.shape[:2]
    scale = min(1.0, 480.0 / max(w, h))
    small = cv2.resize(arr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    sh, sw = gray.shape[:2]
    det = get_face_detector()
    faces = det.detectMultiScale(gray, 1.12, 5, minSize=(28, 28)) if det is not None else ()
    if len(faces) > 0:
        cx = ((min(x for x, y, fw, fh in faces) + max(x + fw for x, y, fw, fh in faces)) * 0.5) / sw
        cy = min(1.0, max(0.0, ((min(y for x, y, fw, fh in faces) + max(y + fh for x, y, fw, fh in faces)) * 0.5) / sh + 0.06))
        src = "face"
    else:
        gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        # Gentle upper-center portrait bias + gradient & chroma energy so heads/subjects stay cleanly framed
        yy, xx = np.mgrid[0:sh, 0:sw]
        prior = np.exp(-(((xx / max(sw, 1) - 0.5) / 0.45) ** 2 + ((yy / max(sh, 1) - 0.42) / 0.42) ** 2) * 0.5).astype(np.float32)
        sal = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy) * (0.5 + hsv[:, :, 1] / 255.0) * prior, (15, 15), 0)
        mask = np.where(sal >= np.percentile(sal, 80), sal, 0.0)
        tot = float(mask.sum())
        if tot > 1e-6:
            cx, cy, src = float((xx * mask).sum() / tot) / sw, float((yy * mask).sum() / tot) / sh, "saliency"
        else:
            cx, cy, src = 0.5, 0.46, "center"
    side = min(w, h)
    x0 = max(0, min(w - side, int(round(cx * w - side / 2.0))))
    y0 = max(0, min(h - side, int(round(cy * h - side / 2.0))))
    return im.crop((x0, y0, x0 + side, y0 + side)).resize((out_size, out_size), Image.Resampling.LANCZOS), src


def gentle_harmonize(im: Image.Image, cur_lab, target_lab, strength=0.30) -> Image.Image:
    if strength <= 0.0:
        return im
    arr = np.asarray(im, dtype=np.float32) / 255.0
    L, a, b = rgb_to_oklab(arr)
    mid_w = np.clip(4.0 * L * (1.0 - L), 0.0, 1.0) ** 0.7
    out = oklab_to_rgb(
        np.clip(L + (target_lab[0] - cur_lab[0]) * (strength * 0.50) * mid_w, 0.0, 1.0),
        a + (target_lab[1] - cur_lab[1]) * strength * mid_w,
        b + (target_lab[2] - cur_lab[2]) * strength * mid_w,
    )
    return Image.fromarray(np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8), mode="RGB")


def render_all_outputs(manifest: dict, orig_map: dict, work_dir: Path, out_dir: Path, grid: int, harmonize_strength: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    slots = manifest["slots"]
    per_tile = grid // 3
    cell_size = max(240, min(720, 2160 // per_tile))
    inner_gap = 6 if per_tile <= 4 else 2
    tile_size = cell_size * per_tile + inner_gap * (per_tile - 1)

    slot_labs = np.array([[s["photo"]["ok_L"], s["photo"]["ok_a"], s["photo"]["ok_b"]] for s in slots], dtype=np.float64)
    smooth_t = np.zeros_like(slot_labs)
    for r in range(grid):
        for c in range(grid):
            u = r * grid + c
            nbs = [slot_labs[u], np.array(slots[u]["target_oklab"])]
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid and 0 <= nc < grid:
                    nbs.append(slot_labs[nr * grid + nc])
            smooth_t[u] = np.mean(nbs, axis=0)

    raw_cells, harm_cells = {}, {}
    for s in slots:
        im = Image.open(orig_map[s["photo"]["pk"]])
        cell, src = smart_crop_cv(im, cell_size)
        s["focus_source"] = src
        raw_cells[(s["row"], s["col"])] = cell
        harm_cells[(s["row"], s["col"])] = gentle_harmonize(cell, slot_labs[s["slot"]], smooth_t[s["slot"]], strength=harmonize_strength)

    for sub_name, cdict in [("moments_raw", raw_cells), ("moments_harmonized", harm_cells)]:
        sub = out_dir / sub_name
        sub.mkdir(parents=True, exist_ok=True)
        tiles = {}
        for tr in range(3):
            for tc in range(3):
                tnum = tr * 3 + tc + 1
                canvas = Image.new("RGB", (tile_size, tile_size), (255, 255, 255))
                for cr in range(per_tile):
                    for cc in range(per_tile):
                        canvas.paste(cdict[(tr * per_tile + cr, tc * per_tile + cc)], (cc * (cell_size + inner_gap), cr * (cell_size + inner_gap)))
                canvas.save(sub / f"tile_{tnum}.jpg", "JPEG", quality=93, optimize=True)
                tiles[(tr, tc)] = canvas

        ov_c = max(80, 2160 // grid)
        ov_g = 2
        ov = Image.new("RGB", (ov_c * grid + ov_g * (grid - 1), ov_c * grid + ov_g * (grid - 1)), (245, 245, 245))
        for r in range(grid):
            for c in range(grid):
                ov.paste(cdict[(r, c)].resize((ov_c, ov_c), Image.Resampling.LANCZOS), (c * (ov_c + ov_g), r * (ov_c + ov_g)))
        ov.save(sub / "overview.jpg", "JPEG", quality=92, optimize=True)

        wt, wg, wp = 540, 22, 36
        ww = wp * 2 + wt * 3 + wg * 2
        wc = Image.new("RGB", (ww, ww), (255, 255, 255))
        for tr in range(3):
            for tc in range(3):
                wc.paste(tiles[(tr, tc)].resize((wt, wt), Image.Resampling.LANCZOS), (wp + tc * (wt + wg), wp + tr * (wt + wg)))
        wc.save(sub / "wechat_preview.jpg", "JPEG", quality=92, optimize=True)

    # Lightweight self-contained review.html
    assets = out_dir / ".review_assets"
    assets.mkdir(parents=True, exist_ok=True)
    slots_js = []
    for s in slots:
        p = s["photo"]
        tp = assets / f"s_{s['slot']}_{p['pk']}.jpg"
        if not tp.exists():
            im = ImageOps.exif_transpose(Image.open(p["thumb_path"])).convert("RGB")
            im.thumbnail((240, 240), Image.Resampling.LANCZOS)
            im.save(tp, "JPEG", quality=82)
        bks = []
        for b in s["backups"][:4]:
            btp = assets / f"b_{b['pk']}.jpg"
            if not btp.exists() and Path(b["thumb_path"]).exists():
                im = ImageOps.exif_transpose(Image.open(b["thumb_path"])).convert("RGB")
                im.thumbnail((160, 160), Image.Resampling.LANCZOS)
                im.save(btp, "JPEG", quality=80)
            bks.append({"pk": b["pk"], "filename": b["filename"], "date": b["datetime_str"][:10], "hex": b["hex"], "aes": b["final_aesthetic"], "thumb": f".review_assets/b_{b['pk']}.jpg"})
        slots_js.append({
            "slot": s["slot"], "tile": s["tile"], "cell": s["cell"], "row": s["row"], "col": s["col"],
            "pk": p["pk"], "filename": p["filename"], "datetime": p["datetime_str"], "app": p.get("app_name") or "Camera",
            "aes": p["final_aesthetic"], "hex": p["hex"], "target_hex": s["target_hex"], "cat": p.get("clip_pos_tag", ""),
            "thumb": f".review_assets/s_{s['slot']}_{p['pk']}.jpg", "backups": bks,
        })

    html_out = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"/><title>渐变朋友圈审核台 ({grid}×{grid})</title>
<style>body{{margin:0;background:#0f1115;color:#eef1f6;font-family:-apple-system,sans-serif}}header{{padding:18px 24px;border-bottom:1px solid #262b36}}
.wrap{{max-width:1320px;margin:0 auto;padding:20px}}.tabs{{display:flex;gap:8px;margin-bottom:14px}}.tab{{background:#171a21;color:#eef1f6;border:1px solid #262b36;padding:8px 14px;border-radius:10px;cursor:pointer}}
.tab.active{{background:#6ea8fe;color:#0b1220;font-weight:600}}.grid2{{display:grid;grid-template-columns:1fr 340px;gap:18px}}.panel{{background:#171a21;border:1px solid #262b36;border-radius:12px;padding:14px}}
.mgrid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;background:#fff;padding:12px;border-radius:10px}}.tile{{display:grid;grid-template-columns:repeat({per_tile},1fr);gap:2px;position:relative}}
.cell{{aspect-ratio:1/1;overflow:hidden;cursor:pointer;border:2px solid transparent}}.cell:hover,.cell.sel{{border-color:#ff3b30}}.cell img{{width:100%;height:100%;object-fit:cover;display:block}}
.bk{{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px}}.bk img{{width:100%;aspect-ratio:1/1;object-fit:cover;border-radius:6px}}.hidden{{display:none}}</style></head>
<body><header><h2 style="margin:0">渐变朋友圈 {grid}×{grid} 审核台（{html.escape(manifest['gradient'])} · {html.escape(manifest['engine'])}）</h2></header>
<div class="wrap"><div class="tabs"><button class="tab active" onclick="st('i',this)">交互逐格检查</button><button class="tab" onclick="st('h',this)">轻度调色版预览</button><button class="tab" onclick="st('r',this)">原色版预览</button></div>
<div id="t-i" class="grid2"><div class="panel"><div class="mgrid" id="gr"></div></div><div class="panel" id="ins">点击左侧任意一格查看详情与备选图</div></div>
<div id="t-h" class="panel hidden"><img src="moments_harmonized/wechat_preview.jpg" style="width:100%;border-radius:10px"/></div>
<div id="t-r" class="panel hidden"><img src="moments_raw/wechat_preview.jpg" style="width:100%;border-radius:10px"/></div></div>
<script>const S={json.dumps(slots_js, ensure_ascii=False)};function st(k,b){{['i','h','r'].forEach(x=>document.getElementById('t-'+x).classList.toggle('hidden',x!==k));b.parentNode.querySelectorAll('.tab').forEach(e=>e.classList.remove('active'));b.classList.add('active')}}
const gr=document.getElementById('gr');for(let t=1;t<=9;t++){{const d=document.createElement('div');d.className='tile';S.filter(s=>s.tile===t).sort((a,b)=>a.cell-b.cell).forEach(s=>{{const c=document.createElement('div');c.className='cell';c.innerHTML=`<img src="${{s.thumb}}"/>`;c.onclick=()=>sel(s,c);d.appendChild(c)}});gr.appendChild(d)}}
function sel(s,el){{document.querySelectorAll('.cell.sel').forEach(x=>x.classList.remove('sel'));el.classList.add('sel');document.getElementById('ins').innerHTML=`<h3 style="margin:0 0 8px">第${{s.tile}}张 · 格${{s.cell}}</h3><img src="${{s.thumb}}" style="width:100%;border-radius:8px;margin-bottom:8px"/><div style="font-size:13px;line-height:1.7">文件：${{s.filename}} (pk=${{s.pk}})<br/>时间：${{s.datetime}}<br/>来源：${{s.app}} · ${{s.cat}}<br/>审美：${{s.aes}} · 主色 ${{s.hex}}</div><h4>同色系备选图</h4><div class="bk">${{s.backups.map((b,i)=>`<div><img src="${{b.thumb}}"/><div style="font-size:11px;color:#9aa3b2">#${{i+1}} ${{b.filename}} (${{b.aes}})</div></div>`).join('')}}</div>`}}
if(S.length)sel(S[0],document.querySelector('.cell'));</script></body></html>"""
    (out_dir / "review.html").write_text(html_out, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Layer 4+5 color matching, original pull, privacy QA, and Moments tile rendering.")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", type=int, default=9, help="Total grid side (divisible by 3: 6, 9, 12, 27)")
    ap.add_argument("--gradient", choices=["auto", "blue-to-red", "red-to-blue", "rainbow", "warm-to-cool", "sunset-to-ocean"], default="auto")
    ap.add_argument("--harmonize", type=float, default=0.30)
    args = ap.parse_args()
    if args.grid % 3 != 0 or args.grid < 3:
        raise SystemExit("--grid must be a multiple of 3 (e.g. 6, 9, 12, 27)")

    work_dir = Path(args.work).resolve()
    pipe_dir = work_dir / ".cache" / "pipeline"
    out_dir = Path(args.out).resolve()

    pool = json.loads((pipe_dir / "stage03_clean_pool.json").read_text())
    embs = np.load(pipe_dir / "stage03_clean_embs.npy")
    s0203 = json.loads((pipe_dir / "stage02_03_summary.json").read_text())

    n_slots = args.grid * args.grid
    if len(pool) < n_slots:
        raise SystemExit(f"Clean pool has only {len(pool)} photos, fewer than {n_slots} required for {args.grid}x{args.grid}.")

    for it in pool:
        it.update(extract_oklab_color(it["thumb_path"]))
    pool_lab = np.array([[x["ok_L"], x["ok_a"], x["ok_b"]] for x in pool], dtype=np.float64)
    pool_C = np.array([x["ok_C"] for x in pool], dtype=np.float64)
    pool_H = np.array([x["ok_H"] for x in pool], dtype=np.float64)
    pool_aes = np.array([x["final_aesthetic"] for x in pool], dtype=np.float64)
    pool_purity = np.array([x["purity"] for x in pool], dtype=np.float64)
    pool_fav = np.array([1.0 if x.get("is_favorite") else 0.0 for x in pool], dtype=np.float64)

    gmaps = build_gradient_maps(args.grid, pool_lab, pool_C, pool_H)
    to_eval = list(gmaps.keys()) if args.gradient == "auto" else [args.gradient]

    best = None
    for gname in to_eval:
        s2i, cmat, ej, terr, maes, sc = solve_grid(pool, pool_lab, pool_aes, pool_purity, pool_fav, embs, gmaps[gname], args.grid)
        print(f"  [{gname:16s}] edge_jump={ej:.4f}, target_err={terr:.4f}, mean_aes={maes:.4f}, score={sc:.4f}", flush=True)
        if best is None or sc < best[-1]:
            best = (gname, s2i, cmat, gmaps[gname], ej, terr, maes, sc)

    gname, slot_to_idx, cost_mat, targets, ej, terr, maes, _ = best
    print(f">>> Chosen gradient: {gname} ({args.grid}x{args.grid}) <<<", flush=True)

    per_tile = args.grid // 3
    chosen_set = set(int(i) for i in slot_to_idx)
    slots = []
    for slot in range(n_slots):
        r, c = divmod(slot, args.grid)
        tr, cr = divmod(r, per_tile)
        tc, cc = divmod(c, per_tile)
        photo = pool[int(slot_to_idx[slot])]
        bks = []
        for ci in np.argsort(cost_mat[:, slot]):
            ci = int(ci)
            if ci in chosen_set: continue
            bp = pool[ci]
            bks.append({"pk": bp["pk"], "filename": bp["filename"], "thumb_path": bp["thumb_path"], "datetime_str": bp["datetime_str"], "hex": bp["hex"], "final_aesthetic": bp["final_aesthetic"]})
            if len(bks) >= 6: break
        slots.append({
            "slot": slot, "row": r, "col": c, "tile": tr * 3 + tc + 1, "cell": cr * per_tile + cc + 1,
            "target_oklab": [round(float(v), 5) for v in targets[slot]], "target_hex": oklab_to_hex(*targets[slot]),
            "photo": photo, "backups": bks,
        })

    orig_map = fetch_originals([s["photo"] for s in slots], work_dir)

    # Full-res cross-platform privacy QA (ZXing + RapidOCR)
    import zxingcpp
    from rapidocr_onnxruntime import RapidOCR

    ocr = RapidOCR()
    pool_by_pk = {x["pk"]: x for x in pool}
    used_pks = {s["photo"]["pk"] for s in slots}
    swapped = []

    def qa_one(path: str):
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        rgb = np.asarray(im)
        bcs = zxingcpp.read_barcodes(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        ores, _ = ocr(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        parts = [txt.strip() for _, txt, conf in (ores or []) if float(conf) >= 0.55 and txt.strip()]
        flags = detect_privacy_flags("\n".join(parts), len(parts))
        return len(bcs), flags

    for s in slots:
        pk = s["photo"]["pk"]
        bc, flags = qa_one(orig_map[pk])
        if bc > 0 or flags:
            print(f"  [Full-Res Privacy Swap] slot={s['slot']} pk={pk} bc={bc} flags={flags}", flush=True)
            for bk in s["backups"]:
                bpk = bk["pk"]
                if bpk in used_pks or bpk not in pool_by_pk: continue
                bp = pool_by_pk[bpk]
                nm = fetch_originals([bp], work_dir)
                bbc, bfl = qa_one(nm[bpk])
                if bbc == 0 and not bfl:
                    orig_map[bpk] = nm[bpk]
                    used_pks.add(bpk)
                    s["photo"] = bp
                    swapped.append({"slot": s["slot"], "old_pk": pk, "new_pk": bpk})
                    break

    manifest = {"grid": args.grid, "gradient": gname, "engine": s0203.get("engine", "unknown"), "slots": slots, "swapped": swapped}
    (pipe_dir / "stage04_enriched_pool.json").write_text(json.dumps(pool, ensure_ascii=False, indent=1))
    (pipe_dir / "stage05_final_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))

    render_all_outputs(manifest, orig_map, work_dir, out_dir, grid=args.grid, harmonize_strength=args.harmonize)
    print(f"DONE! Outputs saved to {out_dir} (swapped={len(swapped)})")


if __name__ == "__main__":
    main()
