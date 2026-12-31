#!/usr/bin/env python3
"""
Unified Layer 2 + Layer 3 Screening Engine for gradient-moments skill.
Supports:
  --engine mac-vision     : Native macOS Apple Vision (5-in-1) + MobileCLIP + Vision FeaturePrint dedup
  --engine cross-platform : 100% Apple-free OpenCV + zxing-cpp + dHash + conditional RapidOCR + single-pass MobileCLIP (semantic + CLIP-IQA aesthetics + embedding dedup)
  --engine auto           : Automatically selects mac-vision on macOS 15+ Apple Silicon with clang, else cross-platform
"""
import argparse
import json
import math
import platform
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

SKILL_ROOT = Path(__file__).resolve().parent.parent

# ---------------- Shared Semantic Prompts & Privacy Rules ----------------
RE_ID = re.compile(r"(?<![0-9])[1-9][0-9]{5}(19|20)[0-9]{2}(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])[0-9]{3}[0-9Xx](?![0-9])")
RE_PHONE = re.compile(r"(?<![0-9])1[3-9][0-9]{9}(?![0-9])")
RE_BANK = re.compile(r"(?<![0-9])(62|4[0-9]|5[1-5])[0-9]{14,17}(?![0-9])")
RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RE_PLATE = re.compile(r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][·•\-\s]?[A-HJ-NP-Z0-9]{5,6}")
RE_CODE = re.compile(r"(验证码|动态码|校验码|取件码|密码)[:：\s]*[0-9A-Za-z]{4,8}")
RE_CHAT_TIME = re.compile(r"(昨天|星期[一二三四五六日天]|上午|下午)\s*[0-2]?[0-9]:[0-5][0-9]")

PRIVACY_KEYWORDS = [
    "身份证", "公民身份", "银行卡", "收款码", "向商家付款", "微信支付", "支付宝",
    "发票", "纳税人识别号", "订单编号", "运单号", "快递单号", "收货人", "电子回单",
    "交易单号", "账单详情", "合同", "甲方", "乙方", "保密", "工资", "登机牌",
    "微信号", "扫一扫", "长按识别", "试穿请保留", "拆除不退不换",
]
WORK_KEYWORDS = [
    "PPT", "Excel", "Word", "PDF", "Keynote", "Notion", "Feishu", "Lark", "GitHub",
    "http://", "https://", "www.", "会议纪要", "周报", "OKR", "KPI", "需求文档", "复盘",
]

POS_PROMPTS = [
    ("landscape", "a photograph of scenic nature, mountains, sea, lake, or countryside"),
    ("sky_sunset", "a photograph of a colorful sky, sunset, clouds, or golden hour"),
    ("city_arch", "a photograph of city architecture, travel street view, or night lights"),
    ("food_cafe", "a photograph of delicious food, coffee, dessert, or dining table"),
    ("portrait_life", "a candid photograph of a person, friends, family, or travel memory"),
    ("nature_pet", "a photograph of flowers, trees, plants, park greenery, or a pet"),
    ("cozy_aesthetic", "an aesthetic photograph of a cafe, museum, exhibition, or cozy room"),
]

NEG_PROMPTS = [
    ("clip_screenshot_ui", "a mobile phone screenshot of chat messages, social app, or webpage"),
    ("clip_screen_work", "a photograph of a computer monitor, laptop screen, slide, or code"),
    ("clip_document_receipt", "a photograph of a paper document, receipt, invoice, book page, or whiteboard"),
    ("clip_meme_cartoon", "a cartoon illustration, anime drawing, comic panel, or internet meme"),
    ("clip_poster_ad", "a graphic poster, advertisement banner, flyer, or text cover design"),
    ("clip_privacy_card", "a close-up of an ID card, credit card, QR code, or shipping label"),
    ("clip_clutter_blur", "a messy desk with cables, cardboard boxes, trash, or blurry accidental shot"),
    ("clip_product_item", "a plain product photo on a white background or hardware gadget close-up"),
    ("clip_parking_car", "a parked car in an underground garage or parking lot with license plate"),
    ("clip_utility_note", "a mundane utilitarian reference snapshot of a sign, label, price tag, or instructions"),
]

CAMERA_VALID_NEG_TAGS = {
    "clip_screen_work", "clip_document_receipt", "clip_privacy_card",
    "clip_clutter_blur", "clip_poster_ad", "clip_parking_car", "clip_utility_note",
}

AESTHETIC_PAIRS = [
    ("a high quality professional aesthetic photograph", "a low quality ugly amateur snapshot"),
    ("a beautifully composed photograph with balanced framing", "a poorly composed crooked messy snapshot"),
    ("a photograph with gorgeous natural lighting and atmosphere", "a poorly lit harsh flash or dull flat photo"),
    ("a vivid colorful memorable travel or lifestyle photograph", "a boring mundane utilitarian reference picture"),
    ("a sharp crisp clear photograph of an interesting subject", "a blurry out of focus accidental dark photo"),
]

HARD_VISION_NEG = {
    "document": 0.30, "printed_page": 0.25, "screenshot": 0.20, "receipt": 0.20,
    "computer_monitor": 0.30, "laptop": 0.35, "computer": 0.40, "computer_keyboard": 0.30,
    "computer_mouse": 0.35, "computer_tower": 0.35, "whiteboard": 0.25, "chart": 0.25,
    "diagram": 0.25, "office_supplies": 0.30, "newspaper": 0.30, "printer": 0.35,
    "money": 0.35, "map": 0.40, "cardboard_box": 0.50, "carton": 0.55, "desk": 0.50,
}
NO_EXIF_VISION_NEG = {
    "illustrations": 0.25, "consumer_electronics": 0.45, "sign": 0.55, "book": 0.40, "art": 0.65,
}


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
    if RE_CHAT_TIME.search(text): flags.add("chat_timestamp")
    for kw in PRIVACY_KEYWORDS:
        if kw in text:
            flags.add(f"kw:{kw}")
    lower = text.lower()
    whits = sum(1 for kw in WORK_KEYWORDS if kw.lower() in lower)
    if whits >= 2 or (whits >= 1 and line_count >= 5):
        flags.add("work_text")
    return sorted(flags)


def can_use_mac_vision() -> bool:
    if platform.system() != "Darwin":
        return False
    ver = platform.mac_ver()[0]
    try:
        major = int(ver.split(".")[0])
    except Exception:
        major = 0
    return major >= 15 and shutil.which("clang") is not None and (SKILL_ROOT / "src" / "vision_screen.m").exists()


def compile_mac_binary(src_name: str, bin_path: Path):
    src = SKILL_ROOT / "src" / src_name
    if bin_path.exists() and bin_path.stat().st_mtime >= src.stat().st_mtime:
        return
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["clang", "-fobjc-arc", "-O2", "-framework", "Foundation", "-framework", "Vision", "-framework", "ImageIO", str(src), "-o", str(bin_path)],
        check=True,
    )


def run_mobileclip_pass(candidates, use_clip_iqa: bool):
    import torch
    import open_clip

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    avail = open_clip.list_pretrained()
    model_name, pretrained = "MobileCLIP-S1", "datacompdr"
    for cm, cp in [("MobileCLIP-S1", "datacompdr"), ("MobileCLIP-S0", "datacompdr"), ("ViT-B-32", "datacomp_xl_s13b_b90k")]:
        if (cm, cp) in avail:
            model_name, pretrained = cm, cp
            break

    print(f"=== Layer 3A: MobileCLIP ({model_name}) on {device} ({len(candidates)} imgs) ===", flush=True)
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    sem_texts = [p[1] for p in POS_PROMPTS] + [p[1] for p in NEG_PROMPTS]
    aes_texts = [t for pair in AESTHETIC_PAIRS for t in pair]
    with torch.no_grad():
        sem_tf = model.encode_text(tokenizer(sem_texts).to(device))
        sem_tf = sem_tf / sem_tf.norm(dim=-1, keepdim=True)
        aes_tf = model.encode_text(tokenizer(aes_texts).to(device))
        aes_tf = aes_tf / aes_tf.norm(dim=-1, keepdim=True)

    n_pos = len(POS_PROMPTS)
    kept, rejected, embs = [], [], []
    stats = Counter()
    t0 = time.time()

    for start in range(0, len(candidates), 32):
        batch = candidates[start : start + 32]
        imgs, vidx = [], []
        for bi, it in enumerate(batch):
            try:
                imgs.append(preprocess(Image.open(it["thumb_path"]).convert("RGB")))
                vidx.append(bi)
            except Exception:
                pass
        if not imgs:
            continue
        x = torch.stack(imgs).to(device)
        with torch.no_grad():
            img_f = model.encode_image(x)
            img_f = img_f / img_f.norm(dim=-1, keepdim=True)
            sem_s = (img_f @ sem_tf.T).cpu().numpy()
            aes_s = (img_f @ aes_tf.T).cpu().numpy()
            img_np = img_f.cpu().numpy().astype(np.float32)

        for r_i, bi in enumerate(vidx):
            it = batch[bi]
            s = sem_s[r_i]
            pos_s, neg_s = s[:n_pos], s[n_pos:]
            has_cam = bool(it.get("has_camera_exif"))
            act_neg = [k for k, (tag, _) in enumerate(NEG_PROMPTS) if tag in CAMERA_VALID_NEG_TAGS] if has_cam else list(range(len(NEG_PROMPTS)))
            act_neg_s = neg_s[act_neg]

            bp_i = int(np.argmax(pos_s))
            bn_i = act_neg[int(np.argmax(act_neg_s))]
            bp_tag, bp_sim = POS_PROMPTS[bp_i][0], float(pos_s[bp_i])
            bn_tag, bn_sim = NEG_PROMPTS[bn_i][0], float(neg_s[bn_i])
            margin = bp_sim - bn_sim

            act_all = np.concatenate([pos_s, act_neg_s])
            logits = (act_all - act_all.max()) * 25.0
            probs = np.exp(logits) / np.exp(logits).sum()
            pos_prob = float(probs[:n_pos].sum())
            neg_prob = float(probs[n_pos:].sum())

            as_row = aes_s[r_i]
            clip_iqa = float(np.mean([1.0 / (1.0 + math.exp(-28.0 * (float(as_row[2 * k]) - float(as_row[2 * k + 1])))) for k in range(len(AESTHETIC_PAIRS))]))

            it["clip_pos_tag"] = bp_tag
            it["clip_neg_tag"] = bn_tag
            it["clip_pos_prob"] = round(pos_prob, 4)
            it["clip_margin"] = round(margin, 4)
            it["clip_iqa_aesthetic"] = round(clip_iqa, 4)

            if use_clip_iqa:
                lap_n = min(1.0, math.log1p(max(float(it.get("lap_var", 100.0)), 0.0)) / 7.2)
                std_n = min(1.0, float(it.get("std_lum", 50.0)) / 70.0)
                score = 0.70 * clip_iqa + 0.14 * pos_prob + 0.08 * lap_n + 0.04 * std_n + (0.04 if has_cam else 0.0) + (0.08 if it.get("is_favorite") else 0.0)
            else:
                v_norm = (float(it.get("vision_aesthetic", 0.0)) + 1.0) * 0.5
                ios_a = float(it.get("ios_aesthetic", 0.0))
                score = 0.50 * v_norm + 0.22 * ios_a + 0.14 * clip_iqa + 0.06 * pos_prob + (0.04 if has_cam else 0.0) + (0.10 if it.get("is_favorite") else 0.0)
            it["final_aesthetic"] = round(float(score), 4)

            reason = None
            if not has_cam:
                if neg_prob >= 0.44 or margin < 0.009:
                    reason = f"L3_sem_{bn_tag}:pNeg={neg_prob:.2f},m={margin:+.3f}"
                elif use_clip_iqa and clip_iqa < 0.35:
                    reason = f"L3_low_iqa:{clip_iqa:.3f}"
            else:
                if neg_prob >= (0.52 if use_clip_iqa else 0.60) or margin < (-0.008 if use_clip_iqa else -0.020):
                    reason = f"L3_cam_sem_{bn_tag}:pNeg={neg_prob:.2f},m={margin:+.3f}"
                elif use_clip_iqa and bn_tag in ("clip_screen_work", "clip_document_receipt", "clip_privacy_card", "clip_parking_car", "clip_utility_note") and margin < 0.012:
                    reason = f"L3_cam_strict_{bn_tag}:m={margin:+.3f}"
                elif use_clip_iqa and clip_iqa < 0.30:
                    reason = f"L3_low_iqa:{clip_iqa:.3f}"

            if reason:
                stats[reason.split(":")[0]] += 1
                rejected.append({"pk": it["pk"], "filename": it["filename"], "thumb_path": it["thumb_path"], "reason": reason})
            else:
                it["emb_idx"] = len(embs)
                embs.append(img_np[r_i])
                kept.append(it)

    print(f"  Scored {len(candidates)} in {time.time()-t0:.2f}s -> kept={len(kept)}, rejected={len(rejected)}", flush=True)
    emb_mat = np.stack(embs, axis=0) if embs else np.zeros((0, 512), dtype=np.float32)
    return kept, rejected, emb_mat, dict(stats)


def run_mac_vision_layer2(cands, work_dir: Path, pipe_dir: Path):
    bin_path = work_dir / ".cache" / "bin" / "vision_screen"
    compile_mac_binary("vision_screen.m", bin_path)
    out_jsonl = pipe_dir / "stage02_vision.jsonl"
    out_fp = pipe_dir / "stage02_fp.bin"
    subprocess.run([str(bin_path), str(pipe_dir / "stage01_candidates.json"), str(out_jsonl), str(out_fp), "4"], check=True)

    cands_by_pk = {c["pk"]: c for c in cands}
    vrows = [json.loads(ln) for ln in out_jsonl.read_text().splitlines() if ln.strip()]
    kept, rej = [], []
    stats = Counter()
    for vr in vrows:
        c = cands_by_pk.get(vr["pk"])
        if not c:
            continue
        it = {**c, **{k: v for k, v in vr.items() if k != "pk"}}
        has_cam = bool(it.get("has_camera_exif"))
        lmap = {lb["id"]: lb["c"] for lb in it.get("labels", [])}
        car_score = max(lmap.get("car", 0.0), lmap.get("automobile", 0.0), lmap.get("wheel", 0.0))

        reason = None
        if not it.get("ok"): reason = "L2_vision_error"
        elif it.get("barcode_count", 0) > 0: reason = "L2_barcode_qr"
        elif it.get("privacy_flags"): reason = f"L2_privacy:{','.join(it['privacy_flags'])}"
        elif it.get("vision_is_utility"): reason = "L2_vision_utility"
        elif it.get("text_area", 0.0) >= (0.045 if has_cam else 0.025): reason = f"L2_high_text:{it['text_area']:.3f}"
        elif it.get("text_lines", 0) >= (7 if has_cam else 5) or it.get("text_chars", 0) >= (45 if has_cam else 25):
            reason = f"L2_many_lines:{it['text_lines']}L"
        elif car_score >= 0.45 and lmap.get("outdoor", 0.0) < 0.35 and lmap.get("people", 0.0) < 0.30:
            reason = "L2_parking_garage_car"
        else:
            for lid, thr in HARD_VISION_NEG.items():
                if lmap.get(lid, 0.0) >= thr:
                    reason = f"L2_scene_{lid}"
                    break
            if reason is None and not has_cam:
                for lid, thr in NO_EXIF_VISION_NEG.items():
                    if lmap.get(lid, 0.0) >= thr:
                        reason = f"L2_noexif_scene_{lid}"
                        break
        if reason:
            stats[reason.split(":")[0]] += 1
            rej.append({"pk": it["pk"], "filename": it["filename"], "thumb_path": it["thumb_path"], "reason": reason})
        else:
            kept.append(it)
    stats["L2_kept"] = len(kept)
    print(f"=== Layer 2 (mac-vision): {len(cands)} -> {len(kept)} ===", flush=True)
    return kept, rej, dict(stats)


def run_cross_platform_layer2a(cands):
    """Fastest CPU-only filter: OpenCV blur/white/UI + ZXing-CPP barcode + 64-bit dHash (~150 img/s)."""
    import cv2
    import zxingcpp

    print(f"=== Layer 2A (cross-platform OpenCV + ZXing + dHash): {len(cands)} imgs ===", flush=True)
    t0 = time.time()
    kept, rej = [], []
    stats = Counter()
    seen_dh = []

    for it in cands:
        bgr = cv2.imread(it["thumb_path"])
        if bgr is None:
            stats["L2A_decode_err"] += 1
            continue
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        dh = 0
        for bit in (small[:, 1:] > small[:, :-1]).ravel():
            dh = (dh << 1) | int(bit)
        bcs = zxingcpp.read_barcodes(gray)
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        std_l = float(gray.std())
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        white_r = float(((hsv[:, :, 2] > 230) & (hsv[:, :, 1] < 22)).mean())
        dark_r = float((hsv[:, :, 2] < 22).mean())
        gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
        edge_r = float(((np.abs(gx) + np.abs(gy)) > 140).mean())
        ui_r = float(((np.abs(gy) > 120) & (np.abs(gx) < 25)).mean() + ((np.abs(gx) > 120) & (np.abs(gy) < 25)).mean())
        it.update({"w": w, "h": h, "lap_var": lap, "std_lum": std_l, "white_flat_ratio": white_r, "strong_edge_ratio": edge_r, "ui_line_ratio": ui_r})

        reason = None
        if bcs: reason = "L2A_zxing_barcode"
        elif lap < 14.0 or std_l < 12.0: reason = "L2A_blur_or_blank"
        elif white_r >= 0.62: reason = "L2A_white_doc_bg"
        elif dark_r >= 0.88: reason = "L2A_dark_blank"
        elif not it.get("has_camera_exif") and white_r >= 0.42 and ui_r >= 0.035: reason = "L2A_noexif_ui"
        else:
            for pdh, ppk in seen_dh:
                if (dh ^ pdh).bit_count() <= 4:
                    reason = f"L2A_dhash_dup:{ppk}"
                    break
            if reason is None:
                seen_dh.append((dh, it["pk"]))
        if reason:
            stats[reason.split(":")[0]] += 1
            rej.append({"pk": it["pk"], "filename": it["filename"], "thumb_path": it["thumb_path"], "reason": reason})
        else:
            kept.append(it)
    stats["L2A_kept"] = len(kept)
    print(f"  L2A done in {time.time()-t0:.2f}s -> {len(kept)}", flush=True)
    return kept, rej, dict(stats)


def run_rapidocr_privacy_sweep(items, emb_mat):
    """Run RapidOCR (ONNX PP-OCRv4) ONLY on post-MobileCLIP clean survivors (fast-to-slow order!)."""
    from rapidocr_onnxruntime import RapidOCR

    ocr = RapidOCR()
    t1 = time.time()
    kept, kept_rows, rej = [], [], []
    stats = Counter()
    ocr_n = 0
    for idx, it in enumerate(items):
        has_cam = bool(it.get("has_camera_exif"))
        need_ocr = (not has_cam) or it.get("white_flat_ratio", 0.0) >= 0.18 or it.get("strong_edge_ratio", 0.0) >= 0.12 or it.get("ui_line_ratio", 0.0) >= 0.03
        reason = None
        if need_ocr:
            ocr_n += 1
            res, _ = ocr(it["thumb_path"])
            lines, chars, area, parts = 0, 0, 0.0, []
            img_a = max(float(it.get("w", 640) * it.get("h", 480)), 1.0)
            if res:
                for box, txt, conf in res:
                    if float(conf) < 0.50: continue
                    s = txt.strip()
                    if not s: continue
                    xs, ys = [pt[0] for pt in box], [pt[1] for pt in box]
                    area += max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys))) / img_a
                    lines += 1; chars += len(s); parts.append(s)
            flags = detect_privacy_flags("\n".join(parts), lines)
            if flags: reason = f"L2B_privacy:{','.join(flags)}"
            elif area >= (0.055 if has_cam else 0.030): reason = f"L2B_high_text:{area:.3f}"
            elif lines >= (8 if has_cam else 5) or chars >= (50 if has_cam else 28): reason = f"L2B_many_lines:{lines}L"
            if ocr_n % 100 == 0:
                print(f"    [RapidOCR] scanned {ocr_n} suspect survivors ({time.time()-t1:.1f}s)...", flush=True)
        if reason:
            stats[reason.split(":")[0]] += 1
            rej.append({"pk": it["pk"], "filename": it["filename"], "thumb_path": it["thumb_path"], "reason": reason})
        else:
            kept.append(it)
            kept_rows.append(idx)
    print(f"  RapidOCR privacy sweep ({ocr_n}/{len(items)} imgs) done in {time.time()-t1:.2f}s -> {len(kept)}", flush=True)
    new_emb = emb_mat[kept_rows] if kept_rows else np.zeros((0, 512), dtype=np.float32)
    return kept, new_emb, rej, dict(stats)


def dedup_embeddings(items, emb_mat):
    order = sorted(range(len(items)), key=lambda i: items[i]["final_aesthetic"], reverse=True)
    sim_mat = np.clip(emb_mat @ emb_mat.T, -1.0, 1.0)
    kept, kept_embs, kept_idx, rej = [], [], [], []
    for i in order:
        it = items[i]
        t_i = float(it["timestamp"])
        dup_r = None
        for kp, ki in enumerate(kept_idx):
            sim = float(sim_mat[i, ki])
            dt = abs(t_i - float(kept[kp]["timestamp"]))
            if sim >= 0.90: dup_r = f"L3B_dup_global:sim={sim:.3f}"; break
            if dt <= 7200 and sim >= 0.80: dup_r = f"L3B_dup_scene:sim={sim:.3f}"; break
            if dt <= 90 and sim >= 0.72: dup_r = f"L3B_dup_burst:sim={sim:.3f}"; break
        if dup_r:
            rej.append({"pk": it["pk"], "filename": it["filename"], "thumb_path": it["thumb_path"], "reason": dup_r})
        else:
            it["clean_emb_idx"] = len(kept_embs)
            kept.append(it)
            kept_embs.append(emb_mat[i])
            kept_idx.append(i)
    return kept, np.stack(kept_embs, axis=0) if kept_embs else np.zeros((0, 512), dtype=np.float32), rej


def main():
    ap = argparse.ArgumentParser(description="Layer 2+3 screening (mac-vision or cross-platform).")
    ap.add_argument("--work", required=True)
    ap.add_argument("--engine", choices=["auto", "mac-vision", "cross-platform"], default="auto")
    args = ap.parse_args()

    work_dir = Path(args.work).resolve()
    pipe_dir = work_dir / ".cache" / "pipeline"
    cands = json.loads((pipe_dir / "stage01_candidates.json").read_text())

    engine = args.engine
    if engine == "auto":
        engine = "mac-vision" if can_use_mac_vision() else "cross-platform"
    print(f"Selected Layer 2+3 engine: {engine}", flush=True)

    if engine == "mac-vision":
        l2_kept, l2_rej, l2_stats = run_mac_vision_layer2(cands, work_dir, pipe_dir)
        l3a_kept, l3a_rej, emb_mat, l3a_stats = run_mobileclip_pass(l2_kept, use_clip_iqa=False)
    else:
        # Optimal fast-to-slow cross-platform order:
        # 1. OpenCV/ZXing/dHash (150 img/s) -> 2. Batched MobileCLIP (35+ img/s) -> 3. RapidOCR ONLY on survivors!
        l2a_kept, l2_rej, l2_stats = run_cross_platform_layer2a(cands)
        mc_kept, l3a_rej, mc_embs, l3a_stats = run_mobileclip_pass(l2a_kept, use_clip_iqa=True)
        l3a_kept, emb_mat, ocr_rej, ocr_stats = run_rapidocr_privacy_sweep(mc_kept, mc_embs)
        l2_rej.extend(ocr_rej)
        l2_stats.update(ocr_stats)
        l2_stats["L2_kept"] = len(l2a_kept)

    clean_pool, clean_embs, dup_rej = dedup_embeddings(l3a_kept, emb_mat)
    np.save(pipe_dir / "stage03_clean_embs.npy", clean_embs)
    (pipe_dir / "stage02_rejected.json").write_text(json.dumps(l2_rej, ensure_ascii=False, indent=1))
    (pipe_dir / "stage03_semantic_rejected.json").write_text(json.dumps(l3a_rej, ensure_ascii=False, indent=1))
    (pipe_dir / "stage03_dedup_rejected.json").write_text(json.dumps(dup_rej, ensure_ascii=False, indent=1))
    (pipe_dir / "stage03_clean_pool.json").write_text(json.dumps(clean_pool, ensure_ascii=False, indent=1))
    summary = {
        "engine": engine,
        "layer2": l2_stats,
        "layer3_semantic": {**l3a_stats, "L3A_kept": len(l3a_kept)},
        "layer3_dedup_removed": len(dup_rej),
        "layer3_final_clean_pool": len(clean_pool),
    }
    (pipe_dir / "stage02_03_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
