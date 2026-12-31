#!/usr/bin/env python3
"""
Unified Layer 0 (SQL/Path/EXIF Hard Filter) + Layer 1 (640px Thumbnail Ingest)
for gradient-moments skill.

Supports 3 sources:
  1. ios-usb     : iPhone USB via pymobiledevice3 AFC (/PhotoData/Photos.sqlite + /PhotoData/Thumbnails/V2)
  2. android-adb : Android USB via adb MediaStore query + bucket/path filter + fast local thumbnails
  3. folder      : Any local directory (e.g. MTP drag-out / PC backup / NAS) using subfolder as album name
"""
import argparse
import asyncio
import json
import os
import re
import sqlite3
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

COCOA_EPOCH = 978307200
IMAGE_EXTS = {".jpg", ".jpeg", ".heic", ".heif", ".png", ".webp"}

DEFAULT_EXCLUDED_BUNDLES = {
    "com.apple.springboard",
    "com.larksuite.feishu.ka.gwfssw",
    "com.bytedance.ee.lark",
    "com.tencent.ww",
    "com.laiwang.DingTalk",
    "com.cmbchina.MPBBank",
    "com.alipay.iphoneclient",
    "com.meituan.imeituan",
    "com.jingyao.EasyBike",
    "cn.1hai.1haiiPhone",
    "com.taobao.taobao4iphone",
    "com.taobao.fleamarket",
    "com.xunmeng.pinduoduo",
    "com.alibaba.wireless",
    "com.tencent.watermarkcamera",
    "com.aliyun.ios.tongyi",
    "com.bot.doubao",
    "com.dianping.dpscope",
    "com.apple.mobilesafari",
    "com.zhihu.ios",
    "tv.danmaku.bilianime",
    "com.xingin.discover",
    "com.tencent.mqq",
    "com.ss.iphone.ugc.Aweme",
    "com.sina.weibo",
    "com.lemon.lv",
}

DEFAULT_EXCLUDED_ALBUMS_LOWER = {
    "screenshots", "screenshot", "截屏", "截图", "screenrecordings", "screen recordings",
    "小红书", "redbook", "xhs", "discover",
    "qq", "qq_images", "tim",
    "抖音", "douyin", "aweme",
    "微博", "weibo", "sina",
    "水印相机", "watermark",
    "美团", "美團", "meituan",
    "哔哩哔哩", "bilibili",
    "剪映", "capcut", "jianying",
    "wps", "wps图片压缩", "feishu", "飞书", "lark", "dingtalk", "钉钉", "wework", "企业微信",
    "alipay", "支付宝", "taobao", "淘宝", "xianyu", "闲鱼", "pinduoduo", "拼多多", "jd", "京东",
}

SCREENSHOT_FILENAME_RE = re.compile(r"^(screenshot|screen_shot|scr_|svid_|截屏|截图)", re.IGNORECASE)


def local_tz():
    return datetime.now().astimezone().tzinfo or timezone(timedelta(hours=8))


def parse_exif_info(img_path: Path):
    """Return (timestamp_unix, has_camera_exif, make, model, width, height)."""
    try:
        with Image.open(img_path) as im:
            w, h = im.size
            exif = im.getexif()
            make = str(exif.get(271, "") or "").strip()
            model = str(exif.get(272, "") or "").strip()
            dt_str = str(exif.get(36867) or exif.get(306) or "").strip()
            ts = None
            if dt_str:
                for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                    try:
                        ts = datetime.strptime(dt_str[:19], fmt).replace(tzinfo=local_tz()).timestamp()
                        break
                    except ValueError:
                        pass
            if ts is None:
                ts = img_path.stat().st_mtime
            return ts, bool(make or model), make, model, w, h
    except Exception:
        return None, False, "", "", 0, 0


def make_640_thumb(src: Path, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 1000:
        return True
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((640, 640), Image.Resampling.LANCZOS)
            im.save(dst, "JPEG", quality=86)
        return True
    except Exception:
        return False


# ==================== SOURCE 1: iPhone USB AFC ====================
async def pull_ios_db(db_dir: Path):
    from pymobiledevice3.lockdown import create_using_usbmux
    from pymobiledevice3.services.afc import AfcService

    db_dir.mkdir(parents=True, exist_ok=True)
    ld = await create_using_usbmux()
    afc = AfcService(ld)
    chunk_sz = 4 * 1024 * 1024
    for rp in ["/PhotoData/Photos.sqlite", "/PhotoData/Photos.sqlite-wal", "/PhotoData/Photos.sqlite-shm"]:
        lp = db_dir / Path(rp).name
        try:
            st = await afc.stat(rp)
            total = int(st["st_size"])
            if lp.exists() and lp.stat().st_size == total and rp.endswith(".sqlite"):
                print(f"  Using cached {lp.name} ({total/1024/1024:.1f} MB)", flush=True)
                continue
            print(f"  Pulling {rp} ({total/1024/1024:.1f} MB)...", flush=True)
            h = await afc.fopen(rp, "r")
            copied = 0
            try:
                with open(lp, "wb") as f:
                    while copied < total:
                        buf = await afc.fread(h, min(chunk_sz, total - copied))
                        if not buf:
                            break
                        f.write(buf)
                        copied += len(buf)
            finally:
                await afc.fclose(h)
        except Exception as e:
            print(f"  Warning pulling {rp}: {e}", flush=True)


async def pull_ios_thumbs(candidates, thumb_dir: Path):
    from pymobiledevice3.lockdown import create_using_usbmux
    from pymobiledevice3.services.afc import AfcService

    thumb_dir.mkdir(parents=True, exist_ok=True)
    ld = await create_using_usbmux()
    afc = AfcService(ld)
    t0 = time.time()
    pulled, cached, failed = 0, 0, 0
    for idx, item in enumerate(candidates, 1):
        outp = thumb_dir / f"{item['pk']}_{item['filename']}.jpg"
        item["thumb_path"] = str(outp)
        if outp.exists() and outp.stat().st_size > 1000:
            cached += 1
            continue
        ok = False
        for tname in ("5005.JPG", "5003.JPG", "5001.JPG"):
            try:
                data = await afc.get_file_contents(f"/PhotoData/Thumbnails/V2/{item['directory']}/{item['filename']}/{tname}")
                outp.write_bytes(data)
                pulled += 1
                ok = True
                break
            except Exception:
                pass
        if not ok:
            failed += 1
            item["thumb_path"] = ""
        if idx % 300 == 0 or idx == len(candidates):
            dt = max(time.time() - t0, 1e-6)
            print(f"  [iOS Thumbs] {idx}/{len(candidates)} (pulled={pulled}, cached={cached}, failed={failed}) @ {pulled/dt:.1f}/s", flush=True)
    return [c for c in candidates if c.get("thumb_path")]


def ingest_ios_usb(year: int, work_dir: Path, excl_albums: set, list_only: bool):
    db_dir = work_dir / ".cache" / "iphone_db"
    db_path = db_dir / "Photos.sqlite"
    if not db_path.exists():
        asyncio.run(pull_ios_db(db_dir))

    tz = local_tz()
    s_cocoa = datetime(year, 1, 1, 0, 0, 0, tzinfo=tz).timestamp() - COCOA_EPOCH
    e_cocoa = datetime(year + 1, 1, 1, 0, 0, 0, tzinfo=tz).timestamp() - COCOA_EPOCH

    conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Auto-detect album-asset join table
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    album_join, album_col, asset_col = None, None, None
    for t in tables:
        if t.startswith("Z_") and t.endswith("ASSETS") and not any(k in t.upper() for k in ("KEYASSETS", "MEMORIES", "SUGGESTIONS")):
            cols = [r[1] for r in cur.execute(f"PRAGMA table_info({t})").fetchall()]
            ac = next((c for c in cols if "ALBUMS" in c.upper()), None)
            asc = next((c for c in cols if "ASSETS" in c.upper()), None)
            if ac and asc:
                album_join, album_col, asset_col = t, ac, asc
                break

    asset_albums = defaultdict(list)
    asset_dup_group = {}
    if album_join:
        for r in cur.execute(f"""
            SELECT j.{asset_col} AS apk, g.Z_PK AS gpk, g.ZKIND AS gkind, g.ZTITLE AS title
            FROM {album_join} j JOIN ZGENERICALBUM g ON g.Z_PK = j.{album_col}
            WHERE COALESCE(g.ZTRASHEDSTATE, 0) = 0 AND g.ZKIND IN (2, 1510)
        """):
            if r["gkind"] == 2 and r["title"]:
                asset_albums[r["apk"]].append(r["title"])
            elif r["gkind"] == 1510:
                asset_dup_group[r["apk"]] = r["gpk"]

    # Check available columns safely
    acols = {r[1] for r in cur.execute("PRAGMA table_info(ZASSET)").fetchall()}
    has_comp = "ZCOMPUTEDASSETATTRIBUTES" in tables and "ZCOMPUTEDATTRIBUTES" in acols
    has_ext = "ZEXTENDEDATTRIBUTES" in tables and "ZEXTENDEDATTRIBUTES" in acols
    has_add = "ZADDITIONALASSETATTRIBUTES" in tables and "ZADDITIONALATTRIBUTES" in acols

    sql = f"""
        SELECT
            a.Z_PK AS pk, a.ZDIRECTORY AS directory, a.ZFILENAME AS filename,
            a.ZDATECREATED AS date_cocoa, a.ZWIDTH AS width, a.ZHEIGHT AS height,
            a.ZKIND AS kind, COALESCE(a.ZKINDSUBTYPE,0) AS kind_subtype,
            COALESCE(a.ZISDETECTEDSCREENSHOT,0) AS is_detected_ss,
            COALESCE(a.ZHIDDEN,0) AS is_hidden, COALESCE(a.ZFAVORITE,0) AS is_favorite,
            COALESCE(a.ZUNIFORMTYPEIDENTIFIER,'') AS uti,
            COALESCE(a.ZOVERALLAESTHETICSCORE,0.0) AS ios_aesthetic
            {", COALESCE(ad.ZIMPORTEDBYBUNDLEIDENTIFIER,'') AS bundle_id, COALESCE(ad.ZIMPORTEDBYDISPLAYNAME,'') AS app_name" if has_add else ", '' AS bundle_id, '' AS app_name"}
            {", COALESCE(ext.ZCAMERAMAKE,'') AS camera_make, COALESCE(ext.ZCAMERAMODEL,'') AS camera_model" if has_ext else ", '' AS camera_make, '' AS camera_model"}
            {", COALESCE(comp.ZFAILURESCORE,0.0) AS ios_failure, COALESCE(comp.ZPLEASANTCOMPOSITIONSCORE,0.0) AS ios_comp, COALESCE(comp.ZPLEASANTLIGHTINGSCORE,0.0) AS ios_lighting, COALESCE(comp.ZSHARPLYFOCUSEDSUBJECTSCORE,0.0) AS ios_sharp" if has_comp else ", 0.0 AS ios_failure, 0.0 AS ios_comp, 0.0 AS ios_lighting, 0.0 AS ios_sharp"}
        FROM ZASSET a
        {"LEFT JOIN ZADDITIONALASSETATTRIBUTES ad ON a.ZADDITIONALATTRIBUTES = ad.Z_PK" if has_add else ""}
        {"LEFT JOIN ZEXTENDEDATTRIBUTES ext ON a.ZEXTENDEDATTRIBUTES = ext.Z_PK" if has_ext else ""}
        {"LEFT JOIN ZCOMPUTEDASSETATTRIBUTES comp ON a.ZCOMPUTEDATTRIBUTES = comp.Z_PK" if has_comp else ""}
        WHERE COALESCE(a.ZTRASHEDSTATE, 0) = 0 AND a.ZDATECREATED >= {s_cocoa} AND a.ZDATECREATED < {e_cocoa}
        ORDER BY a.ZDATECREATED ASC
    """
    rows = cur.execute(sql).fetchall()
    conn.close()

    album_counts = Counter()
    stats = Counter()
    prelim, rejected = [], []

    for r in rows:
        d = dict(r)
        stats["total_year_all"] += 1
        if d["kind"] != 0:
            stats["drop_video"] += 1
            continue
        stats["total_year_photos"] += 1
        ts = d["date_cocoa"] + COCOA_EPOCH
        d["source_type"] = "ios-usb"
        d["timestamp"] = ts
        d["datetime_str"] = datetime.fromtimestamp(ts, tz).strftime("%Y-%m-%d %H:%M:%S")
        d["albums"] = asset_albums.get(d["pk"], [])
        for al in d["albums"]:
            album_counts[al] += 1
        d["has_camera_exif"] = bool(d["camera_make"] or d["camera_model"])
        d["dup_group"] = asset_dup_group.get(d["pk"])

        w, h = int(d["width"] or 0), int(d["height"] or 0)
        min_s = min(w, h)
        ratio = max(w, h) / max(min_s, 1) if min_s > 0 else 99.0
        uti = d["uti"].lower()
        albums_lower = {a.lower() for a in d["albums"]}

        reason = None
        if d["is_hidden"]:
            reason = "L0_hidden"
        elif d["kind_subtype"] == 10:
            reason = "L0_system_screenshot"
        elif d["is_detected_ss"] == 1:
            reason = "L0_ios_detected_screenshot"
        elif d["bundle_id"] in DEFAULT_EXCLUDED_BUNDLES:
            reason = f"L0_excluded_app:{d['app_name'] or d['bundle_id']}"
        elif albums_lower & excl_albums:
            reason = f"L0_excluded_album:{','.join(sorted(albums_lower & excl_albums))}"
        elif min_s < 400:
            reason = "L0_tiny_resolution"
        elif not d["has_camera_exif"] and ratio >= 2.25:
            reason = "L0_long_image_no_exif"
        elif not d["has_camera_exif"] and h > w and (2.05 <= ratio <= 2.25):
            reason = "L0_phone_screen_ratio_no_exif"
        elif not d["has_camera_exif"] and "png" in uti:
            reason = "L0_png_no_exif"
        elif "webp" in uti or "gif" in uti:
            reason = "L0_webp_or_gif"

        if reason:
            stats[reason.split(":")[0]] += 1
            rejected.append({"pk": d["pk"], "filename": d["filename"], "reason": reason})
        else:
            prelim.append(d)

    # Deduplicate iOS kind=1510 groups
    groups, singles = defaultdict(list), []
    for it in prelim:
        if it["dup_group"] is not None:
            groups[it["dup_group"]].append(it)
        else:
            singles.append(it)
    kept = list(singles)
    for g, items in groups.items():
        items.sort(key=lambda x: (x["is_favorite"], int(x["has_camera_exif"]), x["ios_aesthetic"], (x["width"] or 0) * (x["height"] or 0)), reverse=True)
        kept.append(items[0])
        for dup in items[1:]:
            stats["L0_ios_exact_dup"] += 1
            rejected.append({"pk": dup["pk"], "filename": dup["filename"], "reason": f"L0_ios_exact_dup:{g}"})

    kept.sort(key=lambda x: x["timestamp"])
    stats["L0_kept"] = len(kept)

    print(f"=== iOS USB {year} Inventory ===")
    print(f"  Total items={stats['total_year_all']}, photos={stats['total_year_photos']}, videos={stats['drop_video']}")
    print("  Albums with photos in target year:", dict(album_counts.most_common(30)))
    print("  Layer 0 filter stats:", dict(sorted(stats.items())))

    if list_only:
        return None, None, None

    kept = asyncio.run(pull_ios_thumbs(kept, work_dir / ".cache" / "thumbs"))
    stats["L1_thumbs_ready"] = len(kept)
    return kept, rejected, dict(stats)


# ==================== SOURCE 2: Android ADB MediaStore ====================
def ingest_android_adb(year: int, work_dir: Path, excl_albums: set, list_only: bool):
    tz = local_tz()
    s_ms = int(datetime(year, 1, 1, 0, 0, 0, tzinfo=tz).timestamp() * 1000)
    e_ms = int(datetime(year + 1, 1, 1, 0, 0, 0, tzinfo=tz).timestamp() * 1000)

    # Check adb device
    chk = subprocess.run(["adb", "devices"], capture_output=True, text=True)
    if chk.returncode != 0:
        raise RuntimeError("adb not found or failed. Install Android Platform Tools (brew install android-platform-tools).")
    print("ADB devices:\n" + chk.stdout.strip(), flush=True)

    proj = "_id:_data:bucket_display_name:datetaken:date_modified:width:height:mime_type:is_favorite:is_trashed"
    cmd = ["adb", "shell", "content", "query", "--uri", "content://media/external/images/media", "--projection", proj]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)

    # Parse `Row: 0 _id=123, _data=/storage/..., ...`
    rows = []
    for line in res.stdout.splitlines():
        if not line.startswith("Row:"):
            continue
        kv = {}
        for part in re.split(r",\s+(?=[a-zA-Z0-9_]+=)", line.split(" ", 2)[2]):
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k.strip()] = v.strip()
        rows.append(kv)

    album_counts = Counter()
    stats = Counter()
    kept, rejected = [], []

    for kv in rows:
        if kv.get("is_trashed", "0") not in ("0", "NULL", ""):
            continue
        dt_ms = int(kv["datetaken"]) if kv.get("datetaken", "").isdigit() else 0
        if dt_ms == 0 and kv.get("date_modified", "").isdigit():
            dt_ms = int(kv["date_modified"]) * 1000
        if not (s_ms <= dt_ms < e_ms):
            continue

        stats["total_year_photos"] += 1
        pk = int(kv.get("_id", len(kept) + len(rejected) + 1))
        rpath = kv.get("_data", "")
        fname = Path(rpath).name
        bucket = kv.get("bucket_display_name", "") or Path(rpath).parent.name
        album_counts[bucket] += 1
        w = int(kv["width"]) if kv.get("width", "").isdigit() else 0
        h = int(kv["height"]) if kv.get("height", "").isdigit() else 0
        mime = (kv.get("mime_type") or "").lower()
        is_fav = 1 if kv.get("is_favorite") == "1" else 0
        # Camera folder heuristic before EXIF read
        likely_cam = bucket.lower() in ("camera", "dcim", "相机", "open camera", "raw")

        min_s = min(w, h) if (w and h) else 999
        ratio = max(w, h) / max(min_s, 1) if (w and h) else 1.0

        reason = None
        if bucket.lower() in excl_albums or any(ex in rpath.lower() for ex in ("/screenshots/", "/screenrecordings/")):
            reason = f"L0_excluded_album:{bucket}"
        elif SCREENSHOT_FILENAME_RE.match(fname):
            reason = "L0_screenshot_filename"
        elif min_s < 400:
            reason = "L0_tiny_resolution"
        elif not likely_cam and ratio >= 2.25:
            reason = "L0_long_image"
        elif not likely_cam and h > w and (2.05 <= ratio <= 2.25):
            reason = "L0_phone_screen_ratio"
        elif not likely_cam and ("png" in mime or fname.lower().endswith(".png")):
            reason = "L0_png_non_camera"
        elif "webp" in mime or "gif" in mime:
            reason = "L0_webp_or_gif"

        ts = dt_ms / 1000.0
        if reason:
            stats[reason.split(":")[0]] += 1
            rejected.append({"pk": pk, "filename": fname, "album": bucket, "reason": reason})
        else:
            kept.append({
                "pk": pk,
                "source_type": "android-adb",
                "remote_path": rpath,
                "filename": fname,
                "albums": [bucket],
                "app_name": bucket,
                "bundle_id": "",
                "timestamp": ts,
                "datetime_str": datetime.fromtimestamp(ts, tz).strftime("%Y-%m-%d %H:%M:%S"),
                "width": w,
                "height": h,
                "is_favorite": is_fav,
                "has_camera_exif": likely_cam,
                "camera_make": "",
                "camera_model": "",
                "ios_aesthetic": 0.0,
            })

    stats["L0_kept"] = len(kept)
    print(f"=== Android ADB {year} Inventory ===")
    print(f"  Total {year} photos={stats['total_year_photos']}, Layer 0 kept={len(kept)}")
    print("  Albums (bucket_display_name):", dict(album_counts.most_common(30)))
    if list_only:
        return None, None, None

    # Pull candidate images to temp staging, read real EXIF, create 640px thumb, delete temp full-res to save disk!
    thumb_dir = work_dir / ".cache" / "thumbs"
    tmp_dir = work_dir / ".cache" / "adb_tmp"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    final_kept = []
    for idx, it in enumerate(kept, 1):
        out_thumb = thumb_dir / f"{it['pk']}_{it['filename']}.jpg"
        it["thumb_path"] = str(out_thumb)
        if out_thumb.exists() and out_thumb.stat().st_size > 1000:
            final_kept.append(it)
            continue
        tmp_f = tmp_dir / f"{it['pk']}_{it['filename']}"
        r = subprocess.run(["adb", "pull", it["remote_path"], str(tmp_f)], capture_output=True)
        if r.returncode == 0 and tmp_f.exists():
            _, has_cam, mk, md, rw, rh = parse_exif_info(tmp_f)
            it["has_camera_exif"] = has_cam or it["has_camera_exif"]
            it["camera_make"] = mk
            it["camera_model"] = md
            if rw and rh:
                it["width"], it["height"] = rw, rh
            if make_640_thumb(tmp_f, out_thumb):
                final_kept.append(it)
            try:
                tmp_f.unlink()
            except Exception:
                pass
        if idx % 100 == 0 or idx == len(kept):
            print(f"  [Android Thumbs] {idx}/{len(kept)} processed", flush=True)

    stats["L1_thumbs_ready"] = len(final_kept)
    return final_kept, rejected, dict(stats)


# ==================== SOURCE 3: Local Folder ====================
def ingest_folder(input_dir: Path, year: int, work_dir: Path, excl_albums: set, list_only: bool):
    tz = local_tz()
    s_ts = datetime(year, 1, 1, 0, 0, 0, tzinfo=tz).timestamp()
    e_ts = datetime(year + 1, 1, 1, 0, 0, 0, tzinfo=tz).timestamp()

    album_counts = Counter()
    stats = Counter()
    kept, rejected = [], []
    pk_seq = 0

    for root, _, files in os.walk(input_dir):
        folder_name = Path(root).name
        rel_parts = [p.lower() for p in Path(root).relative_to(input_dir).parts] if Path(root) != input_dir else []
        for fn in sorted(files):
            p = Path(root) / fn
            if p.suffix.lower() not in IMAGE_EXTS or fn.startswith("."):
                continue
            ts, has_cam, mk, md, w, h = parse_exif_info(p)
            if ts is None or not (s_ts <= ts < e_ts):
                continue
            pk_seq += 1
            stats["total_year_photos"] += 1
            album_counts[folder_name] += 1

            min_s = min(w, h)
            ratio = max(w, h) / max(min_s, 1) if min_s > 0 else 99.0
            reason = None
            if any(part in excl_albums for part in rel_parts) or folder_name.lower() in excl_albums:
                reason = f"L0_excluded_folder:{folder_name}"
            elif SCREENSHOT_FILENAME_RE.match(fn):
                reason = "L0_screenshot_filename"
            elif min_s < 400:
                reason = "L0_tiny_resolution"
            elif not has_cam and ratio >= 2.25:
                reason = "L0_long_image_no_exif"
            elif not has_cam and h > w and (2.05 <= ratio <= 2.25):
                reason = "L0_phone_screen_ratio_no_exif"
            elif not has_cam and p.suffix.lower() == ".png":
                reason = "L0_png_no_exif"
            elif p.suffix.lower() == ".webp":
                reason = "L0_webp"

            if reason:
                stats[reason.split(":")[0]] += 1
                rejected.append({"pk": pk_seq, "filename": fn, "folder": folder_name, "reason": reason})
            else:
                kept.append({
                    "pk": pk_seq,
                    "source_type": "folder",
                    "local_path": str(p.resolve()),
                    "filename": fn,
                    "albums": [folder_name],
                    "app_name": folder_name,
                    "bundle_id": "",
                    "timestamp": ts,
                    "datetime_str": datetime.fromtimestamp(ts, tz).strftime("%Y-%m-%d %H:%M:%S"),
                    "width": w,
                    "height": h,
                    "is_favorite": 0,
                    "has_camera_exif": has_cam,
                    "camera_make": mk,
                    "camera_model": md,
                    "ios_aesthetic": 0.0,
                })

    stats["L0_kept"] = len(kept)
    print(f"=== Folder {year} Inventory ({input_dir}) ===")
    print(f"  Total {year} photos={stats['total_year_photos']}, Layer 0 kept={len(kept)}")
    print("  Subfolders:", dict(album_counts.most_common(30)))
    if list_only:
        return None, None, None

    thumb_dir = work_dir / ".cache" / "thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    final_kept = []
    for it in kept:
        out_t = thumb_dir / f"{it['pk']}_{it['filename']}.jpg"
        it["thumb_path"] = str(out_t)
        if make_640_thumb(Path(it["local_path"]), out_t):
            final_kept.append(it)
    stats["L1_thumbs_ready"] = len(final_kept)
    return final_kept, rejected, dict(stats)


def main():
    ap = argparse.ArgumentParser(description="Layer 0+1 unified photo ingest (iOS USB / Android ADB / Folder).")
    ap.add_argument("--source", choices=["ios-usb", "android-adb", "folder"], required=True)
    ap.add_argument("--input", type=str, default="", help="Required when --source folder")
    ap.add_argument("--year", type=int, default=datetime.now().year)
    ap.add_argument("--work", type=str, required=True, help="Working cache directory")
    ap.add_argument("--exclude-albums", type=str, default="", help="Comma-separated extra album names to exclude")
    ap.add_argument("--keep-albums", type=str, default="", help="Comma-separated album names to remove from default blacklist")
    ap.add_argument("--list-only", action="store_true", help="Only inspect year counts and album names without pulling thumbnails")
    args = ap.parse_args()

    work_dir = Path(args.work).resolve()
    pipe_dir = work_dir / ".cache" / "pipeline"
    pipe_dir.mkdir(parents=True, exist_ok=True)

    excl = set(DEFAULT_EXCLUDED_ALBUMS_LOWER)
    if args.exclude_albums:
        excl |= {x.strip().lower() for x in args.exclude_albums.split(",") if x.strip()}
    if args.keep_albums:
        excl -= {x.strip().lower() for x in args.keep_albums.split(",") if x.strip()}

    if args.source == "ios-usb":
        kept, rej, stats = ingest_ios_usb(args.year, work_dir, excl, args.list_only)
    elif args.source == "android-adb":
        kept, rej, stats = ingest_android_adb(args.year, work_dir, excl, args.list_only)
    else:
        if not args.input:
            raise SystemExit("--input is required when --source folder")
        kept, rej, stats = ingest_folder(Path(args.input).resolve(), args.year, work_dir, excl, args.list_only)

    if not args.list_only:
        (pipe_dir / "stage01_candidates.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1))
        (pipe_dir / "stage01_rejected.json").write_text(json.dumps(rej, ensure_ascii=False, indent=1))
        (pipe_dir / "stage01_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
        print(f"Saved {len(kept)} candidates -> {pipe_dir / 'stage01_candidates.json'}")


if __name__ == "__main__":
    main()
