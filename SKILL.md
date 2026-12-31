---
name: gradient-moments
description: 从手机（iPhone USB / 安卓 ADB）或本地相册文件夹，自动筛选指定年份的高品质生活照，排除截屏、工作屏摄、文档、表情包、二维码、车牌和隐私信息，按审美打分与 OKLab 颜色全局最优匹配，生成可直接发微信朋友圈的 9 张高清渐变拼图（默认 9×9=81 张，支持蓝到红、红到蓝、彩虹、暖到冷等自定义渐变）及本地交互审核台。适用于用户要求「渐变朋友圈 / 年度九宫格 / 9×9 渐变 / 从手机自动选照片拼渐变图 / 筛选年度照片做拼图 / 安装并使用 ShizhanQiao/gradient-moments」的场景，跨平台支持 macOS（Apple Vision 加速）和 Windows/Linux/安卓链路（OpenCV + ZXing + RapidOCR + MobileCLIP）。
---

# 年度渐变朋友圈（`gradient-moments`）

全程本地运行，不上传任何私人照片，导出成片自动剥离 EXIF / GPS。

支持两套「从快到慢」漏斗筛选引擎：
- **`mac-vision`（macOS 15+ 默认加速引擎）**：Apple Vision 原生 5 合 1（二维码 + `isUtility`/审美 + 1000 类场景 + OCR + FeaturePrint）+ `MobileCLIP` 语义复核。
- **`cross-platform`（安卓 / Windows / Linux 通用引擎）**：零 Apple 依赖，`OpenCV + zxing-cpp + dHash + 单次 MobileCLIP（语义 + CLIP-IQA 审美 + 512 维去重）+ 条件 RapidOCR (ONNX PP-OCRv4) + OpenCV 智能裁切`。

下文用 `$S` 指代本 Skill 所在目录（常见安装路径：Antigravity `~/.gemini/config/skills/gradient-moments`、Claude Code `~/.claude/skills/gradient-moments`、Codex `~/.codex/skills/gradient-moments`，或当前工作区 `.agents/skills/gradient-moments`）。

---

## 执行前向用户确认 3 件事（若用户未说明）

1. **照片来源**：
   - **iPhone USB 直连**（无需爱思助手/iTunes 导出，数据线连电脑并在手机上点「信任此电脑」即可）
   - **安卓手机 USB 直连**（开启 USB 调试并安装 `adb`）
   - **本地文件夹**（例如把手机 `DCIM/`、`Pictures/` 拷到电脑后的目录）
2. **目标年份与规格**：默认当年、`9×9`（9 张朋友圈图 × 每张 3×3 格 = 共 81 张；也支持 `6×6=36`、`12×12=144`、`27×27=729`）。
3. **渐变配色方向**：默认 `auto` 自动贴合当年真实色域；也可指定 `blue-to-red`（蓝→红）、`red-to-blue`（红→蓝）、`rainbow`（斜向彩虹）、`warm-to-cool`（左暖右冷光谱）、`sunset-to-ocean`（四角暖霞到海蓝）。

---

## 漏斗流程（从快到慢）

1. **Layer 0（纯脚本硬筛，< 1 秒）**：只留目标年份照片；排除视频/隐藏/最近删除、系统截屏与 iOS 检测截图、黑名单相册/来源 App（小红书/QQ/抖音/微博/飞书/企微/钉钉/银行/支付宝/美团/电商/水印相机）、极小图、无 EXIF 超长图/纯 PNG、系统精确重复项。
2. **Layer 1（640px 缩略图拉取）**：iPhone 走 USB AFC 拉 640px `Thumbnails/V2`（~100 张/秒）；安卓走 `adb` 读 `MediaStore` 相册名并本地缩成 640px；本地文件夹直接生成缩略图。绝不先拉几十 GB 原图。
3. **Layer 2（轻量本地硬排除）**：二维码/条码拦截、实用记录图/白底文档/电脑屏幕过滤、文字占比与隐私正则（身份证/手机号/银行卡/车牌/验证码/发票/合同/聊天时间）。
4. **Layer 3（轻量语义精筛 + 同场景去重）**：`MobileCLIP` 筛掉剩余海报/广告/表情包/屏摄/地库车/杂物，并用向量距离做连拍与同场景去重。
5. **Layer 4（审美打分 + OKLab 颜色全局匹配）**：中心+彩度加权提取 OKLab 主色，用 `linear_sum_assignment`（带同日/30 分钟防重事件约束）+ 2-opt 邻接平滑选出最优组合。
6. **Step 5（按需拉原图 + 高清隐私复查 + 渲染）**：仅拉入选照片的原图，做高清二次隐私检测（命中自动替换同色系备选图）、人脸/显著性智能 1:1 裁切、剥离 EXIF/GPS，输出 **原色版 (`moments_raw/`)**、**轻度调色版 (`moments_harmonized/`)** 和 **交互审核台 (`review.html`)**。

---

## 运行命令

> 环境依赖 [`uv`](https://docs.astral.sh/uv/)（自动隔离管理依赖，不污染系统 Python）。中国大陆网络若首次下载 `MobileCLIP` 权重较慢，可在命令前加 `HF_ENDPOINT=https://hf-mirror.com`。

### 第 1 步：探测照片与相册名（推荐先跑一遍给用户确认）

```bash
# iPhone USB 直连
uv run --with pymobiledevice3 --with pillow --with pillow-heif \
  python3 "$S/scripts/ingest.py" --source ios-usb --year 2026 --work ./work --list-only

# 安卓手机 USB（需已安装 adb 且开启 USB 调试）
uv run --with pillow --with pillow-heif \
  python3 "$S/scripts/ingest.py" --source android-adb --year 2026 --work ./work --list-only

# 本地文件夹（Windows / Linux / Mac 通用）
uv run --with pillow --with pillow-heif \
  python3 "$S/scripts/ingest.py" --source folder --input /path/to/photos --year 2026 --work ./work --list-only
```

### 第 2 步：执行 Layer 0 + Layer 1（硬筛 + 拉 640px 缩略图）

去掉 `--list-only` 运行（可用 `--exclude-albums "工作,素材"` 或 `--keep-albums "小红书"` 微调相册规则）：

```bash
uv run --with pymobiledevice3 --with pillow --with pillow-heif \
  python3 "$S/scripts/ingest.py" --source ios-usb --year 2026 --work ./work
```

### 第 3 步：执行 Layer 2 + Layer 3（自动选引擎或手动指定）

```bash
# --engine auto：macOS 15+ 自动走 mac-vision；Windows/Linux 自动走 cross-platform
# 也可显式传 --engine cross-platform 或 --engine mac-vision
uv run --with opencv-python-headless --with zxing-cpp --with rapidocr-onnxruntime \
  --with torch --with open-clip-torch --with timm --with numpy --with scipy --with pillow --with pillow-heif \
  python3 "$S/scripts/screen.py" --work ./work --engine auto
```

### 第 4 步：执行 Layer 4 + Step 5（颜色全局匹配 + 按需拉原图 + 高清复查 + 渲染）

```bash
uv run --with pymobiledevice3 --with opencv-python-headless --with zxing-cpp --with rapidocr-onnxruntime \
  --with numpy --with scipy --with pillow --with pillow-heif \
  python3 "$S/scripts/match_and_render.py" \
    --work ./work \
    --out ./output \
    --grid 9 \
    --gradient auto \
    --harmonize 0.30
```

参数说明：
- `--grid`：总网格边长（必须为 3 的倍数）。`9` = 9×9（每张朋友圈图 3×3，共 81 张，默认）；`6` = 36 张；`12` = 144 张；`27` = 729 张。
- `--gradient`：`auto` | `blue-to-red` | `red-to-blue` | `rainbow` | `warm-to-cool` | `sunset-to-ocean`。
- `--harmonize`：轻度调色版强度，默认 `0.30`（`moments_raw/` 始终保持 100% 原色）。

### 第 5 步：必做视觉复查 & 一键换格

**交付前必须查看 `output/moments_harmonized/wechat_preview.jpg` 与 `output/moments_raw/wechat_preview.jpg`**，确认：
1. 零截屏、零聊天记录、零 PPT/文档、零二维码与车牌隐私；
2. 无明显同场景重复图、人物主体未被裁切；
3. 渐变过渡自然。

若发现个别格子不理想（如偶现车牌/路牌/杂物），直接用 `swap_slot.py` 一键替换并重渲：

```bash
uv run --with pymobiledevice3 --with opencv-python-headless --with numpy --with scipy --with pillow --with pillow-heif \
  python3 "$S/scripts/swap_slot.py" --work ./work --out ./output --tile 8 --cell 3 --backup 1 --harmonize 0.30
```

---

## 输出目录

- `output/moments_harmonized/tile_1.jpg` ～ `tile_9.jpg`：轻度调色版，按序号 1→9 直接发微信朋友圈（`2172×2172`，无 EXIF/GPS）。
- `output/moments_raw/tile_1.jpg` ～ `tile_9.jpg`：100% 原色版。
- `output/*/wechat_preview.jpg`：微信朋友圈九宫格真实间距模拟预览图。
- `output/review.html`：本地交互审核台（逐格查看元数据与同色系 Top 4 备选图）。

确认满意、不再换图后，可删除 `./work/.cache/` 释放缓存空间。
