# 🌈 gradient-moments

> **一行提示词，让 AI 助手直接连接你的 iPhone / 安卓手机或本地相册，自动从几千张照片里筛出年度高品质生活照，生成可直接发微信朋友圈的 9×9（81 张）高清渐变九宫格！**

全程 **100% 本地运行**，不上传任何一张私人照片；自动剔除截屏、微信聊天记录、PPT/电脑屏摄、文档、快递单、二维码、表情包、车牌与隐私信息；导出成片自动剥离全部 EXIF / GPS 元数据。

---

## 一句话直接用（推荐）

把手机用数据线连上电脑（iPhone 点「信任此电脑」，无需爱思助手；安卓开启 USB 调试或直接把相册文件夹拷到电脑），在 **Antigravity / Claude Code / Codex** 等支持 Skill 的 AI 助手里直接发一句：

```text
安装并使用 Github ShizhanQiao/gradient-moments skill，给我生成一张 2026 年从蓝色到红色的 9×9 渐变朋友圈
```

也支持直接指定其他配色或规格：
- `……生成一张 2026 年的渐变朋友圈`（自动贴合你当年真实色域）
- `……生成一张从蓝色到红色 / 从红色到蓝色 / 彩虹 / 暖霞到海蓝的 9×9 渐变朋友圈`
- `……帮我把第 8 张第 3 格换一张备选图`

---

## 手动安装 Skill

```bash
# Antigravity
git clone https://github.com/ShizhanQiao/gradient-moments ~/.gemini/config/skills/gradient-moments

# Claude Code
git clone https://github.com/ShizhanQiao/gradient-moments ~/.claude/skills/gradient-moments

# Codex
git clone https://github.com/ShizhanQiao/gradient-moments ~/.codex/skills/gradient-moments
```

或者使用 `skills` CLI（如已安装 Node.js）：

```bash
npx skills add ShizhanQiao/gradient-moments
```

---

## 核心特性

- **三端照片直读，无需手动挑图上传**
  - **iPhone USB 直连（AFC）**：不依赖爱思助手，直读手机 `Photos.sqlite` 拿到真实相册名、来源 App 与 EXIF，按 ~100 张/秒拉取 640px 缩略图，最后仅按需拉取入选的 81 张原图（省去几十 GB 导出时间与硬盘空间）。
  - **安卓 USB 直连（ADB）**：通过 `adb` 查询系统 `MediaStore`，直接获取相册名（`bucket_display_name`）与拍摄时间。
  - **本地文件夹模式**：Windows / Linux / Mac 通用，直接扫描任意导出的照片目录（子文件夹自动识别为相册名）。
- **「从快到慢」五层漏斗筛选**
  - **Layer 0（纯脚本硬筛，< 1 秒）**：去视频/隐藏/最近删除、系统截屏、iOS 检测截图、黑名单 App/相册（小红书/QQ/抖音/微博/办公/银行/出行/电商/水印相机）、极小图、无 EXIF 超长图与纯 PNG。
  - **Layer 1（缩略图拉取）**：仅拉 640px 缩略图用于本地分析。
  - **Layer 2 & 3（双引擎轻量本地筛选 + 同场景去重）**：
    - **macOS 15+ 默认走 `mac-vision` 加速引擎**：Apple Vision 原生 5 合 1（二维码 + `isUtility` 实用图/审美分 + 1000 类场景 + OCR 隐私正则 + FeaturePrint）+ `MobileCLIP` 语义复核。
    - **Windows / Linux / 安卓链路走 `cross-platform` 引擎**：零 Apple 依赖，`OpenCV + zxing-cpp + dHash + 单次 MobileCLIP（语义过滤 + CLIP-IQA 审美打分 + 512 维向量去重）+ 条件 RapidOCR (ONNX PP-OCRv4)`。
  - **Layer 4（OKLab 全局最优渐变匹配）**：彩度+中心加权提取感知均匀的 OKLab 主色，`linear_sum_assignment` 联合优化色彩匹配度与审美分，并内置同日 / 30 分钟防重事件约束 + 2-opt 邻接平滑。
  - **Step 5（高清隐私二次复查 + 智能裁切 + 双版输出）**：仅拉入选照片原图，复查二维码/身份证/手机号/银行卡/车牌（命中自动替换同色系备选图），人脸/显著性智能 1:1 裁切，导出 **100% 原色版 (`moments_raw/`)**、**轻度调色版 (`moments_harmonized/`)** 和 **本地交互审核台 (`review.html`)**。

---

## 环境依赖

- Python 3.10+ 与 [`uv`](https://docs.astral.sh/uv/)（脚本均通过 `uv run --with ...` 自动隔离依赖，无需手动配环境）
- 若使用安卓直连，需安装 `adb`（Android Platform Tools）
- 中国大陆网络首次下载 `MobileCLIP` 模型时，建议在命令前加 `HF_ENDPOINT=https://hf-mirror.com`

---

## 项目结构

```text
gradient-moments/
├── SKILL.md                   # Agent Skill 说明与完整执行规范
├── scripts/
│   ├── ingest.py              # Layer 0+1：iPhone USB / 安卓 ADB / 本地文件夹统一接入与脚本硬筛
│   ├── screen.py              # Layer 2+3：双引擎筛选（mac-vision / cross-platform）与同场景去重
│   ├── match_and_render.py    # Layer 4+5：OKLab 主色、全局最优渐变匹配、高清隐私复查与渲染
│   └── swap_slot.py           # 单格一键替换与秒级重渲染
└── src/
    ├── vision_screen.m        # macOS Apple Vision 5 合 1 原生加速源码
    └── vision_crop_and_qa.m   # macOS Apple Vision 高清复查与人脸/显著性裁切源码
```

---

## 隐私与安全声明

- 所有数据库读取、缩略图分析、模型推理、隐私正则扫描与拼图渲染**全部在本机离线完成**（除首次从 HuggingFace 下载开源 `MobileCLIP` 模型权重外无任何外网传输）。
- 导出给微信朋友圈的全部成片均自动剥离 EXIF 拍摄信息与 GPS 地理位置。
- 自动隐私检测无法保证 100% 零漏检，发布前请务必在生成的 `output/review.html` 中人工目检一遍；如有想换的格子，直接用 `swap_slot.py` 一键替换。

## License

[MIT](./LICENSE)
