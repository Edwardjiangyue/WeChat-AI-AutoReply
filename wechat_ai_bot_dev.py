import os
import sys
import time
import random
import json
import re
import hashlib
import ctypes
from ctypes import wintypes
import numpy as np
from PIL import Image, ImageGrab
import requests
import pyperclip
from rapidocr_onnxruntime import RapidOCR

try:
    import knowledge_base as kb_engine
except Exception:
    kb_engine = None

try:
    import media_vision as mv_engine
except Exception:
    mv_engine = None

# =============================================================================
# 0. WIN32 API DEFINITIONS & DESKTOP BINDING
# =============================================================================
user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
shcore = ctypes.windll.shcore
kernel32 = ctypes.windll.kernel32

try:
    shcore.SetProcessDpiAwareness(2) # Per-monitor DPI aware
except Exception:
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass

def ensure_default_desktop():
    try:
        h_desk = user32.OpenDesktopW("Default", 0, False, 0x01FF)
        if h_desk:
            user32.SetThreadDesktop(h_desk)
            user32.CloseDesktop(h_desk)
    except Exception:
        pass

ensure_default_desktop()

# =============================================================================
# 1. CONSTANTS & SYSTEM PATHS
# =============================================================================
if getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG_FILE = os.path.join(BASE_DIR, "wechat_config_dev.json")
CONVO_MAP_FILE = os.path.join(BASE_DIR, "wechat_convo_map.json")
PID_FILE = os.path.join(BASE_DIR, "wechat_bot_dev.pid")
LOG_FILE = os.path.join(BASE_DIR, "wechat_bot_dev.log")

try:
    if sys.stdout:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if sys.stderr:
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

def log(msg):
    timestamp = time.strftime("[%Y-%m-%d %H:%M:%S]")
    line = f"{timestamp} {msg}"
    try:
        print(line, flush=True)
    except Exception:
        try:
            print(line.encode("gbk", errors="ignore").decode("gbk"), flush=True)
        except Exception:
            pass
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass

OFFSCREEN_HIDE_COORD = -3000
_THROTTLE_LAST_TS = {}
_LAST_WAKE_TRY = 0.0

def log_throttled(key, msg, interval=8.0):
    """限频日志：主循环 0.5s 一轮，异常提示不能刷屏。"""
    now_ts = time.time()
    if now_ts - _THROTTLE_LAST_TS.get(key, 0.0) >= interval:
        _THROTTLE_LAST_TS[key] = now_ts
        log(msg)

def ensure_renderable_window(hwnd):
    """
    抓图前置检查：确保微信窗口处于可被渲染的状态。

    【硬约束】这里绝不移动、绝不缩放微信窗口。
    微信 4.x 是 per-monitor DPI aware，把窗口搬到不在任何显示器上的坐标（如 -3000,-3000）
    会触发它的 DPI 上下文切换与自我收缩：实测同一个窗口先后给出 1674x1336、2082x1420、
    893x901 三种互相矛盾的几何值，抓图尺寸与布局参数随之错乱，点击坐标整体偏掉，
    表现就是日志一直重复「正在锁定切入」却永远切不过去，用户还会看到微信窗口被缩得很小。
    因此这里只做两件事：最小化就还原、隐藏就显示（每 60 秒最多尝试一次，不与用户抢窗口），
    位置与尺寸一律保持用户自己的设置。
    """
    global _LAST_WAKE_TRY
    try:
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE：仅从最小化还原，不改尺寸与位置
            time.sleep(0.15)
        if not user32.IsWindowVisible(hwnd):
            now_ts = time.time()
            if now_ts - _LAST_WAKE_TRY >= 60.0:
                _LAST_WAKE_TRY = now_ts
                user32.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE：显示但不抢焦点、不改几何
                time.sleep(0.15)
                log("👻 [窗口唤醒] 微信主窗口原先被隐藏/最小化，已静默还原（未改动窗口位置与大小）")
        ok = bool(user32.IsWindowVisible(hwnd)) and not user32.IsIconic(hwnd)
        if not ok:
            log_throttled("wx_not_renderable",
                          "⚠️ [窗口不可抓] 微信主窗口处于隐藏/最小化状态，抓不到画面。"
                          "请打开微信主窗口（收进托盘时守护进程无法识别消息）", 20.0)
        return ok
    except Exception as e:
        log_throttled("ensure_visible_err", f"⚠️ [窗口状态检查异常] {e}")
        return False

def init_ocr():
    models_dir = os.path.join(BASE_DIR, "models")
    if not os.path.exists(models_dir):
        models_dir = os.path.join(BASE_DIR, "_internal", "models")
    
    det_model = os.path.join(models_dir, "ch_PP-OCRv4_det_infer.onnx")
    cls_model = os.path.join(models_dir, "ch_ppocr_mobile_v2.0_cls_infer.onnx")
    rec_model = os.path.join(models_dir, "ch_PP-OCRv4_rec_infer.onnx")
    
    if os.path.exists(det_model) and os.path.exists(rec_model):
        try:
            return RapidOCR(det_model_path=det_model, cls_model_path=cls_model, rec_model_path=rec_model)
        except Exception:
            pass
    return RapidOCR()

# Initialize local neural network OCR engine
ocr_engine = init_ocr()

# =============================================================================
# 2. CONFIGURATION & STATE MANAGEMENT
# =============================================================================
LAST_PROCESSED_SIGNATURE = {}
# 首次打开每个会话时保存已读内容，直到处理完第一批未读消息。
STARTUP_HISTORY = {}
STARTUP_UNREAD = set()
API_CONVERSATION_HISTORY = {}
LAST_CLICKED_CANDIDATE_TIME = {}
SEND_FAIL_RETRY = {}          # {签名: (失败次数, 最后失败时间)} 带退避，防同一消息高频重试
PENDING_REPLY_CACHE = {}      # {好友: (签名, 已生成回复)} 发送失败时复用，避免重复调用大模型
SEND_RETRY_GAP_SECONDS = 8.0  # 同一消息发送失败后的退避间隔（秒）
LAST_CHAT_HASH = None
LAST_SIDEBAR_HASH = None
LAST_HEADER_HASH = None
LAST_FULL_SCAN_TIME = 0
LAST_LAYOUT_KEY = None
LAST_HEADER_OCR = None
LAST_SIDEBAR_OCR = None
LAST_CHAT_OCR = None
_LAST_CALIBRATED_LOG_KEY = None

def reset_scan_caches(chat_only=False):
    """重置分轨像素哨兵与 ROI OCR 缓存，确保切窗或语音转写后下周期必触发新鲜识别"""
    global LAST_CHAT_HASH, LAST_SIDEBAR_HASH, LAST_HEADER_HASH, LAST_FULL_SCAN_TIME
    global LAST_HEADER_OCR, LAST_SIDEBAR_OCR, LAST_CHAT_OCR
    LAST_CHAT_HASH = None
    LAST_CHAT_OCR = None
    LAST_FULL_SCAN_TIME = 0
    if not chat_only:
        LAST_SIDEBAR_HASH = None
        LAST_HEADER_HASH = None
        LAST_SIDEBAR_OCR = None
        LAST_HEADER_OCR = None

def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "whitelist_mode": True,
        "whitelist": ["好友A", "好友B"],
        "blacklist": ["文件传输助手", "微信团队", "订阅号", "公众号", "服务号"],
        "ai_engine": "openai_api",
        "openai_api": {
            "api_key": "",
            "api_base": "https://api.xiaomimimo.com/v1",
            "model": "mimo-v2.6-flash",
            "temperature": 0.7
        },
        "system_prompt": "你现在是微信账号的主人（真实本人）。请以我（主人本人）的第一人称、自然口语、亲切随和的日常语气直接回复微信好友的消息。就像我本人在用手机打字聊天一样自然。严禁透露任何AI、机器人或助理身份，严禁使用客套机械的客服腔，严禁输出任何解释或markdown格式，直接输出我回复的那句话。",
        "reply_delay_seconds": 0.0,
        "ignored_keywords": ["按住鼠标", "语音输入文字", "按住说话", "按Enter发送", "发送(S)"],
        "friend_personas": {}
    }

def load_convo_map():
    if os.path.exists(CONVO_MAP_FILE):
        try:
            with open(CONVO_MAP_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

_CFG_WARNED = set()

def cfg_float(dct, key, default):
    """健壮读取数字配置项：非法/缺失时回退默认值，每个键只告警一次防刷屏"""
    try:
        return float(dct.get(key, default))
    except Exception:
        if key not in _CFG_WARNED:
            _CFG_WARNED.add(key)
            log(f"⚠️ [配置项无效] {key} 不是合法数字，已回退默认值 {default}")
        return float(default)

# =============================================================================
# 3. DPI & PHYSICAL LAYOUT ENGINE (WINDOW-SIZE INVARIANT)
# =============================================================================
def get_dpi_scale():
    try:
        hdc = user32.GetDC(0)
        log_w = gdi32.GetDeviceCaps(hdc, 8)  # HORZRES
        phys_w = gdi32.GetDeviceCaps(hdc, 118) # DESKTOPHORZRES
        user32.ReleaseDC(0, hdc)
        scale = phys_w / float(log_w)
        return scale if scale > 0 else 1.0
    except Exception:
        return 1.0

def _find_vertical_divider(arr_rgb, x_min, x_max, y_min, y_max, fallback_x):
    """基于垂直连续灰度边缘投影精准定位 1px 竖向分割线（兼容浅色/深色主题与步进色块边界）"""
    H, W = arr_rgb.shape[:2]
    x_min = max(2, int(x_min))
    x_max = min(W - 3, int(x_max))
    y_min = max(0, int(y_min))
    y_max = min(H, int(y_max))
    if x_max - x_min < 8 or y_max - y_min < 60:
        return None

    step_y = 4 if (y_max - y_min) >= 320 else 2
    sub = arr_rgb[y_min:y_max:step_y, x_min - 1:x_max + 2]
    g = (
        sub[:, :, 0].astype(np.int16) * 3
        + sub[:, :, 1].astype(np.int16) * 6
        + sub[:, :, 2].astype(np.int16) * 1
    ) // 10
    left_diff = np.abs(g[:, 1:-1] - g[:, :-2])
    right_diff = np.abs(g[:, 2:] - g[:, 1:-1])
    step_diff = np.abs(g[:, 2:] - g[:, :-2])
    edge = np.maximum(np.maximum(left_diff, right_diff), step_diff)
    continuity = np.mean(edge >= 4, axis=0)
    col_std = np.std(g[:, 1:-1], axis=0)
    mean_edge = np.mean(edge, axis=0)

    valid = (continuity >= 0.72) & (col_std <= 24.0)
    if not np.any(valid):
        return None

    xs = np.arange(x_min, x_max + 1, dtype=np.float32)
    scores = (
        continuity * 100.0
        - col_std * 0.35
        + np.minimum(mean_edge, 30.0) * 0.45
        - np.abs(xs - float(fallback_x)) / float(max(1, W)) * 6.0
    )
    scores = np.where(valid, scores, -1e9)
    return int(x_min + int(np.argmax(scores)))

def _find_horizontal_divider(arr_rgb, x_min, x_max, y_min, y_max, fallback_y):
    """基于水平连续灰度边缘投影精准定位 1px 横向分割线（兼容浅色/深色主题与高分屏）"""
    H, W = arr_rgb.shape[:2]
    x_min = max(0, int(x_min))
    x_max = min(W, int(x_max))
    y_min = max(2, int(y_min))
    y_max = min(H - 3, int(y_max))
    if x_max - x_min < 80 or y_max - y_min < 8:
        return None

    step_x = 4 if (x_max - x_min) >= 320 else 2
    sub = arr_rgb[y_min - 1:y_max + 2, x_min:x_max:step_x]
    g = (
        sub[:, :, 0].astype(np.int16) * 3
        + sub[:, :, 1].astype(np.int16) * 6
        + sub[:, :, 2].astype(np.int16) * 1
    ) // 10
    top_diff = np.abs(g[1:-1, :] - g[:-2, :])
    bot_diff = np.abs(g[2:, :] - g[1:-1, :])
    step_diff = np.abs(g[2:, :] - g[:-2, :])
    edge = np.maximum(np.maximum(top_diff, bot_diff), step_diff)
    continuity = np.mean(edge >= 4, axis=1)
    row_std = np.std(g[1:-1, :], axis=1)
    mean_edge = np.mean(edge, axis=1)

    valid = (continuity >= 0.72) & (row_std <= 20.0)
    if not np.any(valid):
        return None

    ys = np.arange(y_min, y_max + 1, dtype=np.float32)
    scores = (
        continuity * 100.0
        - row_std * 0.35
        + np.minimum(mean_edge, 30.0) * 0.45
        - np.abs(ys - float(fallback_y)) / float(max(1, H)) * 6.0
    )
    scores = np.where(valid, scores, -1e9)
    return int(y_min + int(np.argmax(scores)))

def detect_wechat_dividers(arr_rgb, base_layout):
    """
    微信视觉分割线自动校准引擎（纯 NumPy，<2ms，零新增依赖）：
    自动定位 chat_start_x / sidebar_w / header_h / input_h 真实像素位置，
    完美适配手动拖拽分隔条、超宽屏/最大化及 200% DPI 场景；任意边界不达标即自动回退原比例。
    """
    global _LAST_CALIBRATED_LOG_KEY
    if arr_rgb is None or not isinstance(arr_rgb, np.ndarray) or arr_rgb.ndim != 3:
        return base_layout
    H, W = arr_rgb.shape[:2]
    if W < 500 or H < 400 or W != base_layout["total_w_px"] or H != base_layout["total_h_px"]:
        return base_layout

    sidebar_w = int(base_layout["sidebar_w"])
    chat_start_x = int(base_layout["chat_start_x"])
    header_h = int(base_layout["header_h"])
    input_h = int(base_layout["input_h"])
    calibrated_fields = []

    # 1. 校准会话列表与聊天区竖向分割线 (chat_start_x)
    det_chat_x = _find_vertical_divider(
        arr_rgb,
        x_min=max(180, int(0.10 * W)),
        x_max=min(W - 260, int(0.52 * W)),
        y_min=int(0.15 * H),
        y_max=int(0.90 * H),
        fallback_x=chat_start_x,
    )
    if det_chat_x is not None and 160 <= det_chat_x <= (W - 240):
        chat_start_x = det_chat_x
        calibrated_fields.append("chat_start_x")

    # 2. 校准最左功能图标栏与会话列表竖向分割线 (sidebar_w)
    det_sidebar_w = _find_vertical_divider(
        arr_rgb,
        x_min=max(36, int(0.025 * W)),
        x_max=min(chat_start_x - 110, max(160, int(0.12 * W))),
        y_min=int(0.15 * H),
        y_max=int(0.88 * H),
        fallback_x=sidebar_w,
    )
    if det_sidebar_w is not None and 36 <= det_sidebar_w <= (chat_start_x - 100):
        sidebar_w = det_sidebar_w
        calibrated_fields.append("sidebar_w")

    # 3. 校准顶栏标题与聊天气泡区横向分割线 (header_h)
    right_x1 = min(W - 40, chat_start_x + 20)
    right_x2 = max(right_x1 + 20, W - 20)
    det_header_y = _find_horizontal_divider(
        arr_rgb,
        x_min=right_x1,
        x_max=right_x2,
        y_min=max(36, int(0.04 * H)),
        y_max=min(220, int(0.16 * H)),
        fallback_y=header_h,
    )
    if det_header_y is not None and 36 <= det_header_y <= int(0.20 * H):
        header_h = det_header_y
        calibrated_fields.append("header_h")

    # 4. 校准聊天气泡区与底部输入框横向分割线 (input_h = H - y_div)
    det_input_y = _find_horizontal_divider(
        arr_rgb,
        x_min=right_x1,
        x_max=right_x2,
        y_min=max(header_h + 150, int(0.50 * H)),
        y_max=H - max(70, int(0.08 * H)),
        fallback_y=H - input_h,
    )
    if det_input_y is not None:
        cand_input_h = H - det_input_y
        if max(70, int(0.08 * H)) <= cand_input_h <= int(0.48 * H) and (header_h + cand_input_h) < (H - 140):
            input_h = cand_input_h
            calibrated_fields.append("input_h")

    # 最终几何一致性护栏
    if not (sidebar_w < chat_start_x - 100 and chat_start_x < W - 220 and (header_h + input_h) < H - 140):
        return base_layout

    result = {
        "sidebar_w": sidebar_w,
        "chat_start_x": chat_start_x,
        "header_h": header_h,
        "input_h": input_h,
        "total_w_px": W,
        "total_h_px": H,
    }

    # 仅在首次检测到显著校准偏移 (>15px) 时记录一次诊断日志，避免刷屏
    if calibrated_fields:
        shifted = (
            abs(chat_start_x - base_layout["chat_start_x"]) > 15
            or abs(input_h - base_layout["input_h"]) > 15
            or abs(header_h - base_layout["header_h"]) > 15
            or abs(sidebar_w - base_layout["sidebar_w"]) > 15
        )
        log_key = (W, H, sidebar_w, chat_start_x, header_h, input_h)
        if shifted and log_key != _LAST_CALIBRATED_LOG_KEY:
            _LAST_CALIBRATED_LOG_KEY = log_key
            log(
                f"📐 [分割线自动校准] {W}x{H} -> "
                f"sidebar_w={sidebar_w}, chat_start_x={chat_start_x}, "
                f"header_h={header_h}, input_h={input_h} (命中: {','.join(calibrated_fields)})"
            )
    return result

# 几何分割线按需校准缓存：整窗降采样指纹不变则复用上次结果，仅作周期性强制校准兜底
LAYOUT_FORCE_RECALIB_SECONDS = 30.0
_LAYOUT_PIXEL_CACHE = {"fp": None, "w": 0, "h": 0, "layout": None, "ts": 0.0}

def compute_wechat_layout(W, H, img=None):
    """
    基于微信 PC 客户端原生物理布局结构计算关键区域：
    - 默认按窗口比例计算基线布局（100% 向后兼容）；
    - 当传入窗口图像/数组 img 时，自动叠加上视觉分割线精准校准并在任意异常下无缝兜底回退。
    """
    sidebar_w = max(55, int(0.055 * W))
    chat_start_x = max(320, int(0.285 * W))
    header_h = max(85, int(0.110 * H))
    input_h = min(220, max(140, int(0.160 * H)))
    
    base_layout = {
        "sidebar_w": sidebar_w,
        "chat_start_x": chat_start_x,
        "header_h": header_h,
        "input_h": input_h,
        "total_w_px": W,
        "total_h_px": H
    }
    if img is None:
        return base_layout
    try:
        arr_rgb = img if isinstance(img, np.ndarray) else np.asarray(img)
        # 按需校准：整窗降采样指纹未变且未到强制校准周期时，直接复用上次几何结果
        try:
            fp = hashlib.md5(arr_rgb[::4, ::4].tobytes()).hexdigest()
        except Exception:
            fp = None
        now_ts = time.time()
        cache = _LAYOUT_PIXEL_CACHE
        if (fp is not None and cache["fp"] == fp and cache["w"] == W and cache["h"] == H
                and (now_ts - cache["ts"]) < LAYOUT_FORCE_RECALIB_SECONDS):
            return cache["layout"]
        result = detect_wechat_dividers(arr_rgb, base_layout)
        _LAYOUT_PIXEL_CACHE.update({"fp": fp, "w": W, "h": H, "layout": result, "ts": now_ts})
        return result
    except Exception:
        return base_layout

def get_wechat_roi_boxes(layout):
    """基于当前 layout 生成顶栏、左侧会话列表、右侧聊天区三个精准 ROI 裁切框 (x1, y1, x2, y2)"""
    W = int(layout["total_w_px"])
    H = int(layout["total_h_px"])
    sidebar_w = int(layout["sidebar_w"])
    chat_start_x = int(layout["chat_start_x"])
    header_h = int(layout["header_h"])
    input_h = int(layout["input_h"])

    # 微信 4.x 顶栏实测高度约 145~160px，而分割线检测有时会把 header_h 低估到 64，
    # 一旦低估，顶栏标题会被整块裁掉（实测标题位于 y≈80~140），
    # 导致 extract_active_chat_title 永远返回空字符串。这里统一取「有效顶栏高度」。
    eff_header_h = max(header_h, 145)

    header_box = (
        max(0, chat_start_x - 30),
        0,
        min(W, chat_start_x + int(0.55 * (W - chat_start_x))),
        min(H, eff_header_h + 15),
    )
    sidebar_box = (
        max(0, sidebar_w - 5),
        max(0, eff_header_h - 5),
        min(W, chat_start_x + 5),
        min(H, max(eff_header_h + 20, H - 10)),
    )
    chat_box = (
        max(0, chat_start_x + 5),
        max(0, eff_header_h + 5),
        min(W, max(chat_start_x + 25, W - 5)),
        min(H, max(eff_header_h + 30, H - int(input_h * 0.70) + 10)),
    )
    return {
        "header": header_box,
        "sidebar": sidebar_box,
        "chat": chat_box,
    }

def ocr_crop_roi(img, crop_box, max_w=None, engine=None):
    """
    局部 ROI 精准裁剪 OCR，并将识别框自动回投至整窗物理像素坐标系：
    - 宽度不超过 max_w（或 max_w=None）时保持 100% 原始分辨率识别，保留短词与语音时长细节；
    - 超宽时仅轻度等比缩放到 max_w，兼顾速度与精度。
    """
    if img is None or not crop_box:
        return []
    W, H = img.size
    x1 = max(0, min(W, int(crop_box[0])))
    y1 = max(0, min(H, int(crop_box[1])))
    x2 = max(0, min(W, int(crop_box[2])))
    y2 = max(0, min(H, int(crop_box[3])))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return []

    roi = img.crop((x1, y1, x2, y2))
    rw, rh = roi.size
    ratio = 1.0
    if max_w and rw > int(max_w):
        ratio = float(max_w) / float(rw)
        roi_in = roi.resize((int(max_w), max(1, int(rh * ratio))), Image.Resampling.BILINEAR)
    else:
        roi_in = roi

    runner = engine if engine is not None else ocr_engine
    res_raw, _ = runner(roi_in)
    mapped = []
    for b, txt, sc in (res_raw or []):
        mapped_box = [[pt[0] / ratio + x1, pt[1] / ratio + y1] for pt in b]
        mapped.append((mapped_box, txt, sc))
    return mapped

WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, ctypes.c_ssize_t)

def get_wechat_hwnd():
    ensure_default_desktop()
    candidates = []
    def enum_proc(hwnd, lp):
        class_buff = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, class_buff, 256)
        c = class_buff.value
        if "Qt51514QWindowIcon" in c or "WeChatMainWndForPC" in c:
            wname = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, wname, 256)
            t = wname.value
            # 微信 4.0 伴随空壳代理窗口标题固定为纯英文 "Weixin"
            is_shell = (t == "Weixin")
            ver = 4 if "Qt" in c else 3
            candidates.append((hwnd, ver, t, is_shell))
            if is_shell:
                try:
                    user32.ShowWindow(hwnd, 0) # SW_HIDE 静默隐藏空壳代理窗口
                except Exception:
                    pass
        return True
        
    cb = WNDENUMPROC(enum_proc)
    user32.EnumWindows(cb, 0)
    
    # 严格优先选取真实主聊天窗口 (排除空壳窗口)
    real_candidates = [c for c in candidates if not c[3]]
    if real_candidates:
        return real_candidates[0][0], real_candidates[0][1]
    if candidates:
        return candidates[0][0], candidates[0][1]
    return None, None

def grab_wechat_window(hwnd):
    """
    开发版后台静默离屏抓图引擎（PrintWindow / DWM）：
    无论微信被其他窗口覆盖压在底层还是处于离屏隐形状态，都能静默抓取微信自身的 100% 真实画面！
    """
    try:
        ensure_renderable_window(hwnd)
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        w = rect.right - rect.left
        h = rect.bottom - rect.top
        if w <= 0 or h <= 0:
            w, h = 1100, 750
            
        scale = get_dpi_scale()
        
        hwnd_dc = None
        mfc_dc = None
        save_bitmap = None
        img = None
        try:
            hwnd_dc = user32.GetWindowDC(hwnd)
            mfc_dc = gdi32.CreateCompatibleDC(hwnd_dc)
            save_bitmap = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
            gdi32.SelectObject(mfc_dc, save_bitmap)
            
            result = user32.PrintWindow(hwnd, mfc_dc, 2)
            if not result:
                result = user32.PrintWindow(hwnd, mfc_dc, 0)
                
            if result:
                class BITMAPINFOHEADER(ctypes.Structure):
                    _fields_ = [
                        ('biSize', wintypes.DWORD),
                        ('biWidth', wintypes.LONG),
                        ('biHeight', wintypes.LONG),
                        ('biPlanes', wintypes.WORD),
                        ('biBitCount', wintypes.WORD),
                        ('biCompression', wintypes.DWORD),
                        ('biSizeImage', wintypes.DWORD),
                        ('biXPelsPerMeter', wintypes.LONG),
                        ('biYPelsPerMeter', wintypes.LONG),
                        ('biClrUsed', wintypes.DWORD),
                        ('biClrImportant', wintypes.DWORD)
                    ]
                bmi = BITMAPINFOHEADER()
                bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
                bmi.biWidth = w
                bmi.biHeight = -h # top-down
                bmi.biPlanes = 1
                bmi.biBitCount = 32
                bmi.biCompression = 0
                
                buf = ctypes.create_string_buffer(w * h * 4)
                gdi32.GetDIBits(mfc_dc, save_bitmap, 0, h, buf, ctypes.byref(bmi), 0)
                img = Image.frombuffer('RGBA', (w, h), buf, 'raw', 'BGRA', 0, 1).convert('RGB')
        finally:
            if save_bitmap:
                gdi32.DeleteObject(save_bitmap)
            if mfc_dc:
                gdi32.DeleteDC(mfc_dc)
            if hwnd_dc:
                user32.ReleaseDC(hwnd, hwnd_dc)
        
        if img and np.array(img).max() > 10 and w >= 300 and h >= 300:
            return img, rect, scale
        # 备用：物理截屏（只有窗口确实落在正常屏幕范围内才有意义；隐藏/离屏窗口
        # 截到的往往是恰好盖在该坐标上的其它窗口，宁可不抓也不能拿错画面做决策）
        if w >= 300 and h >= 300 and 0 <= rect.left < 5000 and 0 <= rect.top < 5000:
            log_throttled("grab_fallback", "⚠️ [抓图兜底] PrintWindow 未取得有效画面，改用屏幕截屏")
            bbox = (int(rect.left * scale), int(rect.top * scale), int(rect.right * scale), int(rect.bottom * scale))
            try:
                fallback_img = ImageGrab.grab(bbox=bbox).convert('RGB')
                return fallback_img, rect, scale
            except Exception:
                pass
        log_throttled("grab_invalid", "⚠️ [抓图无效] 微信窗口画面异常（窗口被隐藏或缩成小窗），本轮跳过，不按错误画面决策")
        return None, rect, scale
    except Exception:
        return None, None, 1.0

def activate_wechat(hwnd):
    """
    Win32 穿透提权引擎：
    突破 Windows 10/11 防抢焦点 (ASFW) 与输入队列隔离，赋予微信合法键盘输入权限。
    """
    try:
        ensure_default_desktop()
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9) # SW_RESTORE
            time.sleep(0.04)
            
        cur_fore = user32.GetForegroundWindow()
        cur_thread = user32.GetWindowThreadProcessId(cur_fore, None) if cur_fore else 0
        wx_thread = user32.GetWindowThreadProcessId(hwnd, None)
        my_thread = kernel32.GetCurrentThreadId()
        
        attached_cur = False
        attached_my = False
        try:
            if cur_thread and cur_thread != wx_thread:
                attached_cur = bool(user32.AttachThreadInput(cur_thread, wx_thread, True))
            if my_thread and my_thread != wx_thread:
                attached_my = bool(user32.AttachThreadInput(my_thread, wx_thread, True))
                
            # 瞬时穿透提升 Z-Order 并切换焦点 (SWP_NOSIZE | SWP_NOMOVE = 0x0003)
            user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0003 | 0x0040)
            user32.SetForegroundWindow(hwnd)
            user32.BringWindowToTop(hwnd)
            user32.SwitchToThisWindow(hwnd, True)
            user32.SetWindowPos(hwnd, -2, 0, 0, 0, 0, 0x0003)
        finally:
            if attached_cur:
                user32.AttachThreadInput(cur_thread, wx_thread, False)
            if attached_my:
                user32.AttachThreadInput(my_thread, wx_thread, False)
                
        time.sleep(0.03)
        return user32.GetForegroundWindow() == hwnd
    except Exception:
        return False

def restore_user_foreground(orig_hwnd, wx_hwnd):
    """把前台焦点还给用户原窗口：先用原来的普通方式，失败了才用线程输入附加兜底。
    不移动、不缩放任何窗口；还原失败时写一条日志，方便定位。"""
    if not orig_hwnd or orig_hwnd == wx_hwnd:
        return True
    try:
        if not user32.IsWindow(orig_hwnd):
            return False
        user32.SetForegroundWindow(orig_hwnd)          # ① 和原来完全一样的做法
        if user32.GetForegroundWindow() == orig_hwnd:
            return True
        fg = user32.GetForegroundWindow()              # ② 被 Windows 拒绝时才兜底
        fg_thread = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        my_thread = kernel32.GetCurrentThreadId()
        attached = False
        try:
            if fg_thread and fg_thread != my_thread:
                attached = bool(user32.AttachThreadInput(my_thread, fg_thread, True))
            user32.SetForegroundWindow(orig_hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(my_thread, fg_thread, False)
        time.sleep(0.02)
        ok = (user32.GetForegroundWindow() == orig_hwnd)
        if not ok:
            log("⚠️ [焦点还原失败] 未能把键盘焦点还给原窗口，请点一下你正在用的窗口再继续打字")
        return ok
    except Exception:
        return False

def post_click_client_point(hwnd, client_x, client_y):
    """
    通过 Win32 消息向微信窗口直接发送局部点击消息，
    绝对不调用 SetCursorPos，物理鼠标 1 个像素都不会动！
    """
    try:
        lParam = (int(client_y) << 16) | (int(client_x) & 0xFFFF)
        user32.PostMessageW(hwnd, 0x0200, 0x0000, lParam) # WM_MOUSEMOVE 先更新 Qt 内部悬停控件
        time.sleep(0.01)
        user32.PostMessageW(hwnd, 0x0201, 0x0001, lParam) # WM_LBUTTONDOWN
        time.sleep(0.02)
        user32.PostMessageW(hwnd, 0x0202, 0x0000, lParam) # WM_LBUTTONUP
        time.sleep(0.03)
    except Exception:
        pass

def to_client_point(hwnd, layout, img_x, img_y):
    """
    把「抓图图像坐标」换算成「窗口客户区坐标」再点击。

    PrintWindow 抓的是含边框/标题栏的整窗位图，而 PostMessage 的鼠标坐标必须落在
    客户区空间，两者原点与尺寸都可能不同（实测左边界就差 13px）。直接拿图像坐标
    去点击会整体偏移、点不中目标会话行 —— 表现就是日志一直重复「正在锁定切入」。
    """
    try:
        wr = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(wr))
        cr = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(cr))
        pt = wintypes.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))
        dx = pt.x - wr.left
        dy = pt.y - wr.top
        img_w = float((layout or {}).get("total_w_px") or 0)
        img_h = float((layout or {}).get("total_h_px") or 0)
        cw, ch = float(cr.right), float(cr.bottom)
        sx = (cw / img_w) if img_w > 0 else 1.0
        sy = (ch / img_h) if img_h > 0 else 1.0
        return int(round((img_x - dx) * sx)), int(round((img_y - dy) * sy))
    except Exception:
        try:
            return int(img_x or 0), int(img_y or 0)
        except Exception:
            return 0, 0

def real_click_client_point(hwnd, client_x, client_y):
    """
    真实鼠标点击（仅在屏幕落点确实属于微信窗口时执行），点完立刻把光标还原原位。

    微信 4.x 会忽略 PostMessage 投递的鼠标消息，后台「消息点击」会静默失效，
    表现就是日志一直重复「正在锁定切入」却永远切不过去。这里退回真实点击，
    但先用 WindowFromPoint 校验落点归属：若该点已被别的窗口覆盖，坚决不点，
    避免把点击打到其它程序上（防串窗红线）。
    """
    try:
        pt = wintypes.POINT(int(client_x), int(client_y))
        if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
            return False
        if user32.WindowFromPoint(pt) != hwnd:
            return False
        old = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(old))
        user32.SetCursorPos(pt.x, pt.y)
        time.sleep(0.05)
        user32.mouse_event(0x0002, 0, 0, 0, 0)  # LEFTDOWN
        time.sleep(0.03)
        user32.mouse_event(0x0004, 0, 0, 0, 0)  # LEFTUP
        time.sleep(0.05)
        user32.SetCursorPos(old.x, old.y)
        return True
    except Exception:
        return False

def active_chat_name(hwnd):
    """用左侧会话栏的绿色高亮背景判定当前打开的会话名（微信 4.x 高亮底色）。"""
    try:
        img_scan, _, _ = grab_wechat_window(hwnd)
        if img_scan is None:
            return None
        arr_scan = np.array(img_scan)
        Hh = img_scan.size[1]
        lay = compute_wechat_layout(img_scan.size[0], Hh, arr_scan)
        res = ocr_crop_roi(img_scan, get_wechat_roi_boxes(lay)["sidebar"], max_w=800)
        rows = []
        for b, txt, sc in res:
            cx = (b[0][0] + b[1][0]) / 2.0
            cy = (b[0][1] + b[2][1]) / 2.0
            if lay["sidebar_w"] <= cx <= lay["chat_start_x"] and (lay["header_h"] + 5) <= cy <= (Hh - 20):
                y1, y2 = max(0, int(cy - 18)), min(Hh, int(cy + 18))
                patch = arr_scan[y1:y2, lay["sidebar_w"]:lay["chat_start_x"]]
                pr, pg, pb = patch[:, :, 0].astype(int), patch[:, :, 1].astype(int), patch[:, :, 2].astype(int)
                g = int(np.sum((pg > pr + 25) & (pg > pb + 25) & (pg > 80)))
                rows.append((cy, cx, txt.strip(), g))
        if not rows:
            return None
        # 绿色高亮所在的会话行
        cy0, _, _, g0 = max(rows, key=lambda r: r[3])
        if g0 < 1200:
            return None
        # 该行内通常有「昵称」和「消息预览」两块文本：昵称在上、预览在下，取最靠上的
        same_row = [r for r in rows if abs(r[0] - cy0) <= 65 and r[2]]
        if not same_row:
            return None
        same_row.sort(key=lambda r: (round(r[0] / 12), r[1]))
        return same_row[0][2]
    except Exception:
        return None

def post_type_text(hwnd, text):
    """
    通过 WM_CHAR 逐字投递文本（方案 A 的核心通道）。

    优点（相对"剪贴板 + Ctrl+V"）：
      1) 不依赖剪贴板 —— Windows 锁屏后剪贴板会被安全桌面隔离，OpenClipboard 直接失败，
         这也是锁屏后"剪贴板写入受阻 -> 发送脱靶"的根因；
      2) 不依赖前台焦点 —— 投递直接进目标窗口的消息队列，锁屏/离屏/被遮挡都可用；
      3) 不污染用户剪贴板，也不会因为 Win+V 历史、杀软占用而反复重试。
    返回值：实际投递的 UTF-16 码元数（0 表示异常）。
    """
    try:
        sent = 0
        for ch in text:
            cp = ord(ch)
            if cp > 0xFFFF:
                # emoji 等 BMP 外字符需拆成 UTF-16 代理对分两次投递
                cp -= 0x10000
                units = (0xD800 + (cp >> 10), 0xDC00 + (cp & 0x3FF))
            else:
                units = (cp,)
            for u in units:
                user32.PostMessageW(hwnd, 0x0102, u, 0x00000001)  # WM_CHAR
                sent += 1
                time.sleep(0.012)
        return sent
    except Exception as e:
        log_throttled("post_type_err", f"⚠️ [文字投递异常] {e}")
        return 0

def post_press_enter(hwnd):
    """投递 VK_RETURN 触发发送（WM_KEYDOWN/WM_KEYUP），同样不依赖前台焦点。"""
    try:
        queued = user32.PostMessageW(hwnd, 0x0100, 0x0D, 0x00000001)   # WM_KEYDOWN
    except Exception:
        return False
    if not queued:
        return False
    time.sleep(0.02)
    try:
        user32.PostMessageW(hwnd, 0x0101, 0x0D, 0xC0000001)   # WM_KEYUP
    except Exception as e:
        log(f"回车已按下，但释放按键失败：{e}")
    return True

def post_clear_input(hwnd, times=24):
    """投递 VK_BACK 清空输入框残留，防止上次发送失败的文字与本次拼接后一起发出去。"""
    try:
        for _ in range(int(times)):
            user32.PostMessageW(hwnd, 0x0100, 0x08, 0x00000001)  # WM_KEYDOWN VK_BACK
            time.sleep(0.004)
            user32.PostMessageW(hwnd, 0x0101, 0x08, 0xC0000001)  # WM_KEYUP
            time.sleep(0.004)
        return True
    except Exception:
        return False

def click_screen_point(x, y):
    """开发版兼容保留函数"""
    pass

# =============================================================================
# 4. HIGH-PERFORMANCE ROBUST NAME MATCHING & RED BADGE FILTER
# =============================================================================
def normalize_for_match(text):
    if not text:
        return ""
    t = str(text).lower().strip()
    t = re.sub(r'\s+', '', t)
    t = t.replace('0', 'o').replace('1', 'l').replace('i', 'l')
    t_clean = re.sub(r'[\^_\~\-\.\,\'\"\`\*\#\@\!\:\;\|\/\\]', '', t)
    return t_clean

def is_group_chat_name(text):
    if not text:
        return False
    t = str(text).strip()
    # 1. 明确包含群聊关键词
    if re.search(r'群聊|交流群|互助群|通知群|工作群|家族群|同乡群|部门群', t):
        return True
    # 2. 名字末尾紧贴括号人数: 如 '吃喝玩乐(25)' 或 '吃喝玩乐（25）'
    name_seg = re.split(r'\s+', t, maxsplit=1)[0]
    if re.search(r'[\(（]\d+[\)）]$', name_seg):
        return True
    # 3. 名字与括号人数带空格: 如 '吃喝玩乐 (25)' 或 '吃喝玩乐 (25) 好的' (第2段纯为括号人数)
    parts = re.split(r'\s+', t)
    if len(parts) >= 2 and re.match(r'^[\(（]\d+[\)）]$', parts[1]):
        return True
    return False

def is_name_matched_strict(contact_name, whitelist, *, sidebar=False):
    if not contact_name or not str(contact_name).strip():
        return False, ""

    c_raw = str(contact_name).strip()
    # 红点数字可能被 OCR 并入行首 (如 "3张三")，生成剥离变体一并参与匹配
    raw_variants = [c_raw]
    stripped = re.sub(r'^\d{1,2}(?=[^\d])', '', c_raw).strip()
    if stripped and stripped != c_raw and (sidebar or len(stripped) >= 2):
        raw_variants.append(stripped)

    for r in raw_variants:
        # 群聊防火墙：精准检测群人数标识 (如 "(25)"、" (25)") 与群关键词，排除消息预览中的量词数字 (如 "(2)楼"、"(5)分")
        if is_group_chat_name(r):
            return False, ""

    for r in raw_variants:
        norm_ocr = normalize_for_match(r)
        if not norm_ocr:
            continue

        for t in whitelist:
            t_clean = t.strip()
            if not t_clean:
                continue

            # 单字昵称不做模糊匹配。侧栏可能把未读数并到昵称前，顶栏必须原文相同。
            if len(t_clean) == 1:
                if (r if sidebar else c_raw) == t_clean:
                    return True, t_clean
                continue
            if len(r) == 1:
                continue

            norm_w = normalize_for_match(t_clean)
            if not norm_w:
                continue
            # 1. 严格全等
            if norm_ocr == norm_w:
                return True, t_clean
            # 2. 前缀精准匹配（例如会话行 "张三 好的收到" / "张三 [图片]" 必须以好友名字开头）
            #    越配防护：原文中名字后紧跟普通字符（字母/数字/汉字，即疑似更长的另一个名字，
            #    如白名单"张三"遇到"张三丰"/"张三丰大碗面"）时一律拒绝命中防止串发；
            #    仅当名字后为空白/标点/结尾（真·名+预览分隔）才放行
            if norm_ocr.startswith(norm_w):
                m = re.match(re.escape(t_clean), r, re.IGNORECASE)
                if m:
                    tail = r[m.end():]
                    if tail and re.match(r'[0-9A-Za-z\u4e00-\u9fff]', tail[0]):
                        continue
                return True, t_clean
            # 3. 极小截断容错（仅当 OCR 极轻微少识别尾部 1 个字符时允许）
            if norm_w.startswith(norm_ocr) and len(norm_w) <= len(norm_ocr) + 1:
                return True, t_clean

    return False, ""

def has_red_badge_by_text_anchor(arr, text_box, layout):
    """
    【高精度动态几何锚定红点算法】：
    以 OCR 识别出的好友名字文字 Box 为基准，自适应覆盖头像右上角红点与数字红圈区域！
    """
    total_w = layout["total_w_px"]
    total_h = layout["total_h_px"]
    
    # 获取联系人文字左边缘与顶部坐标
    txt_left_x = min(pt[0] for pt in text_box)
    txt_top_y = min(pt[1] for pt in text_box)
    
    # 拓宽头像右上角红点与数字红圈采样空间 (txt_left_x - 36 ~ txt_left_x - 3)
    x1 = max(0, int(txt_left_x - 36))
    x2 = max(0, int(txt_left_x - 3))
    y1 = max(0, int(txt_top_y - 20))
    y2 = min(total_h, int(txt_top_y + 20))
    
    patch = arr[y1:y2, x1:x2]
    if patch.size == 0:
        return False
        
    # 微信原生高纯度亮红色判定 (红像素点数 >= 15，转 int 彻底杜绝 uint8 回绕溢出)
    pr, pg, pb = patch[:, :, 0].astype(int), patch[:, :, 1].astype(int), patch[:, :, 2].astype(int)
    red_mask = (pr >= 200) & (pg <= 110) & (pb <= 110) & (pr > pg + 65)
    return np.sum(red_mask) >= 15

def selected_row_has_badge(arr, layout):
    """从连续的绿色选中背景定位会话行，检查这一行头像右上角。"""
    left, right = layout["sidebar_w"], layout["chat_start_x"]
    # 名称与时间之间的大块背景，可避开头像本身的颜色。
    strip = arr[:, left + (right - left) // 2:right - 8].astype(int)
    if not strip.size:
        return False
    r, g, b = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
    selected = ((g > r + 25) & (g > b + 25) & (g > 80)).mean(axis=1) > 0.65
    edges = np.flatnonzero(np.diff(np.r_[False, selected, False]))
    runs = [(a, z) for a, z in zip(edges[::2], edges[1::2])
            if a >= layout["header_h"] and z - a >= 36]
    if len(runs) != 1:
        return False
    top, end = runs[0]
    height = end - top
    badge = arr[top + height // 10:top + height // 3,
                left + int(height * .63):min(right, left + int(height * .83))]
    return np.count_nonzero((badge[:, :, 0] >= 200) & (badge[:, :, 1] <= 110)
                            & (badge[:, :, 2] <= 110)) >= 15


def extract_active_chat_title(res, layout):
    """
    顶栏好友昵称提取（Window-Size Invariant）：
    严格锁定在 X >= chat_start_x 且 Y <= header_h，绝不下沉到聊天气泡区。
    """
    chat_start_x = layout["chat_start_x"]
    # 与 get_wechat_roi_boxes 保持一致：顶栏被低估时按 145px 下限取有效高度，
    # 否则 OCR 到了标题也会被这里的 cy <= header_h 过滤掉。
    header_h = max(layout["header_h"], 145)
    total_w = layout["total_w_px"]
    
    title_candidates = []
    for b, txt, sc in (res or []):
        cx = (b[0][0] + b[1][0]) / 2.0
        cy = (b[0][1] + b[2][1]) / 2.0
        t_clean = txt.strip()
        
        # 严格限制在顶栏左侧区域（排除右上角窗口控制按钮与杂字）
        if (chat_start_x - 30) <= cx <= (chat_start_x + int(0.42 * (total_w - chat_start_x))) and cy <= header_h:
            if t_clean in ["最小化", "最大化", "关闭", "设置", "聊天信息", "搜索", "表情", "发送", "文件", "截图", "语音聊天", "视频聊天", "…", "...", "口", "-", "x", "X"]:
                continue
            title_candidates.append((cx, t_clean))
            
    # 按水平从左到右严格排序，确保分段识别的标题词序绝对正确
    title_candidates.sort(key=lambda x: x[0])
    return " ".join(t for _, t in title_candidates)

# =============================================================================
# 5. CHROMATIC BUBBLE PARSER & MULTI-LINE AGGREGATION
# =============================================================================
BUILTIN_IGNORED_KEYWORDS = [
    "按住鼠标", "语音输入文字", "按住说话", "按Enter发送", "按Ctrl+Enter发送", "发送(S)"
]

def is_chat_time_label(text, box, chat_center_x):
    if not re.fullmatch(
        r'\d{1,2}[:：]\d{2}|'
        r'(?:昨天|前天|星期[一二三四五六日天]|\d{1,2}/\d{1,2}|\d{4}-\d{2}-\d{2})'
        r'(?:\s*\d{1,2}[:：]\d{2})?', text
    ):
        return False
    cx = (box[0][0] + box[1][0]) / 2
    text_height = max(pt[1] for pt in box) - min(pt[1] for pt in box)
    return abs(cx - chat_center_x) <= max(8, text_height)


def startup_chat_cutoff(target, rows, images, layout):
    """返回首次未读消息之前的纵坐标；没有该联系人的红点时只记录历史。"""
    left = layout["chat_start_x"]
    center = (left + layout["total_w_px"]) / 2
    top = layout["header_h"] + 15
    bottom = layout["total_h_px"] - int(layout["input_h"] * 0.70)
    items = []
    labels = []
    for box, text, _ in rows:
        y = (box[0][1] + box[2][1]) / 2
        if not top < y < bottom or not text.strip():
            continue
        if is_chat_time_label(text.strip(), box, center):
            labels.append((y, text.strip()))
        else:
            items.append((y, ("text", text.strip(), box[0][0] < center)))
    for image in images:
        items.append((image["first_y"], ("image", image["img_hash"])))
    cutoff, label = max(labels, default=(top, None))
    items = sorted(item for item in items if item[0] > cutoff)
    keys = [key for _, key in items]
    if target not in STARTUP_UNREAD and target not in STARTUP_HISTORY:
        STARTUP_HISTORY[target] = (label, keys)
        return bottom

    old_label, history = STARTUP_HISTORY.get(target, (None, []))
    if label and label != old_label:
        return cutoff
    # 窗口滚动时旧消息可能只剩末尾几条；保留重复内容的条数，区分连续两个 OK。
    for count in range(min(len(history), len(keys)), 0, -1):
        if history[-count:] == keys[:count]:
            return items[count - 1][0]
    return cutoff


def parse_chat_bubbles_chromatic(res, img_rgb, layout, ignored_keywords=None, skip_voice_duration=False):
    arr = np.array(img_rgb)
    W, H = img_rgb.size
    chat_start_x = layout["chat_start_x"]
    header_h = layout["header_h"]
    input_h = layout["input_h"]
    
    # 汇总系统内置提示词 + 用户自定义屏蔽词
    all_ignored = list(BUILTIN_IGNORED_KEYWORDS)
    if ignored_keywords and isinstance(ignored_keywords, list):
        for kw in ignored_keywords:
            if kw and str(kw).strip() and str(kw).strip() not in all_ignored:
                all_ignored.append(str(kw).strip())
    
    raw_lines = []
    for b, txt, sc in (res or []):
        cx = (b[0][0] + b[1][0]) / 2.0
        cy = (b[0][1] + b[2][1]) / 2.0
        c_clean = txt.strip()
        if not c_clean:
            continue
            
        # 排除系统原生 UI 提示词与屏蔽词（如鼠标悬停输入框时弹出的“按住鼠标 语音输入文字”等）
        if any(bad in c_clean for bad in all_ignored):
            continue
            
        # 排除顶栏乱码与非聊天文字 (纯数字如 666, 1, 520, 21 等 100% 完整保留支持)
        if any(bad in c_clean for bad in ["P以H白", "y< o O", "查看更多", "以下为新消息", "置顶聊天"]):
            continue
        
        # 严格限定在主聊天气泡区域 (顶部避开标题栏 + 15px，底部避开输入工具栏)
        if cx > (chat_start_x + 15) and (header_h + 15) < cy < (H - int(input_h * 0.70)):
            # 时间、日期和星期只在聊天区居中显示时作为系统标签跳过。
            if is_chat_time_label(c_clean, b, (chat_start_x + W) / 2):
                continue
            if c_clean in ["查看更多消息", "重新编辑", "发送"]:
                continue
            if any(c_clean.startswith(p) for p in ["[转账]", "微信转账", "已收款", "已被接收", "￥", "你撤回了一条消息"]):
                continue
            if "拍了拍" in c_clean:
                continue
            if skip_voice_duration and mv_engine is not None and mv_engine.is_voice_duration_text(c_clean)[0]:
                continue
                
            # 采样气泡底色 (外扩采样)
            min_x = max(0, int(min(pt[0] for pt in b) - 15))
            max_x = min(W, int(max(pt[0] for pt in b) + 15))
            min_y = max(0, int(min(pt[1] for pt in b) - 8))
            max_y = min(H, int(max(pt[1] for pt in b) + 8))
            
            patch = arr[min_y:max_y, min_x:max_x]
            pr, pg, pb = patch[:, :, 0].astype(int), patch[:, :, 1].astype(int), patch[:, :, 2].astype(int)
            green_mask = (pg > pr + 18) & (pg > pb + 18) & (pg > 45)
            has_green_bg = np.sum(green_mask) > 15
            
            box_left = min(pt[0] for pt in b)
            box_right = max(pt[0] for pt in b)
            
            # 真彩底色判定：绿底 100% 我发，非绿底偏左侧 100% 好友发
            is_incoming = (not has_green_bg) and (box_left < (chat_start_x + int(0.55 * (W - chat_start_x))))
            raw_lines.append((cy, box_left, box_right, is_incoming, c_clean))
            
    raw_lines.sort(key=lambda x: x[0])
    
    # 智能多行气泡垂直合并 (< 40px)
    merged_bubbles = []
    for cy, b_left, b_right, is_inc, text in raw_lines:
        if merged_bubbles and is_inc == merged_bubbles[-1]['is_incoming'] and abs(cy - merged_bubbles[-1]['last_y']) < 40:
            merged_bubbles[-1]['text'] += "，" + text
            merged_bubbles[-1]['last_y'] = cy
        else:
            merged_bubbles.append({
                'is_incoming': is_inc,
                'first_y': cy,
                'last_y': cy,
                'text': text
            })
            
    return merged_bubbles

def extract_pending_incoming_messages(chat_bubbles):
    """取出我最后一次发言后对方发来的消息。如果画面里没有我的发言，就取出所有可见的对方消息。"""
    if not chat_bubbles:
        return [], ""
        
    last_outgoing_idx = -1
    for i in range(len(chat_bubbles) - 1, -1, -1):
        if not chat_bubbles[i]['is_incoming']:
            last_outgoing_idx = i
            break
            
    if last_outgoing_idx == -1:
        pending_bubbles = [b for b in chat_bubbles if b['is_incoming']]
    else:
        pending_bubbles = [b for b in chat_bubbles[last_outgoing_idx + 1:] if b['is_incoming']]
        
    texts = [b['text'].strip() for b in pending_bubbles if b['text'].strip()]
    combined_text = "，".join(texts)
    return pending_bubbles, combined_text

# =============================================================================
# 6. LLM BRAIN & INSTANT PURE TEXT GENERATION (0 ARTIFICIAL LATENCY)
# =============================================================================
def clean_ai_reply(reply):
    if not reply:
        return ""
    reply = re.sub(r'<think>.*?</think>', '', reply, flags=re.DOTALL)
    reply = re.sub(r'^[（(][^）)]*[）)]\s*', '', reply)
    reply = re.sub(r'\s*[（(][^）)]*[）)]$', '', reply)
    reply = re.sub(r'[*_#`]', '', reply)
    reply = reply.strip()
    if reply.startswith(('"', '“')) and reply.endswith(('"', '”')):
        reply = reply[1:-1].strip()
    return reply

def generate_ai_reply(sender, message_content, images=None, *, typed_content=None):
    cfg = load_config()
    now_time = time.strftime("%H:%M")
    
    custom_prompt = (cfg.get("system_prompt") or "").strip()
    persona_desc = ((cfg.get("friend_personas") or {}).get(sender) or "").strip()
    
    if custom_prompt:
        if persona_desc:
            system_prompt = (
                f"{custom_prompt}\n"
                f"【当前互动好友】：好友【{sender}】，当前时间{now_time}。\n"
                f"【该好友专属人设】：{persona_desc}\n"
                f"【对话规则】：直接输出发给对方的一句中文，口语化自然、简练得体。严禁括号描写心理活动，严禁透露AI身份。"
            )
        else:
            system_prompt = (
                f"{custom_prompt}\n"
                f"【当前互动好友】：好友【{sender}】，当前时间{now_time}。\n"
                f"【对话规则】：直接输出发给对方的一句中文，口语化自然、简练得体。严禁括号描写心理活动，严禁透露AI身份。"
            )
    else:
        fallback_persona = persona_desc or "幽默风趣、随和自然的真实好友"
        system_prompt = (
            f"你现在是微信账号的主人本人（真实真人），正在微信上与好友【{sender}】聊天。当前时间是{now_time}。\n"
            f"【专属人设风格】：{fallback_persona}\n"
            f"【对话规则】：直接输出发给对方的一句中文，口语化自然、简练得体。严禁括号描写心理活动，严禁透露AI身份。"
        )
    
    # 个人知识库检索增强（热加载、全程异常兜底，不影响原有稳定回复链路）
    if kb_engine is not None:
        kb_cfg = cfg.get("knowledge_base")
        if not isinstance(kb_cfg, dict):
            kb_cfg = {"enabled": True}
        if kb_cfg.get("enabled", True):
            try:
                kb_res = kb_engine.retrieve_for_query(message_content, kb_cfg)
                kb_block = kb_engine.build_kb_prompt_block(kb_res)
                if kb_block:
                    system_prompt += kb_block
                    mode = kb_res.get("mode", "")
                    ms = kb_res.get("elapsed_ms", 0)
                    if mode == "direct":
                        log(f"📚 [知识库直通] 全量挂载 {kb_res.get('total_enabled_docs', 0)} 份文档 ({kb_res.get('total_enabled_chars', 0)} 字, {ms}ms)")
                    else:
                        hit_names = list(dict.fromkeys(h.get("doc_name", "") for h in kb_res.get("hits", [])))
                        log(f"📚 [知识库命中] BM25 召回 {len(kb_res.get('hits', []))} 段 ({', '.join(hit_names[:3])}, {ms}ms)")
            except Exception as e:
                log(f"⚠️ [知识库检索异常，已降级为常规回复] {e}")

    oa = cfg.get("openai_api") or {}
    api_base = str(cfg.get("api_url") or oa.get("api_base") or "https://api.xiaomimimo.com/v1").strip().rstrip("/")
    url = api_base if api_base.endswith("/chat/completions") else f"{api_base}/chat/completions"
    key = cfg.get("api_key") or oa.get("api_key") or ""
    model = cfg.get("api_model") or oa.get("model") or "mimo-v2.6-flash"
    temperature = cfg_float(oa, "temperature", 0.7)
    
    if not key or not url:
        log("⚠️ [未配置 API Key] 未检测到 API Key，跳过自动回复。请先在控制中心【AI 引擎设置】中配置有效 Key！")
        return ""
        
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    history = API_CONVERSATION_HISTORY.get(sender, [])
    messages = [{"role": "system", "content": system_prompt}]
    # 最新一条已在扫描阶段入账，本次请求单独组装它，以保留当轮提示。
    messages.extend(history[:-1])

    has_images = bool(images and mv_engine is not None)
    if typed_content is not None:
        user_content = typed_content
    elif has_images:
        user_content = mv_engine.build_multimodal_user_content(message_content, images)
    else:
        user_content = message_content

    messages.append({"role": "user", "content": user_content})
    
    payload = {"model": model, "messages": messages, "temperature": temperature}
    request_has_images = any(isinstance(msg["content"], list) for msg in messages)
    req_timeout = 25 if request_has_images else 12
    try:
        img_tag = f" (含 {len(images)} 张图片)" if has_images else ""
        log(f"🤖 正在调用大模型 ({model}) 回复【{sender}】{img_tag}...")
        res = requests.post(url, headers=headers, json=payload, timeout=req_timeout)
        if res.status_code == 200:
            reply = res.json()["choices"][0]["message"]["content"]
            return clean_ai_reply(reply)
        elif request_has_images and res.status_code in (400, 422):
            log(f"⚠️ [多模态视觉受阻 HTTP {res.status_code}] 当前模型 ({model}) 可能不支持图片输入：{res.text[:120]}")
            if (message_content or "").strip():
                log("↩️ [自动降级] 已自动退回纯文本模式重试回复...")
                text_messages = []
                for msg in messages[:-1]:
                    content = msg["content"]
                    if isinstance(content, list):
                        caption = " ".join(p["text"] for p in content if p["type"] == "text")
                        msg = {"role": msg["role"], "content": f"[图片] {caption}".strip()}
                    text_messages.append(msg)
                fallback_content = message_content
                if typed_content is not None:
                    fallback_content = typed_content if isinstance(typed_content, str) else "\n".join(
                        part["text"] for part in typed_content if part["type"] == "text"
                    )
                text_messages.append({"role": "user", "content": fallback_content})
                res2 = requests.post(url, headers=headers, json={**payload, "messages": text_messages}, timeout=12)
                if res2.status_code == 200:
                    return clean_ai_reply(res2.json()["choices"][0]["message"]["content"])
        else:
            log(f"⚠️ [API HTTP {res.status_code}] {res.text[:100]}")
    except Exception as e:
        log(f"⚠️ [API 请求异常] {e}")
        
    return ""

def count_green_bubble_metrics(img, layout):
    """
    计算聊天视窗底部两个关键特征带的绿底像素分布：
    1. tot_green: 底部 220px 偏右侧整体绿底像素总数
    2. bot_green: 最贴近输入框的最后 80px 窄带右侧绿底像素数（最新发出气泡必定落入此区域）
    """
    if not img:
        return 0, 0
    try:
        W, H = img.size
        arr_v = np.array(img)
        chat_start_x = layout["chat_start_x"]
        input_h = layout["input_h"]
        
        # 区域 1: 底部 220px 整体监控区 (从 0.35 偏移起，严格锚定右侧我方气泡轨，杜绝对方发绿色表情包的干扰)
        y1_tot = max(0, int(H - input_h - 220))
        y2_tot = min(H, int(H - input_h + 10))
        x1_tot = int(chat_start_x + 0.35 * (W - chat_start_x))
        x2_tot = min(W, int(W - 10))
        
        patch_tot = arr_v[y1_tot:y2_tot, x1_tot:x2_tot]
        tot_green = 0
        if patch_tot.size > 0:
            pr = patch_tot[:, :, 0].astype(int)
            pg = patch_tot[:, :, 1].astype(int)
            pb = patch_tot[:, :, 2].astype(int)
            mask_tot = (pg > pr + 18) & (pg > pb + 18) & (pg > 45)
            tot_green = int(np.sum(mask_tot))
            
        # 区域 2: 贴底 80px 最新气泡锚定区 (只监控最下方刚长出的新气泡)
        y1_bot = max(0, int(H - input_h - 80))
        y2_bot = min(H, int(H - input_h))
        x1_bot = int(chat_start_x + 0.35 * (W - chat_start_x))
        x2_bot = min(W, int(W - 20))
        
        patch_bot = arr_v[y1_bot:y2_bot, x1_bot:x2_bot]
        bot_green = 0
        if patch_bot.size > 0:
            pr_b = patch_bot[:, :, 0].astype(int)
            pg_b = patch_bot[:, :, 1].astype(int)
            pb_b = patch_bot[:, :, 2].astype(int)
            mask_bot = (pg_b > pr_b + 18) & (pg_b > pb_b + 18) & (pg_b > 45)
            bot_green = int(np.sum(mask_bot))
            
        return tot_green, bot_green
    except Exception:
        return 0, 0

def verify_diff_bubble_success(img_pre, img_post, layout):
    """
    【严谨差分动态绿底增量闭环验收引擎（三态架构）】：
    返回值三态：
      True: 明确成功（差分检测到新长出的绿底气泡增量）
      False: 当前画面还没有检测到新气泡。
      "UNCERTAIN": 无法判定（截图异常、画面全黑或 DWM 离屏抓取受阻，安全熔断终止重试以防重复发送）
    """
    if not img_pre or not img_post:
        return "UNCERTAIN"
    try:
        arr_pre = np.array(img_pre)
        arr_post = np.array(img_post)
        if arr_pre.max() <= 10 or arr_post.max() <= 10:
            return "UNCERTAIN"
    except Exception:
        return "UNCERTAIN"

    pre_tot, pre_bot = count_green_bubble_metrics(img_pre, layout)
    post_tot, post_bot = count_green_bubble_metrics(img_post, layout)
    
    # 判定规则：满足任一合法增量特征即证明新气泡生成
    has_bottom_anchor_spawn = (post_bot >= 40 and (post_bot - pre_bot) >= 30)
    has_total_green_growth = ((post_tot - pre_tot) >= 50)
    
    if has_bottom_anchor_spawn or has_total_green_growth:
        return True
    return False

def safe_clipboard_copy(text, retries=3, delay=0.03):
    """
    带冲突退避重试的剪贴板安全写入函数：
    有效化解 Windows 剪贴板历史 (Win+V)、杀软或浏览器占用导致的 OpenClipboard 冲突。
    """
    for i in range(retries):
        try:
            pyperclip.copy(text)
            return True
        except Exception:
            if i < retries - 1:
                time.sleep(delay)
    return False

def send_reply_instant(hwnd, rect, layout, target, final_reply):
    """
    极速秒回直达引擎（纯 PostMessage 投递，0 弹窗 0 鼠标物理移动 0 剪贴板占用）：
    1. 预检当前顶栏目标并智能纠偏
    2. 发送前基线抓图（差分验收用）
    3. PostMessage 点击输入框聚焦（不需要前台焦点）
    4. VK_BACK 清残留 -> WM_CHAR 逐字投递正文 -> VK_RETURN 发送
    5. 动态差分绿底增量严谨闭环验收
    说明：不写剪贴板、不抢前台、不移动物理鼠标，因此锁屏 / 离屏 / 被遮挡场景同样可用。
    """
    # --- 发送前核验 (Pre-Flight Verification) ---
    img_now, cur_rect, cur_scale = grab_wechat_window(hwnd)
    if not img_now:
        log(f"⚠️ [发送前核验失败] 无法获取微信画面，终止发送防误触")
        return False
        
    cur_W, cur_H = img_now.size
    cur_layout = compute_wechat_layout(cur_W, cur_H, img_now)
    cur_rois = get_wechat_roi_boxes(cur_layout)
    
    # 阶段 1（95%+ 极速路径）：仅裁切顶栏标题区 100% 原始分辨率 OCR（面积 <4%，免整窗扫描）
    res_hdr_now = ocr_crop_roi(img_now, cur_rois["header"], max_w=1000)
    cur_title = extract_active_chat_title(res_hdr_now, cur_layout)
    is_right_target = is_name_matched_strict(cur_title, [target])[0] if cur_title else False
    
    # 阶段 2（仅当顶栏不是目标好友时，按需补跑左侧会话列表 ROI 重定向纠偏）
    if not is_right_target:
        log(f"⚠️ [发送前纠偏] 检测到窗口偏离（当前为【{cur_title or '非目标'}】），正在重定向锁定【{target}】...")
        res_sb_now = ocr_crop_roi(img_now, cur_rois["sidebar"], max_w=800)
        found_cand_y = None
        sidebar_w = cur_layout["sidebar_w"]
        chat_start_x = cur_layout["chat_start_x"]
        for b, txt, sc in res_sb_now:
            cx = (b[0][0] + b[1][0]) / 2.0
            cy = (b[0][1] + b[2][1]) / 2.0
            if sidebar_w <= cx <= chat_start_x and (cur_layout["header_h"] + 5) <= cy <= (cur_H - 20):
                if is_name_matched_strict(txt.strip(), [target], sidebar=True)[0]:
                    found_cand_y = cy
                    break
                    
        if found_cand_y is not None:
            click_x = int(sidebar_w + 0.45 * (chat_start_x - sidebar_w))
            ccx, ccy = to_client_point(hwnd, cur_layout, click_x, found_cand_y)
            post_click_client_point(hwnd, ccx, ccy)
            time.sleep(0.30)  # 等待 Qt5 完成右侧视窗切换渲染
            # 🔥 纠偏后二次核验：重新抓图仅裁切顶栏 ROI 复核，绝不盲信点击一定生效（防串发红线）
            img_chk, _, _ = grab_wechat_window(hwnd)
            if not img_chk:
                log(f"🚫 [安全熔断] 纠偏后无法抓图复核顶栏，放弃本次发送防串发！")
                return False
            chk_W, chk_H = img_chk.size
            chk_layout = compute_wechat_layout(chk_W, chk_H, img_chk)
            chk_rois = get_wechat_roi_boxes(chk_layout)
            res_hdr = ocr_crop_roi(img_chk, chk_rois["header"], max_w=1000)
            chk_title = extract_active_chat_title(res_hdr, chk_layout)
            if not (chk_title and is_name_matched_strict(chk_title, [target])[0]):
                log(f"🚫 [安全熔断] 纠偏后顶栏仍为【{chk_title or '非目标'}】，点击未生效，放弃本次发送防串发！")
                return False
            cur_W, cur_H, cur_layout = chk_W, chk_H, chk_layout
            log(f"🎯 [后台静默纠偏] 已重新切入【{target}】聊天视窗（顶栏复核通过）")
        else:
            log(f"🚫 [安全熔断] 未在列表中定位到目标【{target}】，放弃本次发送以防串发！")
            return False
            
    log(f"📤 正在回复【{target}】: {final_reply}")
    
    # 方案 A：全程 PostMessage 投递 —— 不写剪贴板（锁屏后剪贴板会被安全桌面隔离），
    # 不抢前台焦点（投递不依赖前台窗口），因此锁屏 / 离屏 / 窗口被遮挡时都能正常发送。

    send_success = False
    send_unverified = False
    
    for attempt in range(1, 3):
        # 1. 发送前基线图像抓取 (用于差分验收)
        img_pre, _, _ = grab_wechat_window(hwnd)
        if not img_pre:
            log(f"⚠️ [发送前基线抓图失败(尝试 {attempt}/2)] 本轮跳过，避免盲发")
            break

        # 2. 点击输入框聚焦（PostMessage 投递，不抢焦点、不移动物理鼠标）
        input_safe_y = int(cur_H - cur_layout["input_h"] * 0.55)
        input_safe_x = int(cur_layout["chat_start_x"] + 0.40 * (cur_W - cur_layout["chat_start_x"]))
        ccx, ccy = to_client_point(hwnd, cur_layout, input_safe_x, input_safe_y)
        post_click_client_point(hwnd, ccx, ccy)
        time.sleep(0.08)

        # 3. 清掉输入框残留，避免上次失败的文字与本次拼在一起发出去
        post_clear_input(hwnd, 24)
        time.sleep(0.05)

        # 4. 逐字投递正文（WM_CHAR）+ 回车发送（WM_KEYDOWN VK_RETURN）
        typed = post_type_text(hwnd, final_reply)
        if typed <= 0:
            log(f"⚠️ [文字投递失败(尝试 {attempt}/2)] 未能写入输入框")
            time.sleep(0.15)
            continue
        time.sleep(0.05)
        if not post_press_enter(hwnd):
            log(f"未能向【{target}】投递回车键。")
            break
                
        # 回车后只重查画面，避免微信已发出但气泡还没显示时重复发送。
        send_success = True
        send_unverified = True
        deadline = time.monotonic() + 5.0
        while True:
            time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
            img_post, _, _ = grab_wechat_window(hwnd)
            if verify_diff_bubble_success(img_pre, img_post, cur_layout) is True:
                send_unverified = False
                break
            if time.monotonic() >= deadline:
                break
        break
            

        
    if send_success and send_unverified:
        log(f"已尝试回复【{target}】，未能从画面确认发送结果，请查看聊天记录。")
        return None  # 已投递回车，避免重复发送；对话历史只收录已确认的回复。
    elif send_success:
        log(f"✅ [后台静默秒回成功] 已回复【{target}】！(物理鼠标 0 移动，瞬态焦点已复原)")
    else:
        log(f"未能向【{target}】发送回复。")
        
    return send_success

# =============================================================================
# 7. 左右双轨协同感知引擎 (DUAL-TRACK COLLABORATIVE ENGINE)
# =============================================================================
def scan_and_reply_wechat(hwnd):
    global LAST_CHAT_HASH, LAST_SIDEBAR_HASH, LAST_HEADER_HASH, LAST_FULL_SCAN_TIME
    global LAST_LAYOUT_KEY, LAST_HEADER_OCR, LAST_SIDEBAR_OCR, LAST_CHAT_OCR
    ensure_default_desktop()
    cfg = load_config()
    
    img_wechat, rect, scale = grab_wechat_window(hwnd)
    if not img_wechat:
        log_throttled("scan_grab_fail", "⚠️ [抓图失败] 本轮未取得微信窗口画面，已跳过（窗口可能被隐藏或已关闭）")
        return
        
    W, H = img_wechat.size
    if W <= 100 or H <= 100:
        return
        
    arr_wechat = np.array(img_wechat)
    layout = compute_wechat_layout(W, H, arr_wechat)
    rois = get_wechat_roi_boxes(layout)
    
    # -------------------------------------------------------------------------
    # ⚡ 三轨像素级动态感知哨兵 (Pixel Sentinel + 分轨 ROI 哈希缓存，零无效 OCR 空转)
    # -------------------------------------------------------------------------
    crop_x1 = max(0, int(layout["chat_start_x"] + 10))
    crop_y1 = max(0, int(layout["header_h"] + 10))
    crop_x2 = min(W, int(W - 5))
    crop_y2 = min(H, int(H - int(layout["input_h"] * 0.70)))
    
    chat_patch = arr_wechat[crop_y1:crop_y2, crop_x1:crop_x2]
    curr_chat_hash = hashlib.md5(chat_patch.tobytes()).hexdigest()
    
    hdr_x1, hdr_y1, hdr_x2, hdr_y2 = rois["header"]
    header_patch = arr_wechat[hdr_y1:hdr_y2, hdr_x1:hdr_x2]
    curr_header_hash = hashlib.md5(header_patch.tobytes()).hexdigest()
    
    sidebar_patch = arr_wechat[:, :layout["chat_start_x"]]
    sr, sg, sb = sidebar_patch[:, :, 0].astype(int), sidebar_patch[:, :, 1].astype(int), sidebar_patch[:, :, 2].astype(int)
    red_mask = (sr >= 190) & (sg <= 115) & (sb <= 115) & (sr > sg + 55)
    has_red_pixels = np.sum(red_mask) >= 15
    
    curr_sidebar_hash = hashlib.md5(sidebar_patch.tobytes()).hexdigest()
    now_ts = time.time()
    
    layout_key = (
        W, H,
        layout["sidebar_w"], layout["chat_start_x"],
        layout["header_h"], layout["input_h"],
    )
    layout_changed = (layout_key != LAST_LAYOUT_KEY)
    header_changed = layout_changed or (curr_header_hash != LAST_HEADER_HASH) or (LAST_HEADER_OCR is None)
    sidebar_changed = layout_changed or (curr_sidebar_hash != LAST_SIDEBAR_HASH) or (LAST_SIDEBAR_OCR is None)
    chat_changed = layout_changed or (curr_chat_hash != LAST_CHAT_HASH) or (LAST_CHAT_OCR is None)
    
    # 若三轨画面均无像素变动、无红点、无待重试任务且距离上次扫描 < 1.0 秒：直接 20ms 极速放行！
    if (not header_changed) and (not sidebar_changed) and (not chat_changed) and not has_red_pixels and not SEND_FAIL_RETRY and (now_ts - LAST_FULL_SCAN_TIME) < 1.0:
        return
        
    LAST_LAYOUT_KEY = layout_key
    LAST_HEADER_HASH = curr_header_hash
    LAST_SIDEBAR_HASH = curr_sidebar_hash
    LAST_CHAT_HASH = curr_chat_hash
    LAST_FULL_SCAN_TIME = now_ts
    
    # 按需分轨局部 ROI 精准裁剪 OCR（未变动区域 0ms 直接复用缓存，非白名单静态红点不再空转整窗 OCR）
    if header_changed:
        LAST_HEADER_OCR = ocr_crop_roi(img_wechat, rois["header"], max_w=1000)
    if sidebar_changed:
        LAST_SIDEBAR_OCR = ocr_crop_roi(img_wechat, rois["sidebar"], max_w=800)
    if chat_changed:
        LAST_CHAT_OCR = ocr_crop_roi(img_wechat, rois["chat"], max_w=1280)
        
    res_header = LAST_HEADER_OCR or []
    res_sidebar = LAST_SIDEBAR_OCR or []
    res_chat = LAST_CHAT_OCR or []
    if not (res_header or res_sidebar or res_chat):
        log_throttled("empty_scan", "截图中没有识别到会话名称或聊天文字，本轮跳过。", 60)
        return
        
    whitelist_mode = cfg.get("whitelist_mode", True)
    whitelist = [w for w in (cfg.get("whitelist") or []) if isinstance(w, str)]
    blacklist = [b for b in (cfg.get("blacklist") or []) if isinstance(b, str)]
    ignored_keywords = cfg.get("ignored_keywords", [])

    def is_valid_non_whitelist_target(name_str):
        if not name_str or not str(name_str).strip():
            return False
        n = str(name_str).strip()
        if len(n) == 1 and not n.isalpha():
            return False
        if any(b_name in n for b_name in blacklist if b_name.strip()):
            return False
        # 群聊防火墙：精准检测群人数标识 (如 "(25)"、" (25)") 与群关键词，排除消息预览中的量词数字 (如 "(2)楼"、"(5)分")
        if is_group_chat_name(n):
            return False
        if n in ["微信", "搜索", "文件传输助手", "朋友圈", "订阅号", "服务通知", "腾讯新闻"]:
            return False
        return True
    
    sidebar_w = layout["sidebar_w"]
    chat_start_x = layout["chat_start_x"]
    
    # -------------------------------------------------------------------------
    # 轨 1: 左侧会话全局看板 (提取高浓度绿色激活项 & 红点列表)
    # -------------------------------------------------------------------------
    session_items = []
    for b, txt, sc in res_sidebar:
        cx = (b[0][0] + b[1][0]) / 2.0
        cy = (b[0][1] + b[2][1]) / 2.0
        if sidebar_w <= cx <= chat_start_x and (layout["header_h"] + 5) <= cy <= (layout["total_h_px"] - 20):
            session_items.append((cy, cx, txt.strip(), b))
            
    session_items.sort(key=lambda x: x[0])
    
    active_green_text = None
    max_green_count = 0
    red_badge_candidates = []
    
    for cy, cx, text_clean, b in session_items:
        if any(b_name in text_clean for b_name in blacklist if b_name.strip()):
            continue
            
        # 统计该行绿色像素强度 (寻找真正被激活的会话，转 int 杜绝浅色背景回绕溢出)
        min_y = max(0, int(cy - 18))
        max_y = min(H, int(cy + 18))
        patch = arr_wechat[min_y:max_y, sidebar_w:chat_start_x]
        pr, pg, pb = patch[:, :, 0].astype(int), patch[:, :, 1].astype(int), patch[:, :, 2].astype(int)
        green_pixels = np.sum((pg > pr + 25) & (pg > pb + 25) & (pg > 80))
        
        if green_pixels > 1200 and green_pixels > max_green_count:
            max_green_count = green_pixels
            active_green_text = text_clean
            
        # 判定是否有新消息红点 (基于文字动态几何锚定)
        if whitelist_mode:
            matched, target = is_name_matched_strict(text_clean, whitelist, sidebar=True)
        else:
            matched = is_valid_non_whitelist_target(text_clean)
            # 提取纯净的好友昵称（剥离行首红点计数与尾部消息预览）
            clean_name = re.sub(r'^\d{1,2}(?=[^\d])', '', text_clean).strip()
            target = re.split(r'\s+', clean_name, maxsplit=1)[0].strip()
        if matched and has_red_badge_by_text_anchor(arr_wechat, b, layout):
            red_badge_candidates.append((cy, target))
                
    # -------------------------------------------------------------------------
    # 轨 2: 右侧微观聊天区 (提取顶栏标题 & 消息气泡)
    # -------------------------------------------------------------------------
    active_right_title = extract_active_chat_title(res_header, layout)
    
    # -------------------------------------------------------------------------
    # 🌟 会话目标识别与门禁 (Whitelist Gating / Non-Whitelist Firewall)
    # -------------------------------------------------------------------------
    current_active_target = None
    
    if whitelist_mode:
        # 白名单模式：必须精准命中白名单中的指定好友
        if active_right_title:
            matched_right, right_target = is_name_matched_strict(active_right_title, whitelist)
            if matched_right:
                current_active_target = right_target
                
        if not current_active_target and active_green_text:
            matched_left, left_target = is_name_matched_strict(active_green_text, whitelist, sidebar=True)
            if matched_left:
                current_active_target = left_target
    else:
        # 非白名单模式：允许回复普通单人好友，强制过滤黑名单、服务号与群聊
        if active_right_title and is_valid_non_whitelist_target(active_right_title):
            current_active_target = active_right_title.strip()
        elif active_green_text and is_valid_non_whitelist_target(active_green_text):
            clean_green = re.sub(r'^\d{1,2}(?=[^\d])', '', active_green_text).strip()
            current_active_target = re.split(r'\s+', clean_green, maxsplit=1)[0].strip()
    
    if has_red_pixels and not current_active_target and not red_badge_candidates:
        log_throttled("unmatched_red", "左侧有红色提示，未匹配到允许回复的会话。", 60)
    if current_active_target:
        enable_image_vision = bool(cfg.get("enable_image_vision", True))
        enable_voice_to_text = bool(cfg.get("enable_voice_to_text", True))

        first_batch = current_active_target not in LAST_PROCESSED_SIGNATURE
        row_unread = any(name == current_active_target for _, name in red_badge_candidates)
        if first_batch and not row_unread and has_red_pixels and active_right_title == current_active_target:
            # 选中行的行名可能被 OCR 漏读；用顶栏确认对象，再定位选中行头像。
            row_unread = selected_row_has_badge(arr_wechat, layout)
        if first_batch and row_unread:
            STARTUP_UNREAD.add(current_active_target)
        if first_batch and current_active_target not in STARTUP_HISTORY and not row_unread and current_active_target not in STARTUP_UNREAD:
            log_throttled(("startup_history", current_active_target),
                          f"首次看到【{current_active_target}】，没有识别到该会话的红点，记录当前画面，后续只处理新增消息。", 60)

        def read_batch(rows, frame):
            if mv_engine is not None:
                candidates = mv_engine.find_avatar_bubbles(frame, layout)
                center = (layout["chat_start_x"] + frame.width) / 2
                right_rows = [row for row in rows if row[0][1][0] > center
                              and not any(box[1] <= (row[0][0][1] + row[0][2][1]) / 2 < box[3]
                                          for box, _, _ in candidates)]
                outgoing = parse_chat_bubbles_chromatic(right_rows, frame, layout, ignored_keywords)
                bottom = mv_engine._get_last_outgoing_bottom_y(outgoing, layout)
                candidates = [candidate for candidate in candidates if candidate[0][1] >= bottom]
                keys = [
                    {"first_y": box[1], "img_hash": mv_engine.compute_image_perceptual_hash(frame.crop(box))}
                    for box, _, _ in candidates
                ]
                last_reply = next((bubble["text"] for bubble in reversed(outgoing)
                                   if not bubble["is_incoming"]), None)
                full_sig = (current_active_target, last_reply, tuple(key["img_hash"] for key in keys))
                cutoff = -1
                if first_batch:
                    time_rows = [row for row in rows if is_chat_time_label(row[1].strip(), row[0], center)
                                 and not any(box[1] <= (row[0][0][1] + row[0][2][1]) / 2 < box[3]
                                             for box, _, _ in candidates)]
                    cutoff = startup_chat_cutoff(current_active_target, time_rows, keys, layout)
                elif (previous := LAST_PROCESSED_SIGNATURE.get(current_active_target)) and previous[:2] == full_sig[:2]:
                    old_keys = previous[2]
                    if isinstance(old_keys, tuple):
                        new_keys = full_sig[2]
                        for overlap in range(min(len(old_keys), len(new_keys)), 0, -1):
                            if old_keys[-overlap:] == new_keys[:overlap]:
                                cutoff = keys[overlap - 1]["first_y"]
                                break
                selected = [(candidate, key) for candidate, key in zip(candidates, keys)
                            if key["first_y"] > cutoff]
                current_sig = (current_active_target, last_reply,
                               tuple(key["img_hash"] for _, key in selected))
                if not selected or current_sig == LAST_PROCESSED_SIGNATURE.get(current_active_target):
                    return [], "", [], current_sig, full_sig, False
                cached = PENDING_REPLY_CACHE.get(current_active_target)
                if cached and cached[0] == current_sig:
                    return [{"kind": "待发回复"}], "", [], current_sig, full_sig, False
                messages, unresolved = mv_engine.read_avatar_messages(
                    hwnd, frame, [candidate for candidate, _ in selected], ocr_engine,
                    lambda x, y: to_client_point(hwnd, layout, x, y),
                    images=enable_image_vision, voice=enable_voice_to_text,
                    ignored=BUILTIN_IGNORED_KEYWORDS + [
                        word for word in (ignored_keywords or []) if isinstance(word, str) and word.strip()
                    ],
                )
                text = "，".join(message["text"] for message in messages if message.get("text"))
                images = [message for message in messages if message.get("data_url")]
                return messages, text, images, current_sig, full_sig, unresolved

            # 视觉模块不可用时，保留纯文字读取。
            bubbles = parse_chat_bubbles_chromatic(rows, frame, layout, ignored_keywords)
            images = []
            all_pending, _ = extract_pending_incoming_messages(bubbles)
            last_reply = next((b["text"] for b in reversed(bubbles) if not b["is_incoming"]), None)

            def signature(text, pictures):
                return (current_active_target, last_reply, text, tuple(im["img_hash"] for im in pictures))

            full_text = "，".join(b["text"] for b in all_pending)
            full_sig = signature(full_text, images)
            if not first_batch:
                return all_pending, full_text, images, full_sig, full_sig, False
            cutoff = startup_chat_cutoff(current_active_target, rows, images, layout)
            # 在合并多行文字前截断，避免把上一条历史消息带进回复。
            new_rows = [row for row in rows if (row[0][0][1] + row[0][2][1]) / 2 > cutoff]
            if len(new_rows) != len(rows):
                scoped = parse_chat_bubbles_chromatic(
                    new_rows, frame, layout, ignored_keywords, skip_voice_duration=enable_voice_to_text
                ) if new_rows else []
                all_pending, _ = extract_pending_incoming_messages(scoped)
            text = "，".join(b["text"] for b in all_pending)
            return all_pending, text, images, signature(text, images), full_sig, False

        pending_bubbles, combined_text, pending_images, current_sig, full_sig, unresolved = read_batch(res_chat, img_wechat)
        if unresolved:
            log_throttled(("message_read_retry", current_active_target),
                          f"【{current_active_target}】有消息尚未读取成功，下轮重试。", 60)
            return

        has_pending_msg = bool(pending_bubbles)
        if row_unread and not has_pending_msg:
            log_throttled(("empty_unread", current_active_target),
                          f"【{current_active_target}】有红点，但没有识别到可回复的新气泡。", 60)
        # 🔥 第一道铁闸：只要当前好友有未回复新消息（文字或图片），绝对锁定在当前窗口就地秒回！
        if has_pending_msg:
            if LAST_PROCESSED_SIGNATURE.get(current_active_target) != current_sig:
                # 退避门禁：同一签名发送失败后，等待期内直接返回，绝不重复走 OCR / 大模型 / 发送
                _fail_state = SEND_FAIL_RETRY.get(current_sig)
                if isinstance(_fail_state, tuple) and (time.time() - _fail_state[1]) < SEND_RETRY_GAP_SECONDS:
                    return
                
                # 🌟 极速动态像素沉降判定 (Dynamic Pixel Settling):
                # 短暂等待 0.35 秒 (人类打字发句最小停顿)，若右侧气泡像素无变动，立即判定发送完毕直接交由 AI！
                # 若检测到右侧像素哈希发生改变（连发新气泡或图文连发），等待 0.15 秒沉降后增量聚合！
                time.sleep(0.35)
                img_latest, _, _ = grab_wechat_window(hwnd)
                if img_latest:
                    latest_patch = np.array(img_latest)[crop_y1:crop_y2, crop_x1:crop_x2]
                    new_chat_hash = hashlib.md5(latest_patch.tobytes()).hexdigest()
                    if new_chat_hash != curr_chat_hash:
                        time.sleep(0.15) # 等待微信 Qt5 文字渲染排版彻底完成
                        img_settled, _, _ = grab_wechat_window(hwnd)
                        if img_settled:
                            res_lat = ocr_crop_roi(img_settled, (crop_x1, crop_y1, crop_x2, crop_y2), max_w=None)
                            pending_lat, combined_lat, imgs_lat, current_sig, full_sig, unresolved = read_batch(res_lat, img_settled)
                            if unresolved:
                                return
                            if pending_lat:
                                pending_bubbles = pending_lat
                                combined_text = combined_lat
                                pending_images = imgs_lat
                                if current_sig == LAST_PROCESSED_SIGNATURE.get(current_active_target):
                                    return
                                retry = SEND_FAIL_RETRY.get(current_sig)
                                if retry and time.time() - retry[1] < SEND_RETRY_GAP_SECONDS:
                                    return
                            else:
                                return
                        
                _cached = PENDING_REPLY_CACHE.get(current_active_target)
                final_reply = None
                if _cached and _cached[0] == current_sig:
                    # 上一轮已经为这条消息生成过回复、只是没发出去：直接复用，不再消耗大模型额度
                    final_reply = _cached[1]
                    log(f"♻️ [复用待发回复] 好友【{current_active_target}】沿用上轮已生成的回复，本轮不再调用大模型")
                else:
                    typed = mv_engine is not None
                    count = len(pending_bubbles)
                    if typed:
                        summary = mv_engine.summarize_message_types(pending_bubbles)
                    else:
                        summary = "、".join(f"文字 1 条：{bubble['text']}" for bubble in pending_bubbles)
                    log(f"\n📩 收到好友【{current_active_target}】{count} 条新消息（{summary}）")
                    unread_count = sum(bool(bubble.get("ocr_unread")) for bubble in pending_bubbles)
                    if unread_count:
                        usable_count = count - unread_count
                        action = f"只回复其余 {usable_count} 条有内容的消息" if usable_count else "本批不予回复"
                        log(f"【{current_active_target}】{unread_count} 条文字经 OCR 未读出内容，可能是空格或单个符号，已跳过。{action}。")
                        if not usable_count:
                            LAST_PROCESSED_SIGNATURE[current_active_target] = full_sig
                            STARTUP_HISTORY.pop(current_active_target, None)
                            STARTUP_UNREAD.discard(current_active_target)
                            return
                    if any(bubble.get("kind") == "语音" and bubble.get("text") == "语音转写未读出"
                           for bubble in pending_bubbles):
                        log(f"【{current_active_target}】有语音的转写文字未读出。")
                    content = mv_engine.build_typed_message_content(pending_bubbles) if typed else combined_text
                    history = API_CONVERSATION_HISTORY.setdefault(current_active_target, [])
                    history.append({"role": "user", "content": content})
                    prompt_text = combined_text
                    if mv_engine is not None and any(h in combined_text for h in mv_engine.VOICE_FAIL_HINTS):
                        prompt_text = "（好友发来一段语音但系统无法识别语音内容，请用主人自然口语礼貌告诉对方刚那条语音没听清、让打字说一下）"
                    if typed:
                        ai_reply = generate_ai_reply(current_active_target, prompt_text, images=pending_images,
                                                     typed_content=content)
                    else:
                        ai_reply = generate_ai_reply(current_active_target, prompt_text, images=pending_images)
                    if ai_reply:
                        prefix = cfg.get("reply_prefix", "") if cfg.get("include_prefix", False) else ""
                        final_reply = f"{prefix}{ai_reply}"
                        PENDING_REPLY_CACHE[current_active_target] = (current_sig, final_reply)
                    else:
                        # 生成回复为空（未填 Key / API 异常 / 网络抖动），登记签名防空转
                        log(f"⚠️ [AI生成跳过] 好友【{current_active_target}】消息未获得有效AI回复 (API超时/网络抖动或未配Key)，登记签名防空转。")
                        LAST_PROCESSED_SIGNATURE[current_active_target] = full_sig

                if final_reply:
                    # 拟人打字思考延迟 (防高频回复)
                    reply_delay = cfg_float(cfg, "reply_delay_seconds", 0.0)
                    if reply_delay > 0:
                        time.sleep(reply_delay)

                    # 执行发送
                    sent = send_reply_instant(hwnd, rect, layout, current_active_target, final_reply)
                    if sent is True:
                        API_CONVERSATION_HISTORY[current_active_target].append(
                            {"role": "assistant", "content": final_reply}
                        )
                    if sent is not False:
                        LAST_PROCESSED_SIGNATURE[current_active_target] = full_sig
                        SEND_FAIL_RETRY.pop(current_sig, None)
                        PENDING_REPLY_CACHE.pop(current_active_target, None)
                    else:
                        _prev = SEND_FAIL_RETRY.get(current_sig)
                        fail_count = ((_prev[0] if isinstance(_prev, tuple) else 0) + 1)
                        SEND_FAIL_RETRY[current_sig] = (fail_count, time.time())
                        if fail_count >= 2:
                            # 连续 2 次发送脱靶（窗口被隐藏/遮挡等），锁定签名放弃，防重试风暴消耗额度
                            LAST_PROCESSED_SIGNATURE[current_active_target] = full_sig
                            SEND_FAIL_RETRY.pop(current_sig, None)
                            PENDING_REPLY_CACHE.pop(current_active_target, None)
                            log(f"🚫 [重试超限熔断] 好友【{current_active_target}】消息连续 2 次发送脱靶，已放弃该条回复以防死循环。")
                        else:
                            log(f"向【{current_active_target}】发送失败，后续扫描时会重试这条回复。")

                if current_active_target in LAST_PROCESSED_SIGNATURE and first_batch:
                    STARTUP_HISTORY.pop(current_active_target, None)
                    STARTUP_UNREAD.discard(current_active_target)
                # 本次已处理新消息，返回结束本轮调度
                return
            elif current_sig in SEND_FAIL_RETRY:
                # 处于重试等待中，坚守当前窗口
                return

    # -------------------------------------------------------------------------
    # 处理完当前会话后，切换到其他允许回复的未读会话。
    # -------------------------------------------------------------------------
    if red_badge_candidates:
        now_ts = time.time()
        valid_candidates = []
        for cand_y, cand_target in red_badge_candidates:
            if current_active_target and cand_target == current_active_target:
                continue
            if active_right_title and is_name_matched_strict(active_right_title, [cand_target])[0]:
                continue
            # 防空转冷却：若 3 秒内刚点击过该联系人且未产生新回复，跳过防死循环
            if cand_target in LAST_CLICKED_CANDIDATE_TIME and (now_ts - LAST_CLICKED_CANDIDATE_TIME[cand_target]) < 3.0:
                continue
            valid_candidates.append((cand_y, cand_target))
            
        if valid_candidates:
            cand_y, cand_target = valid_candidates[0]
            # 打开会话可能清除红点，保留点击前已确认的未读状态。
            if cand_target not in LAST_PROCESSED_SIGNATURE:
                STARTUP_UNREAD.add(cand_target)
            LAST_CLICKED_CANDIDATE_TIME[cand_target] = now_ts
            friend_label = "白名单好友" if any(name.strip() == cand_target for name in whitelist) else "好友"
            log(f"\n🔔 发现{friend_label}【{cand_target}】有未读消息，正在切换会话")
            # 纯后台消息点击切换会话，不激活微信、不抢键盘焦点（离屏可用，与发送前纠偏同款点击）
            
            # 点击左侧联系人项目中心位置 (sidebar_w + 0.45*(chat_start_x - sidebar_w), cand_y)
            click_x = int(layout["sidebar_w"] + 0.45 * (layout["chat_start_x"] - layout["sidebar_w"]))
            ccx, ccy = to_client_point(hwnd, layout, click_x, cand_y)
            post_click_client_point(hwnd, ccx, ccy)
            time.sleep(0.35) # 充分等待 Qt5 引擎将右侧所有新消息气泡 100% 渲染绘制完成

            # 微信 4.x 会忽略后台 PostMessage 点击，这里必须校验切换是否真的生效
            if active_chat_name(hwnd) != cand_target:
                activate_wechat(hwnd)
                time.sleep(0.20)
                real_click_client_point(hwnd, ccx, ccy)
                time.sleep(0.35)
                if active_chat_name(hwnd) != cand_target:
                    log_throttled("switch_fail",
                                  "⚠️ [切换失败] 微信 4.x 未响应会话切换点击：请让微信主窗口正常显示在桌面上"
                                  "（收进托盘 / 窗口被隐藏时 Qt 会忽略点击），必要时手动点开该会话一次。", 45.0)
            
            # 强制重置三轨像素哨兵与 ROI OCR 缓存，确保切入后下个周期 100% 触发新鲜识别
            reset_scan_caches(chat_only=False)
            
            # 消除函数递归，直接返回交由外层主循环自然调度，彻底杜绝调用栈累积与内存堆叠
            return

# =============================================================================
# 8. DAEMON MAIN LOOP
# =============================================================================
def main_loop():
    try:
        with open(PID_FILE, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
    except Exception:
        pass
        
    scan_interval = (5, 20)
    log(f"微信自动回复已启动。每轮扫描结束后，随机等待 {scan_interval[0]}～{scan_interval[1]} 秒再检查新消息。")
    
    while True:
        try:
            hwnd, ver = get_wechat_hwnd()
            if hwnd:
                scan_and_reply_wechat(hwnd)
            else:
                log_throttled("no_hwnd", "⚠️ [窗口未找到] 未检测到微信主窗口（微信可能已退出或被隐藏），持续重试中...")
        except Exception as e:
            log(f"⚠️ [主循环未捕获异常] {e}")
        time.sleep(random.uniform(*scan_interval))

if __name__ == "__main__":
    main_loop()
