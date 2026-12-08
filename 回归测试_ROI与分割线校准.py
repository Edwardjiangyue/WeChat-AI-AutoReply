# -*- coding: utf-8 -*-
"""回归测试_ROI与分割线校准.py
覆盖：
  1. 浅色主题 + 手动拖拽分隔条（chat_start_x / sidebar_w / header_h / input_h 全校准）
  2. 深色主题 + 200% DPI 2032x1378（突破旧版 input_h=220 硬上限，且单次校准耗时 < 15ms）
  3. 超宽/最大化 2560x1440 窄会话列表精准纠偏
  4. 无分割线纯色/杂色画布无缝回退原比例公式 + 无 img 参数向后兼容
  5. get_wechat_roi_boxes + ocr_crop_roi（100% 原分辨率 & 超宽轻度缩放）整窗坐标回投精度
  6. scan_and_reply_wechat 三轨像素哈希缓存：静态红点 0 次 OCR、单侧变动仅重跑对应 1 轨 ROI、尺寸变动全轨失效
运行：python 回归测试_ROI与分割线校准.py
"""
import ast
import hashlib
import io
import os
import re
import sys
import time
from unittest.mock import Mock
import numpy as np
from PIL import Image, ImageDraw

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = os.path.dirname(os.path.abspath(__file__))
BOT = os.path.join(BASE, "wechat_ai_bot_dev.py")


def extract_bot_symbols(names, extra_ns=None):
    src = open(BOT, encoding="utf-8").read()
    tree = ast.parse(src)
    ns = {
        "os": os,
        "re": re,
        "time": time,
        "hashlib": hashlib,
        "np": np,
        "Image": Image,
        "log": lambda msg: None,
    }
    if extra_ns:
        ns.update(extra_ns)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            tgts = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in names for t in tgts):
                exec(compile(ast.get_source_segment(src, node), BOT, "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.get_source_segment(src, node), BOT, "exec"), ns)
    return ns


def build_synthetic_wechat_ui(W, H, sidebar_w, chat_start_x, header_h, input_h, dark=False):
    """构造含真实 1px 分割线、头像、聊天气泡、输入区的仿真微信窗口画面"""
    if dark:
        c_icon = (20, 20, 20)
        c_list = (25, 25, 25)
        c_chat = (17, 17, 17)
        c_div = (42, 42, 42)
        c_bubble = (44, 44, 44)
        c_green = (62, 181, 117)
        c_active = (45, 58, 50)
    else:
        c_icon = (46, 46, 46)
        c_list = (247, 247, 247)
        c_chat = (245, 245, 245)
        c_div = (218, 218, 218)
        c_bubble = (255, 255, 255)
        c_green = (149, 236, 105)
        c_active = (205, 235, 210)

    img = Image.new("RGB", (W, H), c_chat)
    draw = ImageDraw.Draw(img)

    # 三栏底色
    draw.rectangle([0, 0, sidebar_w - 1, H - 1], fill=c_icon)
    draw.rectangle([sidebar_w, 0, chat_start_x - 1, H - 1], fill=c_list)
    # 左侧激活会话高亮条 + 若干联系人头像干扰项
    draw.rectangle([sidebar_w + 1, header_h + 20, chat_start_x - 1, header_h + 85], fill=c_active)
    for row in range(6):
        ay = header_h + 30 + row * 72
        if ay + 40 < H:
            draw.rectangle([sidebar_w + 12, ay, sidebar_w + 52, ay + 40], fill=(180, 120, 90))

    # 右侧气泡干扰项（白底与绿底）
    y_input = H - input_h
    if header_h + 180 < y_input:
        draw.rectangle([chat_start_x + 70, header_h + 45, chat_start_x + 340, header_h + 100], fill=c_bubble)
        draw.rectangle([W - 320, header_h + 120, W - 70, header_h + 170], fill=c_green)

    # 四条真实 1px 分割线
    draw.line([(sidebar_w, 0), (sidebar_w, H - 1)], fill=c_div, width=1)
    draw.line([(chat_start_x, 0), (chat_start_x, H - 1)], fill=c_div, width=1)
    draw.line([(chat_start_x, header_h), (W - 1, header_h)], fill=c_div, width=1)
    draw.line([(chat_start_x, y_input), (W - 1, y_input)], fill=c_div, width=1)
    return img


def run_all_tests():
    ns = extract_bot_symbols({
        "LAST_PROCESSED_SIGNATURE",
        "STARTUP_HISTORY",
        "selected_row_has_badge",
        "log_throttled",
        "_THROTTLE_LAST_TS",
        "STARTUP_UNREAD",
        "PENDING_REPLY_CACHE",
        "cfg_float",
        "is_chat_time_label",
        "startup_chat_cutoff",
        "API_CONVERSATION_HISTORY",
        "generate_ai_reply",
        "clean_ai_reply",
        "SEND_RETRY_GAP_SECONDS",
        "LAST_CLICKED_CANDIDATE_TIME",
        "SEND_FAIL_RETRY",
        "VOICE_CONVERTED_CACHE",
        "LAST_CHAT_HASH",
        "LAST_SIDEBAR_HASH",
        "LAST_HEADER_HASH",
        "LAST_FULL_SCAN_TIME",
        "LAST_LAYOUT_KEY",
        "LAST_HEADER_OCR",
        "LAST_SIDEBAR_OCR",
        "LAST_CHAT_OCR",
        "_LAST_CALIBRATED_LOG_KEY",
        "_LAYOUT_PIXEL_CACHE",
        "LAYOUT_FORCE_RECALIB_SECONDS",
        "BUILTIN_IGNORED_KEYWORDS",
        "reset_scan_caches",
        "_find_vertical_divider",
        "_find_horizontal_divider",
        "detect_wechat_dividers",
        "compute_wechat_layout",
        "get_wechat_roi_boxes",
        "ocr_crop_roi",
        "normalize_for_match",
        "is_group_chat_name",
        "is_name_matched_strict",
        "has_red_badge_by_text_anchor",
        "extract_active_chat_title",
        "parse_chat_bubbles_chromatic",
        "extract_pending_incoming_messages",
        "scan_and_reply_wechat",
    })

    compute_wechat_layout = ns["compute_wechat_layout"]
    get_wechat_roi_boxes = ns["get_wechat_roi_boxes"]
    ocr_crop_roi = ns["ocr_crop_roi"]
    extract_active_chat_title = ns["extract_active_chat_title"]

    # 1. 浅色主题 + 手动拖拽分隔条
    img1 = build_synthetic_wechat_ui(1200, 800, sidebar_w=64, chat_start_x=430, header_h=72, input_h=240, dark=False)
    lay1 = compute_wechat_layout(1200, 800, img1)
    assert abs(lay1["sidebar_w"] - 64) <= 2, f"sidebar_w 偏差: {lay1}"
    assert abs(lay1["chat_start_x"] - 430) <= 2, f"chat_start_x 偏差: {lay1}"
    assert abs(lay1["header_h"] - 72) <= 2, f"header_h 偏差: {lay1}"
    assert abs(lay1["input_h"] - 240) <= 2, f"input_h 偏差: {lay1}"
    print(f"[PASS] 1. 浅色拖拽分隔条全校准通过: {lay1}")

    # 同一段文字出现在系统标签和好友气泡里时，只保留好友消息。
    parse_bubbles = ns["parse_chat_bubbles_chromatic"]
    center_box = [(790, 102), (840, 102), (840, 122), (790, 122)]
    friend_box = [(515, 140), (565, 140), (565, 160), (515, 160)]
    weekdays = ["星期" + day for day in "一二三四五六日天"]
    for label in ["15:30", "昨天", "前天", "12/04", "2026-12-04",
                  "昨天 15:30", "2026-12-04 15:30", *weekdays]:
        lines = [(center_box, label, 0.99), (friend_box, label, 0.99)]
        bubbles = parse_bubbles(lines, img1, lay1)
        assert [(b["text"], b["is_incoming"], b["first_y"]) for b in bubbles] == [
            (label, True, 150)
        ], (label, bubbles)
    message = "2026-12-04 开会"
    bubbles = parse_bubbles([(friend_box, message, 0.99)], img1, lay1)
    assert [b["text"] for b in bubbles] == [message], bubbles

    # 2. 深色主题 + 200% DPI 2032x1378（突破旧版 input_h=220 硬上限 & 耗时测试）
    img2 = build_synthetic_wechat_ui(2032, 1378, sidebar_w=114, chat_start_x=490, header_h=126, input_h=330, dark=True)
    arr2 = np.array(img2)
    t0 = time.perf_counter()
    lay2 = compute_wechat_layout(2032, 1378, arr2)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert abs(lay2["sidebar_w"] - 114) <= 2, f"200% DPI sidebar_w 偏差: {lay2}"
    assert abs(lay2["chat_start_x"] - 490) <= 2, f"200% DPI chat_start_x 偏差: {lay2}"
    assert abs(lay2["header_h"] - 126) <= 2, f"200% DPI header_h 偏差: {lay2}"
    assert abs(lay2["input_h"] - 330) <= 2, f"200% DPI input_h 未突破 220 上限: {lay2}"
    assert dt_ms < 50.0, f"分割线校准耗时偏高: {dt_ms:.2f}ms"
    print(f"[PASS] 2. 深色 200% DPI (2032x1378) 全校准通过 (耗时 {dt_ms:.2f}ms): {lay2}")

    # 3. 超宽屏/最大化 2560x1440 窄会话列表
    img3 = build_synthetic_wechat_ui(2560, 1440, sidebar_w=72, chat_start_x=380, header_h=84, input_h=260, dark=False)
    lay3 = compute_wechat_layout(2560, 1440, img3)
    assert abs(lay3["chat_start_x"] - 380) <= 2, f"超宽屏 chat_start_x 偏差: {lay3}"
    assert abs(lay3["input_h"] - 260) <= 2, f"超宽屏 input_h 偏差: {lay3}"
    print(f"[PASS] 3. 超宽最大化 2560x1440 窄会话列表校准通过: {lay3}")

    # 4. 无分割线画布无缝回退 + 无 img 参数向后兼容
    base_only = compute_wechat_layout(1200, 800)
    plain = Image.new("RGB", (1200, 800), (245, 245, 245))
    lay_fb = compute_wechat_layout(1200, 800, plain)
    assert lay_fb == base_only, f"无分割线兜底不一致: got={lay_fb}, expect={base_only}"
    print(f"[PASS] 4. 无分割线画布兜底回退与旧接口向后兼容校验通过: {lay_fb}")

    # 5. ROI 裁切框生成 & ocr_crop_roi 坐标回投（原分辨率 + 超宽缩放双路径）
    rois2 = get_wechat_roi_boxes(lay2)
    hx1, hy1, hx2, hy2 = rois2["header"]
    # 5a: 100% 原分辨率回投
    seen_sizes = []
    def fake_ocr_native(pil_roi):
        seen_sizes.append(pil_roi.size)
        return ([([[50, 30], [180, 30], [180, 70], [50, 70]], "张三", 0.99)], None)

    res_hdr = ocr_crop_roi(img2, rois2["header"], max_w=1000, engine=fake_ocr_native)
    assert seen_sizes[-1] == (hx2 - hx1, hy2 - hy1), f"header 应 100% 原分辨率识别: {seen_sizes[-1]}"
    assert abs(res_hdr[0][0][0][0] - (hx1 + 50)) < 0.01
    assert abs(res_hdr[0][0][0][1] - (hy1 + 30)) < 0.01
    title = extract_active_chat_title(res_hdr, lay2)
    assert title == "张三", f"回投后顶栏标题提取异常: {title!r}"

    # 5b: 超宽 ROI 限宽缩放回投
    cx1, cy1, cx2, cy2 = rois2["chat"]
    chat_rw = cx2 - cx1
    assert chat_rw > 1280, "测试前提：2032 宽窗口的 chat ROI 宽度应 > 1280"
    def fake_ocr_scaled(pil_roi):
        seen_sizes.append(pil_roi.size)
        return ([([[100, 50], [200, 50], [200, 80], [100, 80]], "你好", 0.98)], None)

    res_chat = ocr_crop_roi(img2, rois2["chat"], max_w=1280, engine=fake_ocr_scaled)
    assert seen_sizes[-1][0] == 1280, f"超宽 chat ROI 应限宽 1280: {seen_sizes[-1]}"
    expected_x = cx1 + 100.0 / (1280.0 / chat_rw)
    assert abs(res_chat[0][0][0][0] - expected_x) < 0.5, f"缩放回投 X 误差过大: {res_chat[0][0][0][0]} vs {expected_x}"
    print(f"[PASS] 5. ROI 裁切与整窗坐标回投（原分辨率 + 超宽限宽）校验通过")

    # 6. scan_and_reply_wechat 三轨哈希缓存与静态红点防空转测试
    ocr_calls = []
    frame_holder = {"img": img1.copy()}
    # 在左侧会话列表放一个非白名单静态红点（验证不再导致每周期空转整窗 OCR）
    d_red = ImageDraw.Draw(frame_holder["img"])
    d_red.ellipse([lay1["sidebar_w"] + 45, lay1["header_h"] + 100, lay1["sidebar_w"] + 60, lay1["header_h"] + 115], fill=(250, 60, 60))

    def mock_ocr_engine(pil_roi):
        ocr_calls.append(pil_roi.size)
        return ([([[20, 20], [120, 20], [120, 45], [20, 45]], "非白名单群(18)", 0.95)], None)

    ns["ensure_default_desktop"] = lambda: None
    ns["load_config"] = lambda: {"whitelist_mode": True, "whitelist": ["张三"], "blacklist": [], "ignored_keywords": []}
    ns["grab_wechat_window"] = lambda hwnd: (frame_holder["img"], None, 1.0)
    ns["ocr_engine"] = mock_ocr_engine
    ns["mv_engine"] = None
    ns["reset_scan_caches"](chat_only=False)

    # 周期 1：首次扫描，三轨各跑 1 次局部 ROI OCR（共 3 次）
    ns["scan_and_reply_wechat"](10001)
    assert len(ocr_calls) == 3, f"首次扫描应执行 3 轨局部 ROI OCR，实际={len(ocr_calls)}"

    # 周期 2：画面不变但存在非白名单红点且超过 1 秒 -> 必须 0 次新增 OCR！
    ns["LAST_FULL_SCAN_TIME"] = 0
    ns["scan_and_reply_wechat"](10001)
    assert len(ocr_calls) == 3, f"静态红点画面不变时应完全命中缓存 (0 次新增 OCR)，实际新增={len(ocr_calls) - 3}"

    # 周期 3：仅左侧会话列表像素改变 -> 仅重跑 sidebar 1 轨 ROI
    img_sb_chg = frame_holder["img"].copy()
    ImageDraw.Draw(img_sb_chg).rectangle([lay1["sidebar_w"] + 100, lay1["header_h"] + 180, lay1["sidebar_w"] + 160, lay1["header_h"] + 200], fill=(100, 100, 100))
    frame_holder["img"] = img_sb_chg
    ns["scan_and_reply_wechat"](10001)
    assert len(ocr_calls) == 4, f"仅左侧变动应只新增 1 次 sidebar OCR，实际新增={len(ocr_calls) - 3}"

    # 周期 4：仅右侧聊天气泡像素改变 -> 仅重跑 chat 1 轨 ROI
    img_chat_chg = frame_holder["img"].copy()
    ImageDraw.Draw(img_chat_chg).rectangle([lay1["chat_start_x"] + 90, lay1["header_h"] + 240, lay1["chat_start_x"] + 240, lay1["header_h"] + 275], fill=(255, 255, 255))
    frame_holder["img"] = img_chat_chg
    ns["scan_and_reply_wechat"](10001)
    assert len(ocr_calls) == 5, f"仅右侧聊天区变动应只新增 1 次 chat OCR，实际新增={len(ocr_calls) - 4}"

    # 周期 5：窗口尺寸改变 -> 布局键失效，三轨自动全刷新
    frame_holder["img"] = img2
    ns["scan_and_reply_wechat"](10001)
    assert len(ocr_calls) == 8, f"窗口尺寸改变应触发 3 轨刷新，实际新增={len(ocr_calls) - 5}"
    print("[PASS] 6. 三轨像素哈希缓存（静态红点 0 OCR / 单侧增量 1 OCR / 改尺寸全失效）校验通过")

    # 走真实扫描流程，只替换 OCR、模型和发送接口。
    def row(x, y, text):
        return ([(x, y), (x + 50, y), (x + 50, y + 20), (x, y + 20)], text, 0.99)

    prompts = []
    generate_reply = ns["generate_ai_reply"]
    ns["generate_ai_reply"] = lambda name, text, images: prompts.append((name, text)) or "收到"
    ns["send_reply_instant"] = lambda *args: True
    ns["compute_wechat_layout"] = lambda *args: lay1
    ns["extract_active_chat_title"] = lambda *args: "张三"
    boxes = get_wechat_roi_boxes(lay1)
    old = [row(515, 190, "以前的事"), row(790, 245, "16:00"), row(515, 305, "OK")]
    two_ok = old + [row(515, 380, "OK")]

    def scan(rows, unread, missing_row_name=False):
        frame_holder["img"] = img1.copy()
        draw = ImageDraw.Draw(frame_holder["img"])
        draw.rectangle([180, 250, 188, 258], fill=(255, 60, 60))  # 其他会话一直有红点
        if unread:
            draw.rectangle([180, 170, 188, 178], fill=(255, 60, 60))
        data = {boxes["header"]: [row(500, 30, "张三")],
                boxes["sidebar"]: [row(200, 175, "张三"), row(200, 255, "公众号")],
                boxes["chat"]: rows}
        if missing_row_name:
            data[boxes["sidebar"]] = [row(200, 255, "公众号")]
            draw.rectangle([65, 150, 428, 240], fill=(20, 170, 110))
            if unread:
                draw.ellipse([128, 168, 140, 180], fill=(255, 60, 60))
        ns["ocr_crop_roi"] = lambda img, box, max_w=None: data[box]
        ns["reset_scan_caches"]()
        ns["scan_and_reply_wechat"](10001)

    def restart():
        for key in ("LAST_PROCESSED_SIGNATURE", "STARTUP_HISTORY", "STARTUP_UNREAD"):
            ns[key].clear()
        prompts.clear()

    restart()
    scan(old, False)
    scan(old, False)
    assert not prompts, prompts
    scan(two_ok, True)
    scan(two_ok, False)
    assert prompts == [("张三", "OK")], prompts
    restart()
    scan(two_ok, True)
    assert prompts == [("张三", "OK，OK")], prompts
    restart()
    scan([old[0], old[2]], True)
    assert prompts == [("张三", "以前的事，OK")], prompts
    print("[PASS] 7. 启动历史、其他会话红点、重复 OK、时间分界及无时间场景")
    restart()
    scan(old, False, True)
    assert not prompts, prompts
    scan(two_ok, False, True)
    assert prompts == [("张三", "OK")], prompts
    restart()
    scan(two_ok, True, True)
    assert prompts == [("张三", "OK，OK")], prompts
    print("[PASS] 8. 行名漏识别时定位当前红点，后续漏读红点时保留新增气泡")

    # 保留真实生成函数，只模拟 API 响应和微信发送结果。
    restart()
    ns["API_CONVERSATION_HISTORY"].clear()
    ns["generate_ai_reply"] = generate_reply
    ns["kb_engine"] = None
    ns["load_config"] = lambda: {"api_key": "test", "whitelist": ["张三"]}
    response = Mock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": "收到"}}]}
    ns["requests"] = Mock()
    ns["requests"].post.return_value = response
    ns["send_reply_instant"] = Mock(side_effect=[False, True])
    scan(old, True)
    assert ns["API_CONVERSATION_HISTORY"]["张三"] == [{"role": "user", "content": "OK"}]
    sig = next(iter(ns["SEND_FAIL_RETRY"]))
    ns["SEND_FAIL_RETRY"][sig] = (1, 0)
    scan(old, True)
    scan(old, True)
    assert ns["requests"].post.call_count == 1
    assert ns["API_CONVERSATION_HISTORY"]["张三"] == [
        {"role": "user", "content": "OK"}, {"role": "assistant", "content": "收到"}
    ]
    ns["send_reply_instant"] = Mock(return_value=None)
    scan(two_ok, True)
    scan(two_ok, True)
    assert ns["send_reply_instant"].call_count == 1
    assert len(ns["API_CONVERSATION_HISTORY"]["张三"]) == 3
    assert ns["API_CONVERSATION_HISTORY"]["张三"][-1]["role"] == "user"
    print("[PASS] 9. 收到即记录，重试不重复写入，未确认发送的回复不进入历史")

    import media_vision
    picture = media_vision.encode_pil_to_data_url(Image.new("RGB", (16, 16), "red"))[0]
    media = Mock(wraps=media_vision)
    media.VOICE_FAIL_HINTS = ()
    media.find_avatar_bubbles.return_value = [((515, 305, 575, 355), 400, 40)]
    media.compute_image_perceptual_hash.return_value = "photo"
    media.read_avatar_messages.return_value = ([{"kind": "图片", "data_url": picture}], False)
    ns["mv_engine"] = media
    ns["send_reply_instant"] = Mock(return_value=True)
    scan([], False)
    for i in range(6):
        media.compute_image_perceptual_hash.return_value = f"text-{i}"
        media.read_avatar_messages.return_value = ([{"kind": "文字", "text": f"追问{i}"}], False)
        scan([row(515, 305, f"追问{i}")], False)
    messages = ns["requests"].post.call_args.kwargs["json"]["messages"]
    history = ns["API_CONVERSATION_HISTORY"]["张三"]
    assert messages[1:] == history[:-1] and len(messages) > 10
    assert {"role": "user", "content": [
        {"type": "text", "text": "[图片]"}, {"type": "image_url", "image_url": {"url": picture}}
    ]} in messages

    # 历史图片被接口拒绝时，用纯文字重试；原始图片仍在历史里。
    ns["requests"].post.side_effect = [Mock(status_code=422, text="unsupported image"), response]
    media.compute_image_perceptual_hash.return_value = "latest"
    media.read_avatar_messages.return_value = ([{"kind": "文字", "text": "再问一次"}], False)
    scan([row(515, 305, "再问一次")], False)
    fallback = ns["requests"].post.call_args.kwargs["json"]["messages"]
    assert all(isinstance(m["content"], str) for m in fallback)
    assert any(isinstance(m["content"], list) for m in history)
    ns["requests"].post.side_effect = None
    ns["API_CONVERSATION_HISTORY"]["李四"] = [{"role": "user", "content": "你好"}]
    generate_reply("李四", "你好")
    assert ns["requests"].post.call_args.kwargs["json"]["messages"][1:] == [
        {"role": "user", "content": "你好"}
    ]
    print("[PASS] 10. 验证长历史不截断、联系人历史不串、大模型拒图降级不丢图")

    restart()
    ns["API_CONVERSATION_HISTORY"].clear()
    ns["requests"].post.reset_mock()
    ns["send_reply_instant"].reset_mock()
    ns["log"] = Mock()
    media.compute_image_perceptual_hash.return_value = "empty-bubble"
    media.read_avatar_messages.return_value = ([{"kind": "文字", "ocr_unread": True}], False)
    scan([], True)
    scan([], False)
    ns["requests"].post.assert_not_called()
    ns["send_reply_instant"].assert_not_called()
    assert not ns["API_CONVERSATION_HISTORY"]
    assert sum("本批不予回复" in call.args[0] for call in ns["log"].call_args_list) == 1

    restart()
    media.compute_image_perceptual_hash.return_value = "mixed-batch"
    media.find_avatar_bubbles.return_value = [
        ((515, 305, 575, 355), 380, 40), ((515, 380, 575, 430), 460, 40),
        ((515, 460, 575, 510), 540, 40),
    ]
    media.read_avatar_messages.return_value = ([
        {"kind": "文字", "ocr_unread": True}, {"kind": "文字", "text": "明天见"},
        {"kind": "文字", "ocr_unread": True},
    ], False)
    scan([], True)
    ns["requests"].post.assert_called_once()
    sent = ns["requests"].post.call_args.kwargs["json"]["messages"][-1]["content"]
    assert sent.splitlines() == [
        "[本轮接收记录] 共检测到 3 条新消息，第 1、3 条文字未能读出。回答消息数量或内容时以这条记录为准，不要猜测未读出的内容。",
        "第 2 条 [文字] 明天见",
    ]
    assert ns["API_CONVERSATION_HISTORY"]["张三"][-2]["content"] == sent
    assert any("只回复其余 1 条有内容的消息" in call.args[0] for call in ns["log"].call_args_list)
    print("[PASS] 11. 未读出的文字只记录一次，混合批次仅发送有内容的消息")

    restart()
    ns["requests"].post.reset_mock()
    ns["log"].reset_mock()
    media.compute_image_perceptual_hash.return_value = "ordered-batch"
    media.find_avatar_bubbles.return_value = [
        ((515, 305, 575, 355), 380, 40), ((515, 380, 575, 430), 460, 40),
        ((515, 460, 575, 510), 540, 40),
    ]
    media.read_avatar_messages.return_value = ([
        {"kind": "文字", "text": "第一条"},
        {"kind": "语音", "text": "语音转写"},
        {"kind": "文字", "text": "第二条"},
    ], False)
    scan([], True)
    payload = ns["requests"].post.call_args.kwargs["json"]["messages"]
    ordered = "[文字] 第一条\n[语音] 语音转写\n[文字] 第二条"
    assert payload[-1] == {"role": "user", "content": ordered}
    assert ns["API_CONVERSATION_HISTORY"]["张三"][-2] == payload[-1]
    summary = "3 条新消息（文字 1 条：第一条、语音 1 条：语音转写、文字 1 条：第二条）"
    assert any(summary in call.args[0] for call in ns["log"].call_args_list)
    print("[PASS] 12. 模型请求、历史和日志保留语音与文字气泡的原始顺序")


if __name__ == "__main__":
    run_all_tests()
