import os
import psutil
import ctypes

# Windows Win32 Console Auto-Hide
try:
    hwnd_console = ctypes.windll.kernel32.GetConsoleWindow()
    if hwnd_console:
        ctypes.windll.user32.ShowWindow(hwnd_console, 0)
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PID_FILE = os.path.join(BASE_DIR, "wechat_bot_dev.pid")

def is_target_bot_process(proc):
    try:
# 只能比对文件名与参数，不能拿含路径的整条命令行匹配：
        # 项目目录名本身就是「微信AI自动回复」，会与 GUI 豁免关键词撞车。
        name = (proc.name() or '').lower()
        cmdline = proc.cmdline() or []
        tokens = []
        for c in cmdline:
            s = str(c).strip().strip('"').strip()
            if not s:
                continue
            if "\\" in s or "/" in s:
                s = os.path.basename(s.replace("\\", "/"))
            tokens.append(s.lower())
        sigs = [name] + tokens
        cmd_str = " ".join(sigs)

        # 1. 严格排除所有形态的 GUI 控制中心 (GUI 绝对豁免，优先判定)
        gui_keywords = [
            "gui", "控制中心", "wechat_bot_gui",
            "微信ai自动回复", "微信ai回复(开发版)", "微信ai回复（开发版）", "微信ai回复-开发版"
        ]
        if any(k in sig for k in gui_keywords for sig in sigs):
            return False

        # 2. 严格排除稳定版与其它无关进程
        if "稳定版" in cmd_str or "wechat_ai_bot_stable" in cmd_str:
            return False

        # 3. 精准命中开发版后台守护核心 (源码模式与打包模式)
        if "wechat_ai_bot_dev" in cmd_str:
            return True
        if "wechat_ai_bot" in cmd_str and "微信ai回复_开发版" in cmd_str:
            return True
    except Exception:
        pass
    return False

def kill_wechat_bot():
    my_pid = os.getpid()
    
    # 1. Kill by PID file
    if os.path.exists(PID_FILE):
        try:
            with open(PID_FILE, "r", encoding="utf-8") as f:
                pid_str = f.read().strip()
            if pid_str:
                pid = int(pid_str)
                if pid != my_pid and psutil.pid_exists(pid):
                    p = psutil.Process(pid)
                    if is_target_bot_process(p):
                        p.kill()
                        print(f"Terminated WeChat Bot Dev by PID {pid}")
        except Exception:
            pass
        try:
            os.remove(PID_FILE)
        except Exception:
            pass

    # 2. Iterate processes and kill only dev bot processes
    for p in psutil.process_iter():
        try:
            if p.pid == my_pid:
                continue
            if is_target_bot_process(p):
                p.kill()
                print(f"Terminated WeChat Bot Dev PID: {p.pid}")
        except Exception:
            pass

if __name__ == "__main__":
    kill_wechat_bot()
