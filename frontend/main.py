"""AI 标注训练软件 —— 前端桌面入口。

运行：
    python -m frontend.main

依赖后端 FastAPI 服务运行在 http://127.0.0.1:8100
"""
import os
import subprocess
import sys
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

from envmanger.envmanger import ensure_environment

ensure_environment(["common", "ui"])

from PyQt6.QtWidgets import QApplication, QMessageBox

from frontend.ui.common.fa_icons import logo_icon
from frontend.ui.main.main_window import MainWindow
from frontend.ui.theme import apply_theme

ROOT = Path(__file__).resolve().parents[1]
_app: QApplication | None = None
_window: MainWindow | None = None
_backend: subprocess.Popen | None = None


def _api_base() -> str:
    return os.environ.get("AILABELING_API_URL", "http://127.0.0.1:8100").rstrip("/")


def _backend_alive(base: str) -> bool:
    try:
        with urllib.request.urlopen(base + "/api/health", timeout=1.5) as resp:
            return resp.status == 200
    except Exception:  # noqa: BLE001
        return False


def _ensure_local_backend() -> None:
    """后端未运行时自动拉起本地后端（兼容从 IDE 直接运行 frontend/main.py）。"""
    global _backend
    base = _api_base()
    if _backend_alive(base):
        return
    parsed = urllib.parse.urlparse(base)
    host = parsed.hostname or "127.0.0.1"
    if host not in ("127.0.0.1", "localhost"):
        return
    port = parsed.port or 8100
    proc = subprocess.Popen(
        [sys.executable, "-m", "backend.main", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
    )
    deadline = time.time() + 20.0
    while time.time() < deadline:
        if _backend_alive(base):
            _backend = proc
            print(f"[frontend] 已自动启动后端：{base}")
            return
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    if proc.poll() is None:
        proc.terminate()


def _stop_local_backend() -> None:
    global _backend
    proc, _backend = _backend, None
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


def _install_excepthook() -> None:
    """Qt 槽函数中未捕获异常时提示错误，而不是让 PyQt 直接中止进程。"""
    def _hook(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        traceback.print_exception(exc_type, exc, tb)
        try:
            QMessageBox.critical(None, "程序异常", f"{exc}\n\n详情见命令行输出。")
        except Exception:  # noqa: BLE001
            pass
    sys.excepthook = _hook


def main() -> int:
    global _app, _window
    _app = QApplication(sys.argv)
    _install_excepthook()
    _app.setApplicationName("AI 标注训练软件")
    apply_theme(_app)
    icon = logo_icon()
    if not icon.isNull():
        _app.setWindowIcon(icon)

    _ensure_local_backend()
    _window = MainWindow()
    _window.show()
    try:
        return _app.exec()
    finally:
        _stop_local_backend()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        traceback.print_exc()
        try:
            QMessageBox.critical(None, "程序异常", f"{exc}\n\n详情见命令行输出。")
        except Exception:
            pass
        sys.exit(1)