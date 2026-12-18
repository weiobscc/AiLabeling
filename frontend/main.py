"""AI 标注训练软件 —— 前端桌面入口。

运行：
    python -m frontend.main

依赖后端 FastAPI 服务运行在 http://127.0.0.1:8100
"""
import sys
import traceback

from envmanger.envmanger import ensure_environment

ensure_environment(["common", "ui"])

from PyQt6.QtWidgets import QApplication, QMessageBox

from frontend.ui.main.main_window import MainWindow

_app: QApplication | None = None
_window: MainWindow | None = None


def main() -> int:
    global _app, _window
    #你好,sss
    _app = QApplication(sys.argv)
    _app.setApplicationName("AI 标注训练软件")
    _app.setStyle("Fusion")

    _window = MainWindow()
    _window.show()
    return _app.exec()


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