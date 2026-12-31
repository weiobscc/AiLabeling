"""异步预览请求器：防抖 + 后台线程执行 + 过期结果丢弃。"""
from __future__ import annotations

import threading
from typing import Any, Callable

from PyQt6.QtCore import QObject, QTimer, pyqtSignal


class AsyncPreviewRequester(QObject):
    """在后台线程执行预览请求，防抖合并高频触发，仅回调最新请求结果。"""

    ready = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)

    def __init__(self, parent=None, delay_ms: int = 140) -> None:
        super().__init__(parent)
        self._delay_ms = max(0, int(delay_ms))
        self._token = 0
        self._pending: Any = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start)

    @property
    def token(self) -> int:
        return self._token

    def request(self, fetch: Callable[[], Any]) -> int:
        """提交预览请求，返回请求令牌（延迟 delay_ms 后执行）。"""
        self._token += 1
        token = self._token
        self._pending = (token, fetch)
        self._timer.start(self._delay_ms)
        return token

    def cancel(self) -> None:
        """取消尚未开始与进行中的请求（过期结果不会再回调）。"""
        self._timer.stop()
        self._pending = None
        self._token += 1

    def _start(self) -> None:
        pending = self._pending
        self._pending = None
        if pending is None:
            return
        token, fetch = pending

        def run() -> None:
            try:
                data = fetch()
            except Exception as exc:  # noqa: BLE001
                if token == self._token:
                    try:
                        self.failed.emit(token, str(exc))
                    except RuntimeError:
                        pass
                return
            if token == self._token:
                try:
                    self.ready.emit(token, data)
                except RuntimeError:
                    pass

        threading.Thread(target=run, daemon=True).start()
