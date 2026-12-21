"""自动同步队列：合并高频修改、防抖后统一提交后端。"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from PyQt6.QtCore import QObject, QTimer, pyqtSignal


class SyncQueue(QObject):
    sig_error = pyqtSignal(str)
    sig_saved = pyqtSignal(str)  # key

    def __init__(self, parent=None, delay_ms: int = 300) -> None:
        super().__init__(parent)
        self._delay_ms = delay_ms
        self._handlers: Dict[str, Callable[[Any], None]] = {}
        self._pending: Dict[str, Any] = {}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.flush)

    def register(self, key: str, handler: Callable[[Any], None]) -> None:
        self._handlers[key] = handler

    def submit(self, key: str, payload: Any) -> None:
        """提交修改：同 key 只保留最新值，延迟防抖后保存。"""
        self._pending[key] = payload
        self._timer.start(self._delay_ms)

    def flush(self) -> None:
        if not self._pending:
            return
        pending = self._pending
        self._pending = {}
        self._timer.stop()
        for key, payload in pending.items():
            handler = self._handlers.get(key)
            if handler is None:
                continue
            try:
                handler(payload)
                self.sig_saved.emit(key)
            except Exception as exc:  # noqa: BLE001
                self.sig_error.emit(f"{key} 同步失败：{exc}")

    def has_pending(self) -> bool:
        return bool(self._pending)

    def pending_keys(self) -> List[str]:
        return list(self._pending.keys())
