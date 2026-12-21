"""轻量响应式 Store：界面组件按数据路径读写，修改发出信号驱动刷新。"""
from __future__ import annotations

from typing import Any, Dict, List

from PyQt6.QtCore import QObject, pyqtSignal


class Store(QObject):
    changed = pyqtSignal(str, object)  # path, value

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._data: Dict[str, Any] = {}

    def get(self, path: str, default: Any = None) -> Any:
        cur: Any = self._data
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return default
        return cur

    def set(self, path: str, value: Any) -> bool:
        parts = path.split(".")
        cur = self._data
        for part in parts[:-1]:
            nxt = cur.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[part] = nxt
            cur = nxt
        if cur.get(parts[-1]) == value:
            return False
        cur[parts[-1]] = value
        self.changed.emit(path, value)
        return True

    def update(self, mapping: Dict[str, Any]) -> None:
        for path, value in mapping.items():
            self.set(path, value)

    def replace(self, data: Dict[str, Any]) -> None:
        self._data = dict(data or {})
        self.changed.emit("", None)

    def data(self) -> Dict[str, Any]:
        return self._data

    def keys(self) -> List[str]:
        return list(self._data.keys())
