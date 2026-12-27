"""标注编辑撤销/重做栈（按样本快照命令）。"""
from __future__ import annotations

from typing import Any, Callable, List, Optional


class _SnapshotCommand:
    __slots__ = ("label", "before", "after", "apply_fn")

    def __init__(self, label: str, before: Any, after: Any, apply_fn: Callable[[Any], None]) -> None:
        self.label = label
        self.before = before
        self.after = after
        self.apply_fn = apply_fn


class UndoStack:
    """容量受限的快照栈：before/after 为可比较的纯数据快照。"""

    def __init__(self, limit: int = 100) -> None:
        self._limit = max(1, int(limit))
        self._undo: List[_SnapshotCommand] = []
        self._redo: List[_SnapshotCommand] = []

    def push(self, label: str, before: Any, after: Any, apply_fn: Callable[[Any], None]) -> bool:
        if before == after:
            return False
        self._undo.append(_SnapshotCommand(label, before, after, apply_fn))
        if len(self._undo) > self._limit:
            self._undo.pop(0)
        self._redo.clear()
        return True

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> Optional[str]:
        if not self._undo:
            return None
        cmd = self._undo.pop()
        cmd.apply_fn(cmd.before)
        self._redo.append(cmd)
        return cmd.label

    def redo(self) -> Optional[str]:
        if not self._redo:
            return None
        cmd = self._redo.pop()
        cmd.apply_fn(cmd.after)
        self._undo.append(cmd)
        return cmd.label

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()
