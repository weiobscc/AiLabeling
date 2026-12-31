"""自动同步队列：合并高频修改、防抖后统一提交后端。"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Set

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


class AnnotationSyncQueue(QObject):
    """标注增量同步队列：按样本合并 upsert/delete，防抖提交 batch 接口。"""

    sig_status = pyqtSignal(str)  # 状态栏保存状态
    sig_error = pyqtSignal(str)

    def __init__(
        self,
        api,
        parent=None,
        delay_ms: int = 280,
        on_failure: Optional[Callable[[int, Exception], None]] = None,
    ) -> None:
        super().__init__(parent)
        self._api = api
        self._delay_ms = delay_ms
        self._on_failure = on_failure
        self._upserts: Dict[int, Dict[str, dict]] = {}
        self._deletes: Dict[int, Set[str]] = {}
        self._sets: Dict[int, str] = {}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.flush)
        self._flushing = False

    def queue_upsert(self, sample_id: int, item: dict, annotation_set_id: str = "") -> None:
        if not sample_id:
            return
        ann_id = str(item.get("ann_id") or "")
        if not ann_id:
            return
        self._upserts.setdefault(sample_id, {})[ann_id] = dict(item)
        self._deletes.setdefault(sample_id, set()).discard(ann_id)
        ann_set = annotation_set_id or str(item.get("annotation_set_id") or "")
        if ann_set:
            self._sets[sample_id] = ann_set
        self._touch()

    def queue_delete(
        self, sample_id: int, ann_id: str, annotation_set_id: str = ""
    ) -> None:
        if not sample_id or not ann_id:
            return
        ann_id = str(ann_id)
        self._deletes.setdefault(sample_id, set()).add(ann_id)
        self._upserts.get(sample_id, {}).pop(ann_id, None)
        if annotation_set_id:
            self._sets[sample_id] = annotation_set_id
        self._touch()

    def _touch(self) -> None:
        self.sig_status.emit("保存中…")
        if not self._timer.isActive():
            self._timer.start(self._delay_ms)

    def has_pending(self) -> bool:
        return bool(self._upserts or self._deletes)

    def clear(self) -> None:
        self._timer.stop()
        self._upserts.clear()
        self._deletes.clear()
        self._sets.clear()

    def flush(self) -> None:
        if self._flushing:
            return
        if not self.has_pending():
            return
        self._flushing = True
        upserts = self._upserts
        deletes = self._deletes
        sets = self._sets
        self._upserts = {}
        self._deletes = {}
        self._sets = {}
        self._timer.stop()
        errors: List[str] = []
        try:
            for sample_id in sorted(set(upserts) | set(deletes)):
                up_list = list(upserts.get(sample_id, {}).values())
                del_list = sorted(deletes.get(sample_id, set()))
                if not up_list and not del_list:
                    continue
                try:
                    kwargs = {}
                    if sets.get(sample_id):
                        kwargs["annotation_set_id"] = sets[sample_id]
                    self._api.batch_annotations(
                        sample_id, upsert=up_list, delete=del_list, **kwargs
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"样本 #{sample_id}: {exc}")
                    if self._on_failure is not None:
                        try:
                            self._on_failure(sample_id, exc)
                        except Exception:  # noqa: BLE001
                            pass
        finally:
            self._flushing = False
        if errors:
            self.sig_status.emit("保存失败，已回滚")
            self.sig_error.emit("标注同步失败：" + "；".join(errors))
        else:
            self.sig_status.emit("已保存 " + time.strftime("%H:%M:%S"))
