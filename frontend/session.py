"""前端运行时会话 —— 通过 API 与后端同步数据。

P0 优化后的数据流：
    - ``samples`` 仅保存轻量索引（id/path/尺寸/状态/标注数）；
    - 样本标注详情按需批量加载并做 LRU 缓存（当前样本 / 当前页）；
    - 标注增删改写本地状态后，经 ``AnnotationSyncQueue`` 合并防抖同步后端；
    - 每次编辑写入按样本隔离的撤销栈，支持 Ctrl+Z / Ctrl+Y。
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from typing import Dict, Iterable, List, Optional

from PyQt6.QtCore import QObject, pyqtSignal

from frontend.api_client import get_api_client
from frontend.core.sync import AnnotationSyncQueue
from frontend.core.undo import UndoStack
from frontend.schema import Annotation, PRODUCER_MANUAL, Sample

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif")
_DETAIL_CACHE_MAX = 64


class RuntimeSession(QObject):
    """API 驱动的共享数据会话。"""

    sig_save_status = pyqtSignal(str)
    sig_sync_error = pyqtSignal(str)
    sig_reloaded = pyqtSignal()
    sig_branch_changed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.api = get_api_client()
        self.sync_queue = AnnotationSyncQueue(
            self.api, parent=self, on_failure=self._on_sync_failure
        )
        self.sync_queue.sig_status.connect(self.sig_save_status)
        self.sync_queue.sig_error.connect(self.sig_sync_error)

        self.folder: Optional[str] = None
        self.project_id: Optional[int] = None
        self.root_dir: str = ""
        self.samples: List[Sample] = []
        self._index_by_path: Dict[str, int] = {}
        self._db_id_to_index: Dict[int, int] = {}
        self.current_index: int = -1
        self.labels: List[str] = ["object"]
        self.branches: List[dict] = [
            {"id": "default", "name": "默认分支", "labels": []}
        ]
        self.active_branch: str = "default"

        self._detail_order: "OrderedDict[int, None]" = OrderedDict()
        self._label_counts: Dict[str, int] = {}
        self._label_indices: Dict[str, List[int]] = {}
        self._undo_stacks: Dict[int, UndoStack] = {}

    # ------------------------------------------------------------------ #
    # 分支
    # ------------------------------------------------------------------ #
    @staticmethod
    def normalize_branches(branches) -> List[dict]:
        out = [{"id": "default", "name": "默认分支", "labels": []}]
        seen = {"default"}
        if isinstance(branches, list):
            for raw in branches:
                if not isinstance(raw, dict):
                    continue
                bid = str(raw.get("id") or "").strip()
                if not bid or bid in seen:
                    continue
                seen.add(bid)
                labels = [
                    str(lb).strip() for lb in (raw.get("labels") or [])
                    if str(lb).strip()
                ]
                out.append({
                    "id": bid,
                    "name": str(raw.get("name") or bid),
                    "labels": labels,
                })
        return out

    def set_branches(self, branches, reload_on_change: bool = False) -> None:
        old_active = self.active_branch
        self.branches = self.normalize_branches(branches)
        ids = {b["id"] for b in self.branches}
        if self.active_branch not in ids:
            self.active_branch = "default"
            if reload_on_change and self.project_id:
                self._detail_order.clear()
                self._undo_stacks.clear()
                self._label_indices.clear()
                self._label_counts = {}
                self.labels = ["object"]
                self._load_labels_from_api()
                self._load_samples_from_api()
                self._load_label_stats()
        elif reload_on_change and old_active != self.active_branch:
            self.switch_branch(self.active_branch)

    def branch_name(self, branch_id: Optional[str] = None) -> str:
        target = branch_id or self.active_branch
        for b in self.branches:
            if b["id"] == target:
                return str(b.get("name") or target)
        return "默认分支" if target == "default" else target

    # ------------------------------------------------------------------ #
    # 初始化 / 项目绑定
    # ------------------------------------------------------------------ #
    def bind_project(
        self,
        project_id: int,
        source_folder: str = "",
        root_dir: str = "",
        branches=None,
        active_branch: str = "default",
    ) -> None:
        if self.project_id and self.project_id != project_id:
            self.flush_pending()
        self.project_id = project_id
        self.folder = source_folder or None
        self.root_dir = root_dir or ""
        self.samples = []
        self._rebuild_index()
        self.current_index = -1
        self._detail_order.clear()
        self._undo_stacks.clear()
        self._label_indices.clear()
        self._label_counts = {}
        self.labels = ["object"]
        if branches is not None:
            self.set_branches(branches)
        else:
            self.branches = self.normalize_branches(None)
        self.active_branch = (
            active_branch
            if active_branch in {b["id"] for b in self.branches}
            else "default"
        )
        self._load_labels_from_api()
        self._load_samples_from_api()
        self._load_label_stats()

    def switch_branch(self, branch_id: str) -> bool:
        """切换当前分支：只加载/保存该分支的标注集与标签体系。"""
        target = str(branch_id or "default").strip() or "default"
        if target not in {b["id"] for b in self.branches}:
            self.branches.append({"id": target, "name": target, "labels": []})
        if target == self.active_branch and self.project_id:
            return False
        self.flush_pending()
        self.active_branch = target
        self._detail_order.clear()
        self._undo_stacks.clear()
        self._label_indices.clear()
        self._label_counts = {}
        self.labels = ["object"]
        self._load_labels_from_api()
        self._load_samples_from_api()
        self._load_label_stats()
        self.sig_branch_changed.emit(target)
        return True

    def _api_labels(self) -> list:
        if not self.project_id:
            return []
        try:
            return self.api.get_project_labels(
                self.project_id, branch_id=self.active_branch
            ) or []
        except TypeError:
            return self.api.get_project_labels(self.project_id) or []
        except Exception:  # noqa: BLE001
            return []

    def _load_labels_from_api(self) -> None:
        if not self.project_id:
            return
        labels = self._api_labels()
        self.labels = [str(lb) for lb in labels if lb] or ["object"]

    def _load_label_stats(self) -> None:
        if not self.project_id:
            self._label_counts = {}
            return
        try:
            try:
                stats = self.api.get_label_stats(
                    self.project_id, branch_id=self.active_branch
                ) or {}
            except TypeError:
                stats = self.api.get_label_stats(self.project_id) or {}
        except Exception:  # noqa: BLE001
            stats = {}
        self._label_counts = {
            str(k): int(v or 0) for k, v in stats.items() if k
        }

    def reset(self) -> None:
        self.discard_pending()
        self.folder = None
        self.project_id = None
        self.root_dir = ""
        self.samples = []
        self._index_by_path = {}
        self._db_id_to_index = {}
        self.current_index = -1
        self.labels = ["object"]
        self.branches = self.normalize_branches(None)
        self.active_branch = "default"
        self._detail_order.clear()
        self._label_counts = {}
        self._label_indices.clear()
        self._undo_stacks.clear()

    # ------------------------------------------------------------------ #
    # 从 API 加载样本索引 / 按需详情
    # ------------------------------------------------------------------ #
    def _load_samples_from_api(self, preserve_path: Optional[str] = None) -> List[Sample]:
        if not self.project_id:
            return []
        old_sizes = {s.db_id: (s.width, s.height) for s in self.samples if s.db_id}
        try:
            try:
                data = self.api.list_samples(
                    self.project_id, branch_id=self.active_branch
                )
            except TypeError:
                data = self.api.list_samples(self.project_id)
        except Exception:  # noqa: BLE001
            data = []
        new_samples: List[Sample] = []
        for item in data:
            sm = self._dict_to_sample(item)
            if (sm.width <= 0 or sm.height <= 0) and sm.db_id in old_sizes:
                w, h = old_sizes[sm.db_id]
                if w > 0 and h > 0:
                    sm.width, sm.height = w, h
            new_samples.append(sm)
        self.samples = new_samples
        self._detail_order.clear()
        self._label_indices.clear()
        self._undo_stacks.clear()
        self._rebuild_index()
        if preserve_path and preserve_path in self._index_by_path:
            self.current_index = self._index_by_path[preserve_path]
        else:
            self.current_index = 0 if self.samples else -1
        return self.samples

    def _rebuild_index(self) -> None:
        self._index_by_path = {
            s.path: i for i, s in enumerate(self.samples)
        }
        self._db_id_to_index = {
            s.db_id: i for i, s in enumerate(self.samples) if s.db_id
        }

    @staticmethod
    def _dict_to_annotation(a: dict) -> Annotation:
        branch = str(a.get("branch_id") or "default")
        return Annotation(
            ann_id=a.get("ann_id", ""),
            type=a.get("type", "rect"),
            label=a.get("label", "object"),
            coords=list(a.get("coords", []) or []),
            text=a.get("text", "") or "",
            producer=a.get("producer", PRODUCER_MANUAL),
            confidence=a.get("confidence"),
            locked=bool(a.get("locked", False)),
            meta=dict(a.get("meta", {}) or {}),
            branch_id=branch,
            annotation_set_id=str(a.get("annotation_set_id") or branch),
        )

    @classmethod
    def _dict_to_sample(cls, data: dict) -> Sample:
        has_anns = "annotations" in data
        annotations = (
            [cls._dict_to_annotation(a) for a in (data.get("annotations") or [])]
            if has_anns else []
        )
        return Sample(
            path=data["path"],
            sample_id=data.get("sample_id", data["path"]),
            db_id=int(data.get("id", 0) or 0),
            width=int(data.get("width", 0) or 0),
            height=int(data.get("height", 0) or 0),
            parent_id=data.get("parent_id", ""),
            annotations=annotations,
            status=data.get("status", "pending"),
            meta=dict(data.get("meta", {}) or {}),
            annotations_loaded=has_anns,
            annotation_count=(
                len(annotations) if has_anns
                else int(data.get("annotation_count", 0) or 0)
            ),
        )

    def _current_db_id(self) -> int:
        if 0 <= self.current_index < len(self.samples):
            return self.samples[self.current_index].db_id
        return 0

    def _touch_detail(self, sample: Sample) -> None:
        if not sample.db_id:
            return
        self._detail_order[sample.db_id] = None
        self._detail_order.move_to_end(sample.db_id)
        while len(self._detail_order) > _DETAIL_CACHE_MAX:
            if len(self._detail_order) <= 1:
                break
            old_id, _ = self._detail_order.popitem(last=False)
            if old_id == self._current_db_id():
                self._detail_order[old_id] = None
                continue
            idx = self._db_id_to_index.get(old_id)
            if idx is not None:
                old = self.samples[idx]
                if old.annotations_loaded:
                    old.annotation_count = len(old.annotations)
                    old.annotations = []
                    old.annotations_loaded = False
            self._undo_stacks.pop(old_id, None)

    def _apply_detail(self, sample: Sample, data: dict) -> None:
        has_anns = "annotations" in data
        incoming_w = int(data.get("width", 0) or 0)
        incoming_h = int(data.get("height", 0) or 0)
        if incoming_w > 0 and incoming_h > 0:
            sample.width, sample.height = incoming_w, incoming_h
        sample.path = data.get("path", sample.path)
        sample.sample_id = data.get("sample_id", sample.sample_id)
        sample.parent_id = data.get("parent_id", sample.parent_id)
        sample.status = data.get("status", sample.status)
        sample.meta = dict(data.get("meta", {}) or {})
        if has_anns:
            anns = [self._dict_to_annotation(a) for a in (data.get("annotations") or [])]
            sample.annotations = anns
            sample.annotations_loaded = True
            sample.annotation_count = len(anns)
        self._touch_detail(sample)

    def _ensure_details(self, ids: List[int]) -> None:
        if not ids:
            return
        try:
            try:
                rows = self.api.get_samples_details(
                    ids, branch_id=self.active_branch
                ) or []
            except TypeError:
                rows = self.api.get_samples_details(ids) or []
        except Exception:  # noqa: BLE001 - 网络异常时保留未加载状态
            return
        by_id = {int(r.get("id", 0) or 0): r for r in rows}
        for sid in ids:
            data = by_id.get(sid)
            if not data:
                continue
            idx = self._db_id_to_index.get(sid)
            if idx is None:
                continue
            self._apply_detail(self.samples[idx], data)

    def ensure_sample_loaded(self, sample: Optional[Sample]) -> Optional[Sample]:
        if sample is None or sample.db_id <= 0 or sample.annotations_loaded:
            return sample
        self._ensure_details([sample.db_id])
        return sample

    def ensure_loaded(self, samples: Iterable[Sample]) -> None:
        ids: List[int] = []
        seen = set()
        for sm in samples:
            if sm is None or not sm.db_id or sm.annotations_loaded:
                continue
            if sm.db_id in seen:
                continue
            seen.add(sm.db_id)
            ids.append(sm.db_id)
        if ids:
            self._ensure_details(ids)

    def ensure_indices_loaded(self, indices: Iterable[int]) -> None:
        wanted = [
            self.samples[i] for i in indices if 0 <= i < len(self.samples)
        ]
        self.ensure_loaded(wanted)

    def refresh_from_api(self, preserve_current: bool = True) -> None:
        self.flush_pending()
        current_path = None
        if preserve_current and 0 <= self.current_index < len(self.samples):
            current_path = self.samples[self.current_index].path
        self._load_labels_from_api()
        self._load_samples_from_api(preserve_path=current_path)
        self._load_label_stats()

    # ------------------------------------------------------------------ #
    # 数据源
    # ------------------------------------------------------------------ #
    def load_folder(self, folder: str, recursive: bool = True) -> List[Sample]:
        if not self.project_id:
            return []
        self.flush_pending()
        self.folder = folder
        self.api.scan_folder(self.project_id, folder, recursive)
        self._load_samples_from_api()
        self._load_label_stats()
        return self.samples

    def add_files(self, paths: List[str]) -> List[Sample]:
        if not self.project_id:
            return []
        self.flush_pending()
        existing_paths = {s.path for s in self.samples}
        new_paths = [p for p in paths if p not in existing_paths]
        if new_paths:
            self.api._post(
                f"/api/projects/{self.project_id}/samples/batch",
                {"paths": new_paths},
            )
        current_path = None
        if 0 <= self.current_index < len(self.samples):
            current_path = self.samples[self.current_index].path
        self._load_samples_from_api(preserve_path=current_path)
        self._load_label_stats()
        return self.samples

    # ------------------------------------------------------------------ #
    # 当前样本与导航
    # ------------------------------------------------------------------ #
    @property
    def count(self) -> int:
        return len(self.samples)

    def current(self) -> Optional[Sample]:
        if 0 <= self.current_index < len(self.samples):
            sample = self.samples[self.current_index]
            if not sample.annotations_loaded:
                self.ensure_sample_loaded(sample)
            return sample
        return None

    def set_current_by_index(self, index: int) -> bool:
        if 0 <= index < len(self.samples):
            self.current_index = index
            return True
        return False

    def set_current_by_path(self, path: str) -> bool:
        idx = self._index_by_path.get(path, -1)
        if idx < 0:
            return False
        self.current_index = idx
        return True

    def step(self, delta: int) -> bool:
        if not self.samples:
            return False
        target = self.current_index + delta
        if target < 0 or target >= len(self.samples):
            return False
        self.current_index = target
        return True

    def has_manual(self, sample: Sample) -> bool:
        if sample is None:
            return False
        if sample.annotations_loaded:
            return len(sample.manual_annotations()) > 0
        return sample.status == "labeled"

    # ------------------------------------------------------------------ #
    # 类别与统计
    # ------------------------------------------------------------------ #
    def observe_labels(self, labels) -> bool:
        changed = False
        for lb in labels:
            lb = str(lb).strip()
            if lb and lb not in self.labels:
                self.labels.append(lb)
                self._label_counts.setdefault(lb, 0)
                changed = True
        return changed

    def collect_labels(self) -> None:
        for s in self.samples:
            if not s.annotations_loaded:
                continue
            for a in s.annotations:
                if a.type == "ocr_quad":
                    continue
                if a.label and a.label not in self.labels:
                    self.labels.append(a.label)
                    self._label_counts.setdefault(a.label, 0)

    def add_label(self, name: str) -> bool:
        name = str(name).strip()
        if not name or name in self.labels:
            return False
        self.labels.append(name)
        self._label_counts.setdefault(name, 0)
        if self.project_id:
            try:
                self.api.add_project_label(self.project_id, name)
            except Exception:  # noqa: BLE001
                pass
            branch = next(
                (b for b in self.branches if b["id"] == self.active_branch), None
            )
            if branch is not None and branch.get("labels"):
                labels = list(branch["labels"])
                if name not in labels:
                    labels.append(name)
                    try:
                        self.api.update_branch(
                            self.project_id, self.active_branch, labels=labels
                        )
                        branch["labels"] = labels
                    except Exception:  # noqa: BLE001
                        pass
        return True

    def _ensure_label_persisted(self, name: str) -> None:
        name = str(name).strip()
        if not name:
            return
        if name not in self.labels:
            self.add_label(name)
        self._label_counts.setdefault(name, 0)

    def label_usage(self, name: str) -> int:
        return int(self._label_counts.get(name, 0) or 0)

    def label_usages(self) -> Dict[str, int]:
        counts = {lb: int(self._label_counts.get(lb, 0) or 0) for lb in self.labels}
        for lb, cnt in self._label_counts.items():
            if lb not in counts:
                counts[lb] = int(cnt or 0)
        return counts

    def indices_with_label(self, label: str) -> List[int]:
        label = str(label or "").strip()
        if not label:
            return list(range(len(self.samples)))
        cached = self._label_indices.get(label)
        if cached is not None:
            return list(cached)
        if self.project_id:
            try:
                try:
                    rows = self.api.list_samples(
                        self.project_id, label=label, branch_id=self.active_branch
                    ) or []
                except TypeError:
                    rows = self.api.list_samples(self.project_id, label=label) or []
                indices: List[int] = []
                seen = set()
                for row in rows:
                    idx = self._db_id_to_index.get(int(row.get("id", 0) or 0))
                    if idx is not None and idx not in seen:
                        seen.add(idx)
                        indices.append(idx)
                indices.sort()
                self._label_indices[label] = indices
                return list(indices)
            except Exception:  # noqa: BLE001
                pass
        indices = [
            i for i, sm in enumerate(self.samples)
            if sm.annotations_loaded
            and any(a.type != "ocr_quad" and a.label == label for a in sm.annotations)
        ]
        self._label_indices[label] = indices
        return list(indices)

    def _invalidate_label_indices(self) -> None:
        self._label_indices.clear()

    def remove_label(self, name: str, purge: bool = True) -> int:
        name = str(name).strip()
        self.flush_pending()
        resp: dict = {}
        if self.project_id:
            try:
                try:
                    resp = self.api.delete_project_label(
                        self.project_id, name, purge=purge,
                        branch_id=self.active_branch,
                    ) or {}
                except TypeError:
                    resp = self.api.delete_project_label(
                        self.project_id, name, purge=purge
                    ) or {}
            except Exception:  # noqa: BLE001
                resp = {}
        if name in self.labels:
            self.labels.remove(name)
        self._label_counts.pop(name, None)
        branch = next(
            (b for b in self.branches if b["id"] == self.active_branch), None
        )
        if branch is not None and branch.get("labels") and name in branch["labels"]:
            labels = [lb for lb in branch["labels"] if lb != name]
            branch["labels"] = labels
            if self.project_id:
                try:
                    self.api.update_branch(
                        self.project_id, self.active_branch, labels=labels
                    )
                except Exception:  # noqa: BLE001
                    pass
        removed = int(resp.get("removed_annotations", 0) or 0)
        if purge and resp:
            current_path = None
            if 0 <= self.current_index < len(self.samples):
                current_path = self.samples[self.current_index].path
            self._undo_stacks.clear()
            self._load_samples_from_api(preserve_path=current_path)
            self._load_label_stats()
        else:
            self._invalidate_label_indices()
        return removed

    # ------------------------------------------------------------------ #
    # 标注快照 / 本地变更 / 增量同步
    # ------------------------------------------------------------------ #
    @staticmethod
    def _snapshot(anns: Iterable[Annotation]) -> List[dict]:
        return [a.to_dict() for a in anns]

    @staticmethod
    def _anns_from_snapshot(snap: List[dict]) -> List[Annotation]:
        return [Annotation.from_dict(d) for d in snap]

    @staticmethod
    def _as_manual_dict(ann: Annotation) -> dict:
        """转为人工标注数据：保留 ann_id/坐标/文本/扩展字段，清除锁定。"""
        data = ann.to_dict()
        if data.get("producer") != PRODUCER_MANUAL:
            data["producer"] = PRODUCER_MANUAL
            data["locked"] = False
        return data

    def _set_local(
        self,
        sample: Sample,
        new_anns: List[Annotation],
        queue_delta: bool = True,
    ) -> None:
        before_snap = (
            self._snapshot(sample.annotations) if sample.annotations_loaded else []
        )
        after_snap = self._snapshot(new_anns)
        sample.annotations = list(new_anns)
        sample.annotations_loaded = True
        sample.annotation_count = len(new_anns)
        has_manual = any(a.producer == PRODUCER_MANUAL for a in new_anns)
        if has_manual:
            if sample.status == "pending":
                sample.status = "labeled"
        elif sample.status == "labeled":
            sample.status = "pending"
        self._adjust_label_counts(before_snap, after_snap)
        self._touch_detail(sample)
        self._invalidate_label_indices()
        if queue_delta and sample.db_id:
            self._queue_diff(sample.db_id, before_snap, after_snap)

    def _adjust_label_counts(self, before_snap: List[dict], after_snap: List[dict]) -> None:
        before = Counter(
            str(d.get("label", "")) for d in before_snap
            if d.get("type") != "ocr_quad"
        )
        after = Counter(
            str(d.get("label", "")) for d in after_snap
            if d.get("type") != "ocr_quad"
        )
        for lb in set(before) | set(after):
            if not lb:
                continue
            delta = after.get(lb, 0) - before.get(lb, 0)
            if not delta:
                continue
            self._label_counts[lb] = max(
                0, int(self._label_counts.get(lb, 0) or 0) + delta
            )

    def _queue_diff(
        self,
        sample_id: int,
        before_snap: List[dict],
        after_snap: List[dict],
    ) -> None:
        before_map = {d["ann_id"]: d for d in before_snap}
        after_map = {d["ann_id"]: d for d in after_snap}
        before_branch = {d["ann_id"]: d.get("branch_id") for d in before_snap}
        for ann_id in before_map:
            if ann_id not in after_map:
                self.sync_queue.queue_delete(
                    sample_id, ann_id,
                    branch_id=before_branch.get(ann_id) or self.active_branch,
                )
        for ann_id, data in after_map.items():
            if before_map.get(ann_id) != data:
                self.sync_queue.queue_upsert(
                    sample_id, data,
                    branch_id=str(data.get("branch_id") or self.active_branch),
                )

    def _mutate_sample(
        self,
        sample: Sample,
        new_anns: List[Annotation],
        action: str,
    ) -> bool:
        if sample is None or not sample.db_id:
            return False
        self.ensure_sample_loaded(sample)
        before = self._snapshot(sample.annotations)
        after_anns = list(new_anns)
        after = self._snapshot(after_anns)
        if before == after:
            return False
        self._set_local(sample, after_anns, queue_delta=True)
        stack = self._undo_stacks.setdefault(sample.db_id, UndoStack())
        stack.push(
            action,
            before,
            after,
            lambda snap, sm=sample: self._restore_snapshot(sm, snap),
        )
        return True

    def _restore_snapshot(self, sample: Sample, snap: List[dict]) -> None:
        if sample is None or not sample.db_id:
            return
        current = self._snapshot(sample.annotations)
        target_anns = self._anns_from_snapshot(snap)
        target = self._snapshot(target_anns)
        if current == target:
            return
        self._set_local(sample, target_anns, queue_delta=True)

    # ------------------------------------------------------------------ #
    # 撤销 / 重做
    # ------------------------------------------------------------------ #
    def can_undo(self, sample: Optional[Sample] = None) -> bool:
        sample = sample or self.current()
        if sample is None:
            return False
        stack = self._undo_stacks.get(sample.db_id)
        return bool(stack and stack.can_undo())

    def can_redo(self, sample: Optional[Sample] = None) -> bool:
        sample = sample or self.current()
        if sample is None:
            return False
        stack = self._undo_stacks.get(sample.db_id)
        return bool(stack and stack.can_redo())

    def undo(self, sample: Optional[Sample] = None) -> Optional[str]:
        sample = sample or self.current()
        if sample is None:
            return None
        if not sample.annotations_loaded:
            self.ensure_sample_loaded(sample)
        stack = self._undo_stacks.get(sample.db_id)
        if stack is None or not stack.can_undo():
            return None
        return stack.undo()

    def redo(self, sample: Optional[Sample] = None) -> Optional[str]:
        sample = sample or self.current()
        if sample is None:
            return None
        if not sample.annotations_loaded:
            self.ensure_sample_loaded(sample)
        stack = self._undo_stacks.get(sample.db_id)
        if stack is None or not stack.can_redo():
            return None
        return stack.redo()

    # ------------------------------------------------------------------ #
    # 同步队列控制与失败回滚
    # ------------------------------------------------------------------ #
    def flush_pending(self) -> None:
        self.sync_queue.flush()

    def discard_pending(self) -> None:
        self.sync_queue.clear()

    def has_pending_sync(self) -> bool:
        return self.sync_queue.has_pending()

    def _on_sync_failure(self, sample_id: int, _exc: Exception) -> None:
        idx = self._db_id_to_index.get(sample_id)
        if idx is not None:
            sample = self.samples[idx]
            try:
                data = self.api.get_sample(sample_id)
                self._apply_detail(sample, data)
            except Exception:  # noqa: BLE001
                sample.annotations = []
                sample.annotations_loaded = False
                sample.annotation_count = 0
            self._undo_stacks.pop(sample_id, None)
        self._invalidate_label_indices()
        self._load_label_stats()
        self.sig_reloaded.emit()

    # ------------------------------------------------------------------ #
    # 标注操作（本地缓存 + 增量同步）
    # ------------------------------------------------------------------ #
    def add_manual(self, sample: Sample, label: str, rect: tuple) -> Annotation:
        return self.add_manual_annotation(
            sample, label=label, coords=[float(v) for v in rect], ann_type="rect"
        )

    def add_manual_annotation(
        self,
        sample: Sample,
        label: str,
        coords: list,
        ann_type: str = "rect",
        text: str = "",
    ) -> Annotation:
        self.ensure_sample_loaded(sample)
        if ann_type == "ocr_quad":
            label = "text"
        ann = Annotation.new(
            label=label, coords=list(coords), producer=PRODUCER_MANUAL,
            ann_type=ann_type, text=text or "",
            branch_id=self.active_branch,
            annotation_set_id=self.active_branch,
        )
        new_anns = list(sample.annotations) + [ann]
        self._mutate_sample(sample, new_anns, f"添加「{label}」")
        if ann_type != "ocr_quad":
            self._ensure_label_persisted(label)
        return ann

    def add_auto(
        self,
        sample: Sample,
        label: str,
        rect: tuple,
        producer: str,
        confidence: Optional[float] = None,
        locked: bool = True,
    ) -> Annotation:
        ann = Annotation.new(
            label=label,
            coords=list(rect),
            producer=producer,
            confidence=confidence,
            locked=locked,
            meta={"ts": ""},
            branch_id=self.active_branch,
            annotation_set_id=self.active_branch,
        )
        sample.add_annotation(ann)
        sample.annotation_count = len(sample.annotations)
        return ann

    def update_annotation(self, sample: Sample, ann: Annotation, coords: list) -> bool:
        """更新标注坐标（拖动/缩放/顶点编辑）；AI 标注微调后自动转为人工标注。"""
        if sample is None or ann is None:
            return False
        self.ensure_sample_loaded(sample)
        new_anns = []
        found = False
        for a in sample.annotations:
            if a.ann_id == ann.ann_id:
                data = self._as_manual_dict(a)
                data["coords"] = list(coords)
                new_anns.append(Annotation.from_dict(data))
                found = True
            else:
                new_anns.append(a)
        if not found:
            return False
        action = (
            f"微调「{ann.label}」" if ann.producer != PRODUCER_MANUAL
            else f"编辑「{ann.label}」"
        )
        ok = self._mutate_sample(sample, new_anns, action)
        if ok and getattr(ann, "type", "") != "ocr_quad":
            self._ensure_label_persisted(ann.label)
        return ok

    def update_annotation_text(self, sample: Sample, ann: Annotation, text: str) -> bool:
        """更新 OCR 标注文本（标签内联编辑）；AI 标注修改后自动转为人工标注。"""
        if sample is None or ann is None:
            return False
        if getattr(ann, "type", "") != "ocr_quad":
            return False
        self.ensure_sample_loaded(sample)
        text = str(text or "")
        new_anns = []
        found = False
        for a in sample.annotations:
            if a.ann_id == ann.ann_id:
                data = self._as_manual_dict(a)
                data["text"] = text
                data["label"] = "text"
                new_anns.append(Annotation.from_dict(data))
                found = True
            else:
                new_anns.append(a)
        if not found:
            return False
        return self._mutate_sample(
            sample, new_anns, f"编辑文本「{text or '空文本'}」"
        )

    def duplicate_annotation(
        self, sample: Sample, ann: Annotation, offset: float = 10.0
    ) -> Optional[Annotation]:
        """复制标注（Ctrl+D / Ctrl+R），坐标偏移后进入撤销与增量同步。"""
        if sample is None or ann is None:
            return None
        ann_type = getattr(ann, "type", "rect")
        if ann_type == "cls":
            return None
        self.ensure_sample_loaded(sample)
        coords = ann.coords or []
        new_coords: list = []
        if coords and isinstance(coords[0], (list, tuple)):
            new_coords = [
                [round(float(p[0]) + offset, 1), round(float(p[1]) + offset, 1)]
                for p in coords
                if isinstance(p, (list, tuple)) and len(p) >= 2
            ]
        elif len(coords) >= 4:
            new_coords = [
                round(float(coords[0]) + offset, 1),
                round(float(coords[1]) + offset, 1),
                round(float(coords[2]) + offset, 1),
                round(float(coords[3]) + offset, 1),
            ]
        if not new_coords:
            return None
        new_ann = Annotation.new(
            label=ann.label,
            coords=new_coords,
            producer=PRODUCER_MANUAL,
            ann_type=ann_type,
            text=ann.text,
            meta=dict(ann.meta or {}),
            branch_id=self.active_branch,
            annotation_set_id=self.active_branch,
        )
        new_anns = list(sample.annotations) + [new_ann]
        if not self._mutate_sample(sample, new_anns, f"复制「{ann.label}」"):
            return None
        if ann_type != "ocr_quad":
            self._ensure_label_persisted(ann.label)
        return new_ann

    def delete_annotation(self, sample: Sample, ann: Annotation) -> bool:
        if ann is None:
            return False
        self.ensure_sample_loaded(sample)
        new_anns = [a for a in sample.annotations if a.ann_id != ann.ann_id]
        return self._mutate_sample(sample, new_anns, f"删除「{ann.label}」")

    def replace_annotation_geometry(
        self, sample: Sample, ann: Annotation, coords: list, ann_type: str = "poly"
    ) -> bool:
        """替换标注几何类型与坐标（如 SAM 精修：矩形 → 多边形）；AI 标注自动转人工。"""
        if sample is None or ann is None:
            return False
        if getattr(ann, "type", "") == "cls":
            return False
        self.ensure_sample_loaded(sample)
        new_coords = (
            [[float(p[0]), float(p[1])] for p in coords if isinstance(p, (list, tuple)) and len(p) >= 2]
            if coords and isinstance(coords[0], (list, tuple))
            else list(coords)
        )
        new_anns = []
        found = False
        for a in sample.annotations:
            if a.ann_id == ann.ann_id:
                data = self._as_manual_dict(a)
                data["type"] = ann_type
                data["coords"] = new_coords
                new_anns.append(Annotation.from_dict(data))
                found = True
            else:
                new_anns.append(a)
        if not found:
            return False
        action = (
            f"SAM 精修「{ann.label}」" if ann.producer != PRODUCER_MANUAL
            else f"精修「{ann.label}」"
        )
        ok = self._mutate_sample(sample, new_anns, action)
        if ok and ann_type != "ocr_quad":
            self._ensure_label_persisted(ann.label)
        return ok

    def adopt_annotation(self, sample: Sample, ann: Annotation) -> bool:
        """将单条 AI 标注转为人工标注（保留坐标与 ann_id，走撤销与增量同步）。"""
        if sample is None or ann is None or ann.producer == PRODUCER_MANUAL:
            return False
        self.ensure_sample_loaded(sample)
        new_anns = []
        found = False
        for a in sample.annotations:
            if a.ann_id == ann.ann_id:
                new_anns.append(Annotation.from_dict(self._as_manual_dict(a)))
                found = True
            else:
                new_anns.append(a)
        if not found:
            return False
        ok = self._mutate_sample(sample, new_anns, f"采纳「{ann.label}」")
        if ok and getattr(ann, "type", "") != "ocr_quad":
            self._ensure_label_persisted(ann.label)
        return ok

    def adopt_auto(self, sample: Sample) -> int:
        """把当前样本所有 AI 预标注转为人工标注，返回转换条数。"""
        if sample is None:
            return 0
        self.ensure_sample_loaded(sample)
        auto_anns = [a for a in sample.annotations if a.producer != PRODUCER_MANUAL]
        if not auto_anns:
            return 0
        new_anns = []
        labels: List[str] = []
        for a in sample.annotations:
            if a.producer != PRODUCER_MANUAL:
                new_anns.append(Annotation.from_dict(self._as_manual_dict(a)))
                if getattr(a, "type", "") != "ocr_quad" and a.label not in labels:
                    labels.append(a.label)
            else:
                new_anns.append(a)
        if not self._mutate_sample(sample, new_anns, "采纳本张 AI 标注"):
            return 0
        for lb in labels:
            self._ensure_label_persisted(lb)
        return len(auto_anns)

    def adopt_auto_all(self) -> int:
        """把当前项目中所有已加载样本的 AI 预标注转为人工标注，返回转换条数。"""
        total = 0
        for sm in list(self.samples):
            if not sm.db_id:
                continue
            total += self.adopt_auto(sm)
        return total

    def clear_auto(self, sample: Sample, prefix: str) -> int:
        self.ensure_sample_loaded(sample)
        before = len(sample.annotations)
        new_anns = [
            a for a in sample.annotations
            if not (a.producer == prefix or a.producer.startswith(prefix))
        ]
        removed = before - len(new_anns)
        if removed:
            self._mutate_sample(sample, new_anns, "清除 AI 标注")
        return removed

    def clear_auto_all(self, prefix: str) -> int:
        if not self.project_id:
            return 0
        self.flush_pending()
        ok = True
        try:
            try:
                resp = self.api.clear_project_annotations(
                    self.project_id, producer=prefix,
                    branch_id=self.active_branch,
                ) or {}
            except TypeError:
                resp = self.api.clear_project_annotations(
                    self.project_id, producer=prefix
                ) or {}
        except Exception:  # noqa: BLE001
            ok = False
            resp = {}
        cleared = int(resp.get("cleared", 0) or 0)
        if ok:
            self.refresh_from_api(preserve_current=True)
        return cleared
