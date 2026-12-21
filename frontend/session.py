"""前端运行时会话 —— 通过 API 与后端同步数据。

保持与原 RuntimeSession 相同的接口，内部通过 api_client 与后端通信，
同时在内存中缓存 Sample / Annotation 列表供 UI 快速消费。
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Set

from frontend.api_client import get_api_client
from frontend.schema import Annotation, PRODUCER_MANUAL, Sample

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif")


class RuntimeSession:
    """API 驱动的共享数据会话。"""

    def __init__(self) -> None:
        self.api = get_api_client()
        self.folder: Optional[str] = None
        self.project_id: Optional[int] = None
        self.root_dir: str = ""
        self.samples: List[Sample] = []
        self._index_by_path: Dict[str, int] = {}
        self._db_id_to_index: Dict[int, int] = {}
        self.current_index: int = -1
        self.labels: List[str] = ["object"]

    # ------------------------------------------------------------------ #
    # 初始化
    # ------------------------------------------------------------------ #
    def bind_project(self, project_id: int, source_folder: str = "", root_dir: str = "") -> None:
        self.project_id = project_id
        self.folder = source_folder or None
        self.root_dir = root_dir or ""
        self._load_labels_from_api()
        self._load_samples_from_api()

    def _load_labels_from_api(self) -> None:
        if not self.project_id:
            return
        try:
            labels = self.api.get_project_labels(self.project_id)
            if labels:
                self.labels = list(labels)
        except Exception:  # noqa: BLE001
            pass
        if not self.labels:
            self.labels = ["object"]

    def reset(self) -> None:
        self.folder = None
        self.project_id = None
        self.root_dir = ""
        self.samples = []
        self._index_by_path = {}
        self._db_id_to_index = {}
        self.current_index = -1
        self.labels = ["object"]

    # ------------------------------------------------------------------ #
    # 从 API 加载样本
    # ------------------------------------------------------------------ #
    def _load_samples_from_api(self) -> List[Sample]:
        if not self.project_id:
            return []
        data = self.api.list_samples(self.project_id)
        self.samples = [self._dict_to_sample(s) for s in data]
        self._rebuild_index()
        self.current_index = 0 if self.samples else -1
        self.collect_labels()
        return self.samples

    def _rebuild_index(self) -> None:
        self._index_by_path = {
            s.path: i for i, s in enumerate(self.samples)
        }
        self._db_id_to_index = {
            s.db_id: i for i, s in enumerate(self.samples) if s.db_id
        }

    @staticmethod
    def _dict_to_sample(data: dict) -> Sample:
        annotations = []
        for a in data.get("annotations", []):
            annotations.append(Annotation(
                ann_id=a["ann_id"],
                type=a.get("type", "rect"),
                label=a.get("label", "object"),
                coords=list(a.get("coords", [])),
                text=a.get("text", "") or "",
                producer=a.get("producer", PRODUCER_MANUAL),
                confidence=a.get("confidence"),
                locked=a.get("locked", False),
                meta=a.get("meta", {}),
            ))
        return Sample(
            path=data["path"],
            sample_id=data["sample_id"],
            db_id=data["id"],
            width=data.get("width", 0),
            height=data.get("height", 0),
            parent_id=data.get("parent_id", ""),
            annotations=annotations,
            status=data.get("status", "pending"),
            meta=data.get("meta", {}),
        )

    def refresh_from_api(self) -> None:
        self._load_samples_from_api()

    # ------------------------------------------------------------------ #
    # 数据源
    # ------------------------------------------------------------------ #
    def load_folder(self, folder: str, recursive: bool = True) -> List[Sample]:
        if not self.project_id:
            return []
        self.folder = folder
        results = self.api.scan_folder(self.project_id, folder, recursive)
        self._load_samples_from_api()
        return self.samples

    def add_files(self, paths: List[str]) -> List[Sample]:
        if not self.project_id:
            return []
        existing_paths = {s.path for s in self.samples}
        new_paths = [p for p in paths if p not in existing_paths]
        if new_paths:
            self.api._post(
                f"/api/projects/{self.project_id}/samples/batch",
                {"paths": new_paths},
            )
        self._load_samples_from_api()
        return self.samples

    # ------------------------------------------------------------------ #
    # 当前样本与导航
    # ------------------------------------------------------------------ #
    @property
    def count(self) -> int:
        return len(self.samples)

    def current(self) -> Optional[Sample]:
        if 0 <= self.current_index < len(self.samples):
            return self.samples[self.current_index]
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
        return len(sample.manual_annotations()) > 0

    # ------------------------------------------------------------------ #
    # 类别
    # ------------------------------------------------------------------ #
    def observe_labels(self, labels) -> bool:
        changed = False
        for lb in labels:
            lb = str(lb).strip()
            if lb and lb not in self.labels:
                self.labels.append(lb)
                changed = True
        return changed

    def collect_labels(self) -> None:
        for s in self.samples:
            for a in s.annotations:
                if a.label and a.label not in self.labels:
                    self.labels.append(a.label)

    def add_label(self, name: str) -> bool:
        name = str(name).strip()
        if not name or name in self.labels:
            return False
        self.labels.append(name)
        if self.project_id:
            try:
                self.api.add_project_label(self.project_id, name)
            except Exception:  # noqa: BLE001
                pass
        return True

    def _ensure_label_persisted(self, name: str) -> None:
        name = str(name).strip()
        if not name:
            return
        if name not in self.labels:
            self.add_label(name)

    def remove_label(self, name: str, purge: bool = True) -> int:
        name = str(name).strip()
        if name in self.labels:
            self.labels.remove(name)
        if self.project_id:
            try:
                self.api.delete_project_label(self.project_id, name, purge=purge)
            except Exception:  # noqa: BLE001
                pass
        removed = 0
        if purge:
            for s in self.samples:
                to_remove = [a for a in s.annotations if a.label == name]
                for a in to_remove:
                    s.remove_annotation(a)
                    removed += 1
        return removed

    # ------------------------------------------------------------------ #
    # 标注操作（本地缓存 + API 同步）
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
        ann = Annotation.new(
            label=label, coords=list(coords), producer=PRODUCER_MANUAL,
            ann_type=ann_type, text=text or "",
        )
        data = self.api.create_annotation(
            sample.db_id,
            label=label,
            coords=list(coords),
            ann_type=ann_type,
            text=text or "",
            producer=PRODUCER_MANUAL,
        )
        ann.ann_id = data.get("ann_id", ann.ann_id)
        sample.add_annotation(ann)
        sample.status = "labeled"
        self.api.update_sample(sample.db_id, status="labeled")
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
        )
        sample.add_annotation(ann)
        return ann

    def delete_annotation(self, sample: Sample, ann: Annotation) -> None:
        if ann.producer == PRODUCER_MANUAL:
            self.api.delete_annotation(ann.ann_id)
            sample.remove_annotation(ann)
            if not sample.manual_annotations():
                sample.status = "pending"
                self.api.update_sample(sample.db_id, status="pending")

    def clear_auto(self, sample: Sample, prefix: str) -> int:
        count = sample.clear_producer(prefix)
        self.api.clear_annotations(sample.db_id, producer=prefix)
        return count