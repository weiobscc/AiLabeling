"""核心数据模型（纯 Python dataclass，供前端 UI 使用）。"""
from __future__ import annotations

import copy
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

ANN_TYPES = ("rect", "poly", "obb", "keypoint", "cls", "ocr_quad")
PRODUCER_MANUAL = "manual"


@dataclass
class Annotation:
    ann_id: str
    type: str = "rect"
    label: str = "object"
    coords: List[Any] = field(default_factory=list)
    text: str = ""
    producer: str = PRODUCER_MANUAL
    confidence: Optional[float] = None
    locked: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)
    annotation_set_id: str = "default"
    source_node_id: str = ""

    @staticmethod
    def new(
        label: str,
        coords: List[Any],
        producer: str = PRODUCER_MANUAL,
        confidence: Optional[float] = None,
        ann_type: str = "rect",
        locked: bool = False,
        meta: Optional[Dict[str, Any]] = None,
        text: str = "",
        annotation_set_id: str = "default",
        source_node_id: str = "",
    ) -> "Annotation":
        ann_set = str(annotation_set_id or "default")
        return Annotation(
            ann_id=f"{time.time_ns():x}{uuid.uuid4().hex[:6]}",
            type=ann_type,
            label=label,
            coords=list(coords),
            text=text or "",
            producer=producer,
            confidence=confidence,
            locked=locked,
            meta=meta or {},
            annotation_set_id=ann_set,
            source_node_id=str(source_node_id or ""),
        )

    @property
    def is_auto(self) -> bool:
        return self.producer != PRODUCER_MANUAL

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ann_id": self.ann_id,
            "type": self.type,
            "label": self.label,
            "coords": copy.deepcopy(self.coords),
            "text": self.text,
            "producer": self.producer,
            "confidence": self.confidence,
            "locked": self.locked,
            "meta": copy.deepcopy(self.meta),
            "annotation_set_id": self.annotation_set_id,
            "source_node_id": self.source_node_id,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "Annotation":
        return Annotation(
            ann_id=str(data.get("ann_id", "")),
            type=data.get("type", "rect"),
            label=data.get("label", "object"),
            coords=copy.deepcopy(data.get("coords", []) or []),
            text=data.get("text", "") or "",
            producer=data.get("producer", PRODUCER_MANUAL),
            confidence=data.get("confidence"),
            locked=bool(data.get("locked", False)),
            meta=copy.deepcopy(data.get("meta", {}) or {}),
            annotation_set_id=str(data.get("annotation_set_id") or "default"),
            source_node_id=str(data.get("source_node_id") or ""),
        )


@dataclass
class Sample:
    path: str
    sample_id: str = ""
    db_id: int = 0
    width: int = 0
    height: int = 0
    parent_id: str = ""
    annotations: List[Annotation] = field(default_factory=list)
    status: str = "pending"
    meta: Dict[str, Any] = field(default_factory=dict)
    annotations_loaded: bool = False
    annotation_count: int = 0

    def __post_init__(self) -> None:
        if not self.sample_id:
            self.sample_id = self.path
        if not self.meta:
            self.meta = {}
        if self.annotations_loaded:
            self.annotation_count = len(self.annotations)

    @property
    def name(self) -> str:
        import os
        return os.path.basename(self.path)

    @property
    def manual_hint(self) -> int:
        """未加载详情时根据样本状态推断是否已有人工标注。"""
        if self.annotations_loaded:
            return len(self.manual_annotations())
        return 1 if self.status == "labeled" else 0

    @property
    def auto_hint(self) -> int:
        if self.annotations_loaded:
            return len(self.auto_annotations())
        manual = self.manual_hint
        return max(0, self.annotation_count - manual)

    def annotations_of(self, producer: str = "") -> List[Annotation]:
        if not producer:
            return list(self.annotations)
        return [a for a in self.annotations
                if a.producer == producer or a.producer.startswith(producer)]

    def manual_annotations(self) -> List[Annotation]:
        return self.annotations_of(PRODUCER_MANUAL)

    def auto_annotations(self) -> List[Annotation]:
        return self.annotations_of("auto")

    def add_annotation(self, ann: Annotation) -> None:
        self.annotations.append(ann)

    def remove_annotation(self, ann: Annotation) -> None:
        if ann in self.annotations:
            self.annotations.remove(ann)

    def clear_producer(self, producer: str) -> int:
        before = len(self.annotations)
        self.annotations = [
            a for a in self.annotations
            if not (a.producer == producer or a.producer.startswith(producer))
        ]
        return before - len(self.annotations)

    def ocr_annotations(self) -> List[Annotation]:
        return [a for a in self.annotations if a.type in ("ocr_quad", "poly")]