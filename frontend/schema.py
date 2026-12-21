"""核心数据模型（纯 Python dataclass，供前端 UI 使用）。"""
from __future__ import annotations

import time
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
    ) -> "Annotation":
        return Annotation(
            ann_id=f"{time.time_ns():x}",
            type=ann_type,
            label=label,
            coords=list(coords),
            text=text or "",
            producer=producer,
            confidence=confidence,
            locked=locked,
            meta=meta or {},
        )

    @property
    def is_auto(self) -> bool:
        return self.producer != PRODUCER_MANUAL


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

    def __post_init__(self) -> None:
        if not self.sample_id:
            self.sample_id = self.path
        if not self.meta:
            self.meta = {}

    @property
    def name(self) -> str:
        import os
        return os.path.basename(self.path)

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