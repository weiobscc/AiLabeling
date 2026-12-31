"""标注/检测页共用的视图辅助。"""
from __future__ import annotations

from typing import List, Optional

from PyQt6.QtCore import QPointF, QRectF
from PyQt6.QtGui import QColor

from frontend.schema import Annotation, Sample
from frontend.ui.tools.image_canvas import Overlay

MANUAL_COLOR = QColor("#2563EB")
AUTO_COLOR = QColor("#EF4444")

_LABEL_PALETTE = [
    QColor("#2563EB"), QColor("#16A34A"), QColor("#F59E0B"),
    QColor("#EF4444"), QColor("#8B5CF6"), QColor("#06B6D4"),
    QColor("#EC4899"), QColor("#F97316"), QColor("#10B981"),
    QColor("#6366F1"),
]


def label_color(label: str) -> QColor:
    idx = sum(ord(c) for c in str(label)) % len(_LABEL_PALETTE)
    return _LABEL_PALETTE[idx]


def _affine_point(affine, pt) -> QPointF:
    a, b, c, d, e, f = affine
    x, y = float(pt[0]), float(pt[1])
    return QPointF(a * x + b * y + c, d * x + e * y + f)


def _map_coords_for_display(ann_type: str, coords: list, affine) -> list:
    if not affine:
        return coords
    if ann_type == "cls" or not coords:
        return coords
    if ann_type == "rect" or not isinstance(coords[0], (list, tuple)):
        if len(coords) < 4:
            return coords
        x1, y1, x2, y2 = [float(v) for v in coords[:4]]
        corners = [
            _affine_point(affine, p)
            for p in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        ]
        xs = [p.x() for p in corners]
        ys = [p.y() for p in corners]
        return [min(xs), min(ys), max(xs), max(ys)]
    mapped = []
    for p in coords:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            q = _affine_point(affine, p)
            mapped.append([q.x(), q.y()])
        else:
            mapped.append(p)
    return mapped


def build_overlays(
    sample: Optional[Sample],
    show_manual: bool = True,
    show_auto: bool = True,
    only_label: Optional[str] = None,
    only_text: Optional[str] = None,
    editable_auto: bool = False,
    affine=None,
    editable: bool = True,
) -> List[Overlay]:
    if sample is None:
        return []
    overlays: List[Overlay] = []
    cls_seq = 0
    for ann in sample.annotations:
        if only_label is not None and ann.label != only_label:
            continue
        if only_text is not None and (ann.text or "") != only_text:
            continue
        is_auto = ann.is_auto
        if is_auto and not show_auto:
            continue
        if not is_auto and not show_manual:
            continue
        color = AUTO_COLOR if is_auto else MANUAL_COLOR
        if ann.type == "ocr_quad":
            label = ann.text or "text"
            overlay_text = ""
        elif ann.type == "cls":
            label = f"[分类] {ann.label or '?'}"
            overlay_text = ""
        else:
            label = ann.label or ("AI" if is_auto else "?")
            overlay_text = getattr(ann, "text", "") or ""

        points: List[QPointF] = []
        rect: Optional[QRectF] = None
        coords = _map_coords_for_display(ann.type, ann.coords or [], affine)
        if ann.type == "cls":
            rect = QRectF(12, 12 + cls_seq * 34, 180, 26)
            cls_seq += 1
        elif ann.type == "keypoint":
            pts = []
            for p in coords:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    pts.append(QPointF(float(p[0]), float(p[1])))
            if not pts:
                continue
            xs = [p.x() for p in pts]
            ys = [p.y() for p in pts]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            rect = QRectF(x1 - 4, y1 - 4, max(8.0, x2 - x1 + 8), max(8.0, y2 - y1 + 8))
            points = pts
        elif ann.type in ("poly", "ocr_quad", "obb") or (coords and isinstance(coords[0], (list, tuple))):
            pts = []
            for p in coords:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    pts.append(QPointF(float(p[0]), float(p[1])))
            if len(pts) < 3:
                continue
            xs = [p.x() for p in pts]
            ys = [p.y() for p in pts]
            rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
            points = pts
        else:
            if len(coords) < 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in coords[:4]]
            rect = QRectF(x1, y1, x2 - x1, y2 - y1)

        overlays.append(
            Overlay(
                rect=rect,
                color=color,
                label=label,
                locked=(not editable) or (ann.locked if not is_auto else not editable_auto),
                annotation=ann,
                points=points,
                text=overlay_text,
            )
        )
    return overlays


def sample_summary(sample: Optional[Sample]) -> str:
    if sample is None:
        return ""
    manual = len(sample.manual_annotations())
    auto = len(sample.auto_annotations())
    state = {
        "pending": "待标注",
        "labeled": "已标注",
        "skipped": "已跳过",
    }.get(sample.status, sample.status)
    return f"{sample.name} · 人工 {manual} · AI {auto} · {state}"