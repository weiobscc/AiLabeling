"""数据集导出 API 路由。"""
from __future__ import annotations

import json
import os
import shutil
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import AnnotationModel, ProjectModel, SampleModel
from backend.schemas import ExportRequest, ExportResponse, ExportStats

router = APIRouter(prefix="/api/export", tags=["export"])


def _rect_to_yolo_line(cls_id: int, coords_json: str, width: int, height: int) -> Optional[str]:
    coords = json.loads(coords_json) if isinstance(coords_json, str) else coords_json
    if width <= 0 or height <= 0 or len(coords) < 4:
        return None
    x1, y1, x2, y2 = (
        max(0.0, min(float(width), float(coords[0]))),
        max(0.0, min(float(height), float(coords[1]))),
        max(0.0, min(float(width), float(coords[2]))),
        max(0.0, min(float(height), float(coords[3]))),
    )
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    cx = (x1 + x2) / 2.0 / width
    cy = (y1 + y2) / 2.0 / height
    wn, hn = bw / width, bh / height
    if cx < 0 or cy < 0 or cx > 1 or cy > 1 or wn <= 0 or hn <= 0:
        return None
    return f"{cls_id} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}"


@router.get("/preview/{project_id}", response_model=ExportStats)
def preview_export(
    project_id: int,
    include_auto: bool = False,
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")

    images = 0
    boxes = 0
    no_size = 0
    empty = 0
    labels: set = set()

    for sm in project.samples:
        if sm.width <= 0 or sm.height <= 0:
            no_size += 1
            continue
        box_ok = 0
        for ann in sm.annotations:
            if ann.type != "rect":
                continue
            if not include_auto and ann.producer != "manual":
                continue
            coords = json.loads(ann.coords_json) if ann.coords_json else []
            if len(coords) >= 4:
                labels.add(ann.label)
                box_ok += 1
        if box_ok:
            images += 1
            boxes += box_ok
        else:
            empty += 1

    return ExportStats(
        images=images,
        boxes=boxes,
        classes=len(labels),
        no_size=no_size,
        empty=empty,
    )


@router.post("/yolo", response_model=ExportResponse)
def export_yolo(body: ExportRequest, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")

    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = body.output_dir or os.path.join(backend_dir, "..", "yolo_dataset")
    output_dir = os.path.abspath(output_dir)

    images_dir = os.path.join(output_dir, "images")
    labels_dir = os.path.join(output_dir, "labels")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    for sub in (images_dir, labels_dir):
        for fn in os.listdir(sub):
            p = os.path.join(sub, fn)
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except OSError:
                pass

    cls_set: set = set()
    for sm in project.samples:
        for ann in sm.annotations:
            if ann.type != "rect":
                continue
            if not body.include_auto and ann.producer != "manual":
                continue
            coords = json.loads(ann.coords_json) if ann.coords_json else []
            if len(coords) >= 4 and ann.label:
                cls_set.add(ann.label)
    cls_map: Dict[str, int] = {lb: i for i, lb in enumerate(sorted(cls_set))}
    classes = sorted(cls_set)

    used: set = set()
    exported_images = 0
    total_boxes = 0
    copied_images = 0
    skipped_empty = 0
    skipped_no_size = 0

    for sm in sorted(project.samples, key=lambda s: s.path):
        if sm.width <= 0 or sm.height <= 0:
            skipped_no_size += 1
            continue
        lines: List[str] = []
        for ann in sm.annotations:
            if ann.type != "rect":
                continue
            if not body.include_auto and ann.producer != "manual":
                continue
            if ann.label not in cls_map:
                continue
            coords_json = ann.coords_json
            line = _rect_to_yolo_line(cls_map[ann.label], coords_json, sm.width, sm.height)
            if line is None:
                continue
            lines.append(line)
        if not lines:
            skipped_empty += 1
            continue

        stem, ext = os.path.splitext(os.path.basename(sm.path))
        candidate = stem
        k = 1
        while candidate in used:
            candidate = f"{stem}_{k}"
            k += 1
        used.add(candidate)

        txt_path = os.path.join(labels_dir, f"{candidate}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        total_boxes += len(lines)

        if body.copy_images and os.path.isfile(sm.path):
            dst = os.path.join(images_dir, f"{candidate}{ext.lower()}")
            try:
                shutil.copyfile(sm.path, dst)
                copied_images += 1
            except OSError:
                pass
        exported_images += 1

    _write_yolo_meta(output_dir, classes, exported_images, total_boxes, body.copy_images)

    summary_parts = [
        f"输出目录：{output_dir}",
        f"导出图片：{exported_images} 张 · 标注框 {total_boxes} 个",
        f"类别({len(classes)})：{', '.join(classes) if classes else '（无）'}",
    ]
    if skipped_empty:
        summary_parts.append(f"跳过(无有效框)：{skipped_empty} 张")
    if skipped_no_size:
        summary_parts.append(f"跳过(缺尺寸)：{skipped_no_size} 张")

    return ExportResponse(
        output_dir=output_dir,
        classes=classes,
        exported_images=exported_images,
        total_boxes=total_boxes,
        copied_images=copied_images,
        skipped_empty=skipped_empty,
        skipped_no_size=skipped_no_size,
        summary="\n".join(summary_parts),
    )


def _write_yolo_meta(
    output_dir: str,
    classes: List[str],
    images: int,
    boxes: int,
    copy_images: bool,
):
    names = "\n".join(f"  {i}: {lb}" for i, lb in enumerate(classes))
    yaml_text = "\n".join([
        f"# AiLabeling YOLO 检测格式导出",
        f"path: {os.path.abspath(output_dir)}",
        "train: images",
        "val: images",
        f"nc: {len(classes)}",
        "names:",
        names,
        "",
    ])
    with open(os.path.join(output_dir, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml_text)

    with open(os.path.join(output_dir, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(classes) + "\n")