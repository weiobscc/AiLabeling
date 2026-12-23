"""数据集导出 API 路由（YOLO / PaddleOCR）与项目数据集扫描。"""
from __future__ import annotations

import json
import os
import shutil
import time
from typing import Dict, List, Optional

from PIL import Image
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import AnnotationModel, ProjectModel, SampleModel
from backend.schemas import (
    DatasetInfo,
    ExportPaddleOCRRequest,
    ExportRequest,
    ExportResponse,
    ExportStats,
)
from backend.services.project_service import resolve_project_root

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


def _write_yolo_meta(output_dir: str, classes: List[str]):
    names = "\n".join(f"  {i}: {lb}" for i, lb in enumerate(classes))
    yaml_text = "\n".join([
        "# AiLabeling YOLO 检测格式导出",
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


def _write_manifest(
    output_dir: str,
    project: ProjectModel,
    task_type: str,
    classes: List[str],
    images: int,
    boxes: int,
    extra: Optional[Dict] = None,
):
    manifest = {
        "name": os.path.basename(os.path.normpath(output_dir)),
        "task_type": task_type,
        "classes": list(classes),
        "images": int(images),
        "boxes": int(boxes),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_project": project.name,
    }
    if extra:
        manifest.update(extra)
    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def _clear_dir(path: str) -> None:
    if not os.path.isdir(path):
        return
    for fn in os.listdir(path):
        p = os.path.join(path, fn)
        try:
            if os.path.isfile(p):
                os.remove(p)
        except OSError:
            pass


def _resolve_output_dir(project: ProjectModel, output_dir: str, default_name: str) -> str:
    if output_dir:
        return os.path.abspath(output_dir)
    root = resolve_project_root(project)
    return os.path.join(root, "datasets", default_name)


def _sample_size(sm: SampleModel):
    """按需读取样本尺寸（图片未在当前界面加载时由后端补读）。"""
    w, h = int(sm.width or 0), int(sm.height or 0)
    if (w <= 0 or h <= 0) and sm.path and os.path.isfile(sm.path):
        try:
            with Image.open(sm.path) as im:
                w, h = im.size
            sm.width, sm.height = int(w), int(h)
        except Exception:  # noqa: BLE001
            pass
    return w, h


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
        w, h = _sample_size(sm)
        if w <= 0 or h <= 0:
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

    output_dir = _resolve_output_dir(project, body.output_dir, "yolo_dataset")

    images_dir = os.path.join(output_dir, "images")
    labels_dir = os.path.join(output_dir, "labels")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    _clear_dir(images_dir)
    _clear_dir(labels_dir)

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
        w, h = _sample_size(sm)
        if w <= 0 or h <= 0:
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
            line = _rect_to_yolo_line(cls_map[ann.label], ann.coords_json, w, h)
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

    _write_yolo_meta(output_dir, classes)
    _write_manifest(
        output_dir, project, "yolo_det", classes, exported_images, total_boxes,
        extra={"data_yaml": "data.yaml", "classes_txt": "classes.txt"},
    )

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
        task_type="yolo_det",
        classes=classes,
        exported_images=exported_images,
        total_boxes=total_boxes,
        copied_images=copied_images,
        skipped_empty=skipped_empty,
        skipped_no_size=skipped_no_size,
        summary="\n".join(summary_parts),
    )


def _ocr_points(ann: AnnotationModel) -> List[List[float]]:
    coords = json.loads(ann.coords_json) if ann.coords_json else []
    pts: List[List[float]] = []
    if coords and isinstance(coords[0], (list, tuple)):
        for p in coords:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                pts.append([float(p[0]), float(p[1])])
    elif len(coords) >= 4:
        # 兼容矩形 [x1,y1,x2,y2] 标注
        x1, y1, x2, y2 = [float(v) for v in coords[:4]]
        pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return pts


@router.post("/paddleocr", response_model=ExportResponse)
def export_paddleocr(body: ExportPaddleOCRRequest, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    mode = body.mode if body.mode in ("det", "rec") else "det"
    task_type = f"paddleocr_{mode}"
    output_dir = _resolve_output_dir(project, body.output_dir, f"paddleocr_{mode}")

    images_dir = os.path.join(output_dir, "images")
    labels_dir = os.path.join(output_dir, "labels")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    _clear_dir(images_dir)
    _clear_dir(labels_dir)

    label_lines: List[str] = []
    used_names: set = set()
    exported_images = 0
    total_texts = 0
    copied_images = 0
    skipped_empty = 0

    def _unique_name(stem: str, ext: str = ".png") -> str:
        name = stem
        k = 1
        while name in used_names:
            name = f"{stem}_{k}"
            k += 1
        used_names.add(name)
        return name + ext

    for sm in sorted(project.samples, key=lambda s: s.path):
        anns = []
        for ann in sm.annotations:
            if ann.type not in ("ocr_quad", "poly", "rect"):
                continue
            if not body.include_auto and ann.producer != "manual":
                continue
            pts = _ocr_points(ann)
            if len(pts) < 4:
                continue
            anns.append((ann, pts))
        if not anns:
            skipped_empty += 1
            continue

        if mode == "det":
            stem, ext = os.path.splitext(os.path.basename(sm.path))
            rel_name = _unique_name(stem, ext.lower() or ".png")
            rel_path = f"images/{rel_name}"
            if body.copy_images and os.path.isfile(sm.path):
                try:
                    shutil.copyfile(sm.path, os.path.join(images_dir, rel_name))
                    copied_images += 1
                except OSError:
                    pass
            entries = [
                {"transcription": ann.text or "", "points": pts}
                for ann, pts in anns
            ]
            label_lines.append(f"{rel_path}\t{json.dumps(entries, ensure_ascii=False)}")
            total_texts += len(entries)
            exported_images += 1
        else:
            # rec：按四点框裁剪文本区域，每条文本生成一张裁剪图
            try:
                with Image.open(sm.path) as img:
                    img = img.convert("RGB")
                    for idx, (ann, pts) in enumerate(anns):
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        box = (
                            max(0, int(min(xs))),
                            max(0, int(min(ys))),
                            min(img.width, int(max(xs))),
                            min(img.height, int(max(ys))),
                        )
                        if box[2] <= box[0] or box[3] <= box[1]:
                            continue
                        crop = img.crop(box)
                        stem = os.path.splitext(os.path.basename(sm.path))[0]
                        rel_name = _unique_name(f"{stem}_{idx}", ".png")
                        crop.save(os.path.join(images_dir, rel_name))
                        label_lines.append(f"images/{rel_name}\t{ann.text or ''}")
                        total_texts += 1
                        exported_images += 1
            except Exception:  # noqa: BLE001
                skipped_empty += 1

    label_file = "label.txt" if mode == "det" else "rec_gt.txt"
    with open(os.path.join(output_dir, label_file), "w", encoding="utf-8") as f:
        f.write("\n".join(label_lines) + ("\n" if label_lines else ""))

    classes = sorted({
        (json.loads(ann.coords_json) and ann.label) or "text"
        for sm in project.samples for ann in sm.annotations
        if ann.type in ("ocr_quad", "poly", "rect")
        and (body.include_auto or ann.producer == "manual")
    })
    _write_manifest(
        output_dir, project, task_type, classes, exported_images, total_texts,
        extra={"label_file": label_file, "mode": mode},
    )

    summary_parts = [
        f"输出目录：{output_dir}",
        f"模式：{mode} · 导出 {exported_images} 条 · 文本 {total_texts} 条",
        f"标注文件：{label_file}",
    ]
    if skipped_empty:
        summary_parts.append(f"跳过(无有效OCR标注)：{skipped_empty} 张")
    return ExportResponse(
        output_dir=output_dir,
        task_type=task_type,
        classes=classes,
        exported_images=exported_images,
        total_boxes=total_texts,
        copied_images=copied_images,
        skipped_empty=skipped_empty,
        skipped_no_size=0,
        summary="\n".join(summary_parts),
    )


@router.get("/datasets/{project_id}", response_model=List[DatasetInfo])
def list_datasets(project_id: int, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    root = resolve_project_root(project, create=False)
    ds_root = os.path.join(root, "datasets")
    result: List[DatasetInfo] = []
    if not os.path.isdir(ds_root):
        return result
    for name in sorted(os.listdir(ds_root)):
        path = os.path.join(ds_root, name)
        if not os.path.isdir(path):
            continue
        manifest_path = os.path.join(path, "manifest.json")
        manifest: Dict = {}
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
            except (OSError, ValueError):
                manifest = {}
        else:
            # 兼容旧导出目录（仅 data.yaml）
            if not (os.path.isfile(os.path.join(path, "data.yaml"))
                    or os.path.isfile(os.path.join(path, "label.txt"))):
                continue
        result.append(DatasetInfo(
            name=manifest.get("name") or name,
            path=os.path.abspath(path),
            task_type=manifest.get("task_type", ""),
            classes=manifest.get("classes", []),
            images=int(manifest.get("images", 0) or 0),
            boxes=int(manifest.get("boxes", 0) or 0),
            created_at=manifest.get("created_at", ""),
            manifest=manifest,
        ))
    return result
