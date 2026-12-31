"""数据集导出 API 路由（YOLO / PaddleOCR）与项目数据集扫描。"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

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
from backend.services.dataset_export import export_dataset as run_export_dataset
from backend.services.pipeline_service import DEFAULT_BRANCH_ID, pipeline_branches
from backend.services.preprocess_service import (
    apply_affine_point,
    branch_preprocess_ops,
    ensure_branch_derived,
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


def _resolve_output_dir(project: ProjectModel, output_dir: str, folder_name: str) -> str:
    if output_dir:
        base = os.path.abspath(output_dir)
    else:
        root = resolve_project_root(project)
        base = os.path.join(root, "datasets")
    return os.path.join(base, folder_name)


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
    format: str = "yolo_det",
    branch_id: str = "default",
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")

    fmt = str(format)
    branch = str(branch_id or DEFAULT_BRANCH_ID).strip() or DEFAULT_BRANCH_ID
    is_paddle = fmt.startswith("paddleocr")
    if is_paddle:
        allowed_types = ("ocr_quad", "poly", "rect")
    elif fmt == "yolo_cls":
        allowed_types = ("cls",)
    elif fmt == "yolo_pose":
        allowed_types = ("keypoint",)
    elif fmt == "yolo_obb":
        allowed_types = ("obb",)
    elif fmt.endswith("_seg"):
        allowed_types = ("rect", "poly", "ocr_quad", "obb")
    else:
        allowed_types = ("rect",)
    images = 0
    boxes = 0
    texts = 0
    no_size = 0
    empty = 0
    labels: set = set()

    for sm in project.samples:
        shape_count = 0
        for ann in sm.annotations:
            if str(ann.branch_id or DEFAULT_BRANCH_ID) != branch:
                continue
            if ann.type not in allowed_types:
                continue
            if not include_auto and ann.producer != "manual":
                continue
            coords = json.loads(ann.coords_json) if ann.coords_json else []
            if ann.type == "cls":
                labels.add(ann.label)
                shape_count += 1
                continue
            if ann.type == "keypoint":
                ok = len(coords) >= 1
            else:
                ok = len(coords) >= 3
            if ok:
                labels.add(ann.label)
                shape_count += 1
        if shape_count == 0:
            empty += 1
            continue
        w, h = _sample_size(sm)
        if w <= 0 or h <= 0:
            no_size += 1
            continue
        images += 1
        boxes += shape_count
        if is_paddle:
            texts += shape_count

    return ExportStats(
        images=images,
        boxes=boxes,
        texts=texts,
        classes=len(labels),
        no_size=no_size,
        empty=empty,
    )


def _export_dataset(body: ExportRequest, db: Session):
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    return run_export_dataset(
        db,
        project,
        fmt=body.format,
        output_dir=body.output_dir,
        include_auto=body.include_auto,
        copy_images=body.copy_images,
        image_source=body.image_source,
        val_ratio=body.val_ratio,
        test_ratio=body.test_ratio,
        seed=body.seed,
        generate_configs=body.generate_configs,
        branch_id=body.branch_id,
    )


@router.post("/dataset", response_model=ExportResponse)
@router.post("/yolo", response_model=ExportResponse)
def export_dataset(body: ExportRequest, db: Session = Depends(get_db)):
    return _export_dataset(body, db)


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


def _order_quad_points(pts: List[List[float]]) -> List[List[float]]:
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    start = min(range(len(ordered)), key=lambda i: ordered[i][0] + ordered[i][1])
    return ordered[start:] + ordered[:start]


def _solve_linear(matrix: List[List[float]], rhs: List[float]) -> List[float]:
    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("singular matrix")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor:
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(n + 1)]
    return [aug[i][n] for i in range(n)]


def _perspective_crop(img: Image.Image, pts: List[List[float]]) -> Optional[Image.Image]:
    """四点透视变换裁剪文本行（输出矫正后的矩形文本图）。"""
    ordered = _order_quad_points(pts[:4])
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = ordered
    width = max(1, int(round(max(
        math.hypot(x1 - x0, y1 - y0), math.hypot(x2 - x3, y2 - y3),
    ))))
    height = max(1, int(round(max(
        math.hypot(x3 - x0, y3 - y0), math.hypot(x2 - x1, y2 - y1),
    ))))
    dst = [(0.0, 0.0), (float(width), 0.0), (float(width), float(height)), (0.0, float(height))]
    matrix: List[List[float]] = []
    rhs: List[float] = []
    for (X, Y), (x, y) in zip(dst, ordered):
        matrix.append([X, Y, 1.0, 0.0, 0.0, 0.0, -X * x, -Y * x])
        rhs.append(x)
        matrix.append([0.0, 0.0, 0.0, X, Y, 1.0, -X * y, -Y * y])
        rhs.append(y)
    try:
        coeffs = _solve_linear(matrix, rhs)
        resampling = getattr(Image, "Resampling", Image).BICUBIC
        return img.transform(
            (width, height), Image.Transform.PERSPECTIVE, coeffs, resample=resampling
        )
    except Exception:  # noqa: BLE001
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        box = (
            max(0, int(min(xs))), max(0, int(min(ys))),
            min(img.width, int(max(xs))), min(img.height, int(max(ys))),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        return img.crop(box)


def _ann_difficult(ann: AnnotationModel) -> bool:
    try:
        meta = json.loads(ann.meta_json) if ann.meta_json else {}
    except (ValueError, TypeError):
        meta = {}
    return bool(isinstance(meta, dict) and (meta.get("difficult") or meta.get("ignore")))


def _safe_branch_folder(branch_id: str) -> str:
    safe = "".join(
        ch if ch.isalnum() or ch in ("-", "_", ".") else "_"
        for ch in str(branch_id or DEFAULT_BRANCH_ID)
    )
    return safe or DEFAULT_BRANCH_ID


@router.post("/paddleocr", response_model=ExportResponse)
def export_paddleocr(body: ExportPaddleOCRRequest, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    mode = body.mode if body.mode in ("det", "rec") else "det"
    task_type = f"paddleocr_{mode}"
    branch = str(body.branch_id or DEFAULT_BRANCH_ID).strip() or DEFAULT_BRANCH_ID
    pipeline = json.loads(project.pipeline_json) if project.pipeline_json else {}
    branches = pipeline_branches(pipeline if isinstance(pipeline, dict) else {})
    multi_branch = len(branches) > 1

    if body.output_dir:
        base = os.path.abspath(body.output_dir)
    else:
        base = os.path.join(resolve_project_root(project), "datasets")
    fmt_dir = os.path.join(base, f"paddleocr_{mode}")
    output_dir = (
        os.path.join(fmt_dir, _safe_branch_folder(branch))
        if multi_branch else fmt_dir
    )
    use_preprocessed = str(body.image_source or "original") == "preprocessed"
    ops = branch_preprocess_ops(project, branch) if use_preprocessed else []
    effective_source = "preprocessed" if (use_preprocessed and ops) else "original"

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
            if str(ann.branch_id or DEFAULT_BRANCH_ID) != branch:
                continue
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

        processed_img = None
        affine = None
        if effective_source == "preprocessed":
            try:
                derived = ensure_branch_derived(
                    project, sm, branch, ops, use_cache=True, save_file=True
                )
                processed_img = derived["image"]
                affine = derived["affine"]
                anns = [
                    (
                        ann,
                        [
                            [
                                float(apply_affine_point(affine, p)[0]),
                                float(apply_affine_point(affine, p)[1]),
                            ]
                            for p in pts
                        ],
                    )
                    for ann, pts in anns
                ]
            except Exception:  # noqa: BLE001
                skipped_empty += 1
                continue

        if mode == "det":
            stem = os.path.splitext(os.path.basename(sm.path))[0]
            ext = ".jpg" if effective_source == "preprocessed" else (
                os.path.splitext(sm.path)[1].lower() or ".png"
            )
            rel_name = _unique_name(stem, ext)
            rel_path = f"images/{rel_name}"
            if body.copy_images:
                try:
                    if effective_source == "preprocessed" and processed_img is not None:
                        processed_img.save(
                            os.path.join(images_dir, rel_name),
                            format="JPEG", quality=95,
                        )
                        copied_images += 1
                    elif os.path.isfile(sm.path):
                        shutil.copyfile(sm.path, os.path.join(images_dir, rel_name))
                        copied_images += 1
                except OSError:
                    pass
            entries = []
            for ann, pts in anns:
                item: Dict[str, Any] = {
                    "transcription": ann.text or "",
                    "points": pts,
                }
                if _ann_difficult(ann):
                    item["difficult"] = True
                entries.append(item)
            label_lines.append(f"{rel_path}\t{json.dumps(entries, ensure_ascii=False)}")
            total_texts += len(entries)
            exported_images += 1
        else:
            # rec：按四点透视变换裁剪文本行，每条文本生成一张矫正后的裁剪图
            try:
                if processed_img is not None:
                    img = processed_img
                else:
                    with Image.open(sm.path) as raw:
                        img = raw.convert("RGB")
                for idx, (ann, pts) in enumerate(anns):
                    crop = _perspective_crop(img, pts)
                    if crop is None or crop.width <= 0 or crop.height <= 0:
                        continue
                    stem = os.path.splitext(os.path.basename(sm.path))[0]
                    rel_name = _unique_name(f"{stem}_{idx}", ".png")
                    crop.save(os.path.join(images_dir, rel_name))
                    suffix = "\t1" if _ann_difficult(ann) else ""
                    label_lines.append(
                        f"images/{rel_name}\t{ann.text or ''}{suffix}"
                    )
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
        if str(ann.branch_id or DEFAULT_BRANCH_ID) == branch
        and ann.type in ("ocr_quad", "poly", "rect")
        and (body.include_auto or ann.producer == "manual")
    })
    _write_manifest(
        output_dir, project, task_type, classes, exported_images, total_texts,
        extra={
            "label_file": label_file,
            "mode": mode,
            "branch_id": branch,
            "image_source": effective_source,
        },
    )

    summary_parts = [
        f"输出目录：{output_dir}",
        f"模式：{mode} · 分支：{branch} · 导出 {exported_images} 条 · 文本 {total_texts} 条",
        f"标注文件：{label_file}",
    ]
    if skipped_empty:
        summary_parts.append(f"跳过(无有效OCR标注)：{skipped_empty} 张")
    try:
        db.commit()
    except Exception:  # noqa: BLE001
        pass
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
        branch_id=branch,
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

    candidate_dirs: List[str] = []
    for cur_dir, subdirs, files in os.walk(ds_root):
        rel = os.path.relpath(cur_dir, ds_root)
        depth = 0 if rel == "." else len(rel.split(os.sep))
        if depth >= 3:
            subdirs[:] = []
        if rel == ".":
            continue
        has_manifest = "manifest.json" in files
        has_legacy = ("data.yaml" in files) or ("label.txt" in files)
        if has_manifest or has_legacy:
            candidate_dirs.append(cur_dir)
            subdirs[:] = []
    for path in candidate_dirs:
        manifest_path = os.path.join(path, "manifest.json")
        manifest: Dict = {}
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
            except (OSError, ValueError):
                manifest = {}
        rel = os.path.relpath(path, ds_root).replace("\\", "/")
        result.append(DatasetInfo(
            name=manifest.get("name") or rel,
            path=os.path.abspath(path),
            task_type=manifest.get("task_type", ""),
            classes=manifest.get("classes", []),
            images=int(manifest.get("images", 0) or 0),
            boxes=int(manifest.get("boxes", 0) or 0),
            created_at=manifest.get("created_at", ""),
            manifest=manifest,
        ))
    return result
