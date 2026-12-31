"""标准数据集导出：YOLO / COCO（检测、实例分割）+ 可复现 train/val/test 划分。

支持两种图片源：
- original：直接使用原图；
- preprocessed：按项目流程中的预处理节点顺序处理原图，并把标注坐标从原图
  映射到预处理结果图坐标系后输出。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from PIL import Image
from sqlalchemy.orm import Session

from backend.models import AnnotationModel, ProjectModel, SampleModel
from backend.services.pipeline_service import (
    resolve_export_sources,
    safe_set_folder,
)
from backend.services.preprocess_service import (
    PREPROCESS_TOOLS,
    Affine,
    apply_affine_point,
    chain_hash,
    ensure_derived,
)
from backend.services.project_service import resolve_project_root
from backend.services.task_status import TaskCancelled
from backend.tools_registry import TOOL_REGISTRY, default_params

EXPORT_FORMATS = (
    "yolo_det", "yolo_seg", "yolo_obb", "yolo_pose", "yolo_cls",
    "coco_det", "coco_seg",
)
_ALLOWED_TYPES = {
    "yolo_det": ("rect",),
    "coco_det": ("rect",),
    "yolo_seg": ("rect", "poly", "ocr_quad", "obb"),
    "coco_seg": ("rect", "poly", "ocr_quad", "obb"),
    "yolo_obb": ("obb",),
    "yolo_pose": ("keypoint",),
    "yolo_cls": ("cls",),
}


def _clear_contents(path: str) -> None:
    if not os.path.isdir(path):
        return
    for name in os.listdir(path):
        p = os.path.join(path, name)
        try:
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
            else:
                os.remove(p)
        except OSError:
            pass


def _resolve_output_dir(
    project: ProjectModel,
    output_dir: str,
    folder_name: str,
) -> str:
    """输出根目录后追加格式文件夹（folder_name 可包含来源子目录）。"""
    if output_dir:
        base = os.path.abspath(output_dir)
    else:
        root = resolve_project_root(project)
        base = os.path.join(root, "datasets")
    return os.path.join(base, folder_name)


def _sample_size(sm: SampleModel) -> Tuple[int, int]:
    w, h = int(sm.width or 0), int(sm.height or 0)
    if (w <= 0 or h <= 0) and sm.path and os.path.isfile(sm.path):
        try:
            with Image.open(sm.path) as im:
                w, h = im.size
            sm.width, sm.height = int(w), int(h)
        except Exception:  # noqa: BLE001
            pass
    return w, h


def _load_json(text: str, default):
    if not text:
        return default
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return default


def _coords_to_points(coords) -> Optional[List[Tuple[float, float]]]:
    if not isinstance(coords, list) or not coords:
        return None
    if isinstance(coords[0], (list, tuple)):
        pts = [
            (float(p[0]), float(p[1]))
            for p in coords
            if isinstance(p, (list, tuple)) and len(p) >= 2
        ]
        return pts or None
    if len(coords) >= 4:
        x1, y1, x2, y2 = [float(v) for v in coords[:4]]
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return None


def _points_in_bounds(pts: List[Tuple[float, float]], w: int, h: int) -> bool:
    if w <= 0 or h <= 0:
        return True
    for x, y in pts:
        if x < -0.5 or y < -0.5 or x > w + 0.5 or y > h + 0.5:
            return False
    return True


def _clamp_point(pt: Tuple[float, float], w: int, h: int) -> Tuple[float, float]:
    return (
        max(0.0, min(float(w), float(pt[0]))),
        max(0.0, min(float(h), float(pt[1]))),
    )


def _bbox_of(pts: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _poly_area(pts: List[Tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    total = 0.0
    for i, (x1, y1) in enumerate(pts):
        x2, y2 = pts[(i + 1) % len(pts)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def _build_records(
    project: ProjectModel,
    fmt: str,
    include_auto: bool,
    image_source: str,
    source_set_ids: List[str],
    ops: Optional[List[Tuple[str, Dict[str, Any]]]] = None,
    on_step: Optional[Callable[[int, int, SampleModel], None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    seg = fmt.endswith("_seg")
    cls_task = fmt == "yolo_cls"
    pose_task = fmt == "yolo_pose"
    obb_task = fmt == "yolo_obb"
    allowed_types = _ALLOWED_TYPES.get(fmt, ("rect",))
    use_preprocessed = image_source == "preprocessed"
    ops = list(ops or []) if use_preprocessed else []
    effective_source = "preprocessed" if (use_preprocessed and ops) else "original"
    fallback_note = (
        "流程未配置预处理节点，已回退为原图导出"
        if use_preprocessed and not ops else ""
    )
    set_ids = {
        str(s or "default").strip() or "default"
        for s in (source_set_ids or [])
    } or {"default"}
    project_labels = {lb.name for lb in project.labels if lb.name}

    records: List[Dict[str, Any]] = []
    labels: set = set()
    issues: List[Dict[str, Any]] = []
    skipped_empty = 0
    skipped_no_size = 0

    def add_issue(code: str, sm: SampleModel, message: str,
                  ann: Optional[AnnotationModel] = None) -> None:
        issues.append({
            "code": code,
            "level": "warning",
            "sample_id": int(getattr(sm, "id", 0) or 0),
            "sample_path": sm.path,
            "ann_id": getattr(ann, "ann_id", "") if ann is not None else "",
            "message": message,
        })

    sorted_samples = sorted(project.samples, key=lambda s: s.path)
    total_samples = len(sorted_samples)
    for sample_idx, sm in enumerate(sorted_samples):
        if cancel_check is not None:
            cancel_check()
        if on_step is not None:
            on_step(sample_idx + 1, total_samples, sm)
        raw: List[AnnotationModel] = []
        for ann in sm.annotations:
            ann_set = str(ann.annotation_set_id or "default")
            if ann_set not in set_ids:
                continue
            if not include_auto and ann.producer != "manual":
                continue
            if ann.type not in allowed_types:
                continue
            raw.append(ann)
        if not raw:
            skipped_empty += 1
            add_issue(
                "empty_annotation", sm,
                f"样本在所选标注集 {sorted(set_ids)} 中没有适用于 {fmt} 的有效标注",
            )
            continue

        orig_w, orig_h = _sample_size(sm)
        processed_img: Optional[Image.Image] = None
        affine: Affine = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        if effective_source == "preprocessed":
            if not sm.path or not os.path.isfile(sm.path):
                skipped_no_size += 1
                continue
            try:
                derived = ensure_derived(
                    project, sm, ops, use_cache=True, save_file=True
                )
                processed_img = derived["image"]
                affine = derived["affine"]
                w, h = int(derived["width"]), int(derived["height"])
            except Exception:  # noqa: BLE001
                skipped_no_size += 1
                continue
        else:
            w, h = orig_w, orig_h
            if w <= 0 or h <= 0:
                skipped_no_size += 1
                continue
        vw = orig_w if orig_w > 0 else w
        vh = orig_h if orig_h > 0 else h

        anns_out: List[Dict[str, Any]] = []
        for ann in raw:
            label = str(ann.label or "").strip()
            if not label:
                add_issue("invalid_label", sm, "标注类别为空", ann)
                continue
            if project_labels and label not in project_labels:
                add_issue("invalid_label", sm, f"类别「{label}」未在项目标签中声明", ann)
            if cls_task:
                anns_out.append({
                    "kind": "cls", "label": label,
                    "bbox": None, "poly": None, "points": None,
                })
                labels.add(label)
                continue

            coords = _load_json(ann.coords_json, [])
            raw_pts = _coords_to_points(coords)
            if raw_pts is None:
                add_issue("invalid_box", sm, f"标注「{label}」坐标无效", ann)
                continue
            if not _points_in_bounds(raw_pts, vw, vh):
                add_issue(
                    "out_of_bounds", sm,
                    f"标注「{label}」坐标超出图像范围 {vw}x{vh}", ann,
                )
            mapped = [
                _clamp_point(apply_affine_point(affine, p), w, h) for p in raw_pts
            ]

            if pose_task:
                meta = _load_json(ann.meta_json, {}) or {}
                bbox_meta = meta.get("bbox") if isinstance(meta, dict) else None
                if (
                    isinstance(bbox_meta, (list, tuple)) and len(bbox_meta) >= 4
                ):
                    bx1, by1, bx2, by2 = [float(v) for v in bbox_meta[:4]]
                    corners = [
                        _clamp_point(apply_affine_point(affine, p), w, h)
                        for p in ((bx1, by1), (bx2, by1), (bx2, by2), (bx1, by2))
                    ]
                    x1, y1, x2, y2 = _bbox_of(corners)
                else:
                    x1, y1, x2, y2 = _bbox_of(mapped)
                bw, bh = x2 - x1, y2 - y1
                if bw < 2.0:
                    x1 = max(0.0, x1 - 2.0)
                    x2 = min(float(w), x2 + 2.0)
                    bw = x2 - x1
                if bh < 2.0:
                    y1 = max(0.0, y1 - 2.0)
                    y2 = min(float(h), y2 + 2.0)
                    bh = y2 - y1
                if not mapped or bw <= 1e-6 or bh <= 1e-6:
                    add_issue("tiny_box", sm, f"关键点标注「{label}」范围过小", ann)
                    continue
                visibility = meta.get("visibility") if isinstance(meta, dict) else None
                vis = [int(v) for v in visibility] if isinstance(visibility, list) else []
                while len(vis) < len(mapped):
                    vis.append(2)
                anns_out.append({
                    "kind": "keypoint", "label": label,
                    "bbox": (x1, y1, bw, bh), "poly": None,
                    "points": mapped, "visibility": vis[:len(mapped)],
                })
            elif obb_task:
                if len(mapped) < 4:
                    add_issue("invalid_box", sm, f"旋转框「{label}」需要 4 个角点", ann)
                    continue
                pts4 = mapped[:4]
                x1, y1, x2, y2 = _bbox_of(pts4)
                bw, bh = x2 - x1, y2 - y1
                if bw < 2.0 or bh < 2.0:
                    add_issue("tiny_box", sm, f"旋转框「{label}」{bw:.1f}x{bh:.1f} 过小", ann)
                    continue
                anns_out.append({
                    "kind": "obb", "label": label,
                    "bbox": (x1, y1, bw, bh), "poly": None,
                    "points": pts4,
                })
            else:
                x1, y1, x2, y2 = _bbox_of(mapped)
                bw, bh = x2 - x1, y2 - y1
                if bw <= 1e-6 or bh <= 1e-6:
                    continue
                if bw < 2.0 or bh < 2.0:
                    add_issue("tiny_box", sm, f"标注「{label}」{bw:.1f}x{bh:.1f} 过小", ann)
                    continue
                poly = mapped
                if seg and (len(poly) < 3 or _poly_area(poly) <= 1e-6):
                    continue
                anns_out.append({
                    "kind": "seg" if seg else "det",
                    "label": label,
                    "bbox": (x1, y1, bw, bh),
                    "poly": poly if seg else None,
                })
            labels.add(label)
        if not anns_out:
            skipped_empty += 1
            add_issue("empty_annotation", sm, "样本没有可导出的有效标注")
            continue
        records.append({
            "sample": sm,
            "image": processed_img,
            "w": w,
            "h": h,
            "anns": anns_out,
        })

    counts = dict(Counter(i["code"] for i in issues))
    return {
        "records": records,
        "classes": sorted(labels),
        "skipped_empty": skipped_empty,
        "skipped_no_size": skipped_no_size,
        "image_source": effective_source,
        "fallback_note": fallback_note,
        "ops": ops if effective_source == "preprocessed" else [],
        "issues": issues,
        "validation_counts": counts,
    }


def _split_records(
    records: List[Dict[str, Any]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, List[Dict[str, Any]]]:
    val_ratio = max(0.0, min(1.0, float(val_ratio or 0.0)))
    test_ratio = max(0.0, min(1.0, float(test_ratio or 0.0)))
    if val_ratio + test_ratio > 0.95:
        scale = 0.95 / (val_ratio + test_ratio)
        val_ratio *= scale
        test_ratio *= scale

    n = len(records)
    n_test = 0
    n_val = 0
    if n >= 2:
        if test_ratio > 0:
            n_test = min(max(1, round(n * test_ratio)), n - 1)
        remaining = n - n_test
        if val_ratio > 0 and remaining >= 2:
            n_val = min(max(1, round(n * val_ratio)), remaining - 1)
    n_train = n - n_val - n_test

    # 按 seed + 路径稳定排序，重复导出划分结果一致
    def _score(rec: Dict[str, Any]) -> str:
        key = f"{seed}:{rec['sample'].path}"
        return hashlib.sha1(key.encode("utf-8")).hexdigest()

    ordered = sorted(records, key=_score)
    out = {
        "train": ordered[:n_train],
        "val": ordered[n_train:n_train + n_val],
        "test": ordered[n_train + n_val:],
    }
    return out


def _write_yolo_meta(
    output_dir: str, classes: List[str], has_test: bool,
    task: str = "det", kpt_count: int = 0,
) -> None:
    names = "\n".join(f"  {i}: {lb}" for i, lb in enumerate(classes))
    if task == "cls":
        lines = [
            "# AiLabeling YOLO 分类格式导出",
            f"path: {os.path.abspath(output_dir)}",
            "train: train",
            "val: val",
        ]
        if has_test:
            lines.append("test: test")
    else:
        lines = [
            f"# AiLabeling YOLO ({task}) 格式导出",
            f"path: {os.path.abspath(output_dir)}",
            "train: images/train",
            "val: images/val",
        ]
        if has_test:
            lines.append("test: images/test")
        if task == "pose" and kpt_count > 0:
            lines.append(f"kpt_shape: [{kpt_count}, 3]")
    lines += [f"nc: {len(classes)}", "names:", names, ""]
    with open(os.path.join(output_dir, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(os.path.join(output_dir, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(classes) + "\n")


def _write_yolo_split(
    output_dir: str,
    split: str,
    records: List[Dict[str, Any]],
    cls_map: Dict[str, int],
    task: str,
    copy_images: bool,
    image_source: str,
    kpt_count: int = 0,
    on_record: Optional[Callable[[], None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Tuple[int, int, int]:
    img_dir = os.path.join(output_dir, "images", split)
    lbl_dir = os.path.join(output_dir, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    exported = 0
    total_shapes = 0
    copied = 0
    for rec in records:
        if cancel_check is not None:
            cancel_check()
        sm: SampleModel = rec["sample"]
        w, h = rec["w"], rec["h"]
        stem = os.path.splitext(os.path.basename(sm.path))[0]
        if image_source == "preprocessed":
            ext = ".jpg"
            name = f"{stem}{ext}"
            k = 1
            while os.path.exists(os.path.join(img_dir, name)):
                name = f"{stem}_{k}{ext}"
                k += 1
            rec["image"].save(os.path.join(img_dir, name), format="JPEG", quality=95)
            copied += 1
        else:
            ext = os.path.splitext(sm.path)[1].lower() or ".png"
            name = f"{stem}{ext}"
            k = 1
            while os.path.exists(os.path.join(img_dir, name)):
                name = f"{stem}_{k}{ext}"
                k += 1
            if copy_images and os.path.isfile(sm.path):
                try:
                    shutil.copyfile(sm.path, os.path.join(img_dir, name))
                    copied += 1
                except OSError:
                    pass
        rec["file_name"] = name
        out_stem = os.path.splitext(name)[0]
        lines: List[str] = []
        for ann in rec["anns"]:
            cls_id = cls_map[ann["label"]]
            if task == "seg":
                coords: List[str] = []
                for px, py in ann["poly"]:
                    coords.append(f"{max(0.0, min(1.0, px / w)):.6f}")
                    coords.append(f"{max(0.0, min(1.0, py / h)):.6f}")
                if len(coords) >= 6:
                    lines.append(f"{cls_id} " + " ".join(coords))
            elif task == "obb":
                pts = (ann.get("points") or [])[:4]
                if len(pts) < 4:
                    continue
                coords = []
                for px, py in pts:
                    coords.append(f"{max(0.0, min(1.0, px / w)):.6f}")
                    coords.append(f"{max(0.0, min(1.0, py / h)):.6f}")
                lines.append(f"{cls_id} " + " ".join(coords))
            elif task == "pose":
                x1, y1, bw, bh = ann["bbox"]
                cx = (x1 + bw / 2.0) / w
                cy = (y1 + bh / 2.0) / h
                parts = [
                    str(cls_id), f"{cx:.6f}", f"{cy:.6f}",
                    f"{bw / w:.6f}", f"{bh / h:.6f}",
                ]
                pts = ann.get("points") or []
                vis = ann.get("visibility") or []
                total_k = max(1, int(kpt_count or len(pts)))
                for i in range(total_k):
                    if i < len(pts):
                        px, py = pts[i]
                        v = int(vis[i]) if i < len(vis) else 2
                        parts.extend([
                            f"{max(0.0, min(1.0, px / w)):.6f}",
                            f"{max(0.0, min(1.0, py / h)):.6f}",
                            str(v),
                        ])
                    else:
                        parts.extend(["0", "0", "0"])
                lines.append(" ".join(parts))
            else:
                x1, y1, bw, bh = ann["bbox"]
                cx = (x1 + bw / 2.0) / w
                cy = (y1 + bh / 2.0) / h
                lines.append(
                    f"{cls_id} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}"
                )
        with open(os.path.join(lbl_dir, f"{out_stem}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        exported += 1
        total_shapes += len(lines)
        if on_record is not None:
            on_record()
    return exported, total_shapes, copied


def _write_yolo_cls_split(
    output_dir: str,
    split: str,
    records: List[Dict[str, Any]],
    copy_images: bool,
    image_source: str,
    on_record: Optional[Callable[[], None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Tuple[int, int, int]:
    split_dir = os.path.join(output_dir, split)
    os.makedirs(split_dir, exist_ok=True)
    exported = 0
    copied = 0
    for rec in records:
        if cancel_check is not None:
            cancel_check()
        sm: SampleModel = rec["sample"]
        anns = rec["anns"]
        label = anns[0]["label"] if anns else "class"
        folder = str(label).replace("/", "_").replace("\\", "_") or "class"
        dest_dir = os.path.join(split_dir, folder)
        os.makedirs(dest_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(sm.path))[0]
        ext = ".jpg" if image_source == "preprocessed" else (
            os.path.splitext(sm.path)[1].lower() or ".png"
        )
        name = f"{stem}{ext}"
        k = 1
        while os.path.exists(os.path.join(dest_dir, name)):
            name = f"{stem}_{k}{ext}"
            k += 1
        if image_source == "preprocessed":
            rec["image"].save(os.path.join(dest_dir, name), format="JPEG", quality=95)
            copied += 1
        elif copy_images and os.path.isfile(sm.path):
            try:
                shutil.copyfile(sm.path, os.path.join(dest_dir, name))
                copied += 1
            except OSError:
                pass
        rec["file_name"] = f"{split}/{folder}/{name}"
        exported += 1
        if on_record is not None:
            on_record()
    return exported, exported, copied


def _write_coco_split(
    output_dir: str,
    split: str,
    records: List[Dict[str, Any]],
    classes: List[str],
    cls_map: Dict[str, int],
    seg: bool,
    copy_images: bool,
    image_source: str,
    on_record: Optional[Callable[[], None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Tuple[int, int, int]:
    img_dir = os.path.join(output_dir, "images", split)
    ann_dir = os.path.join(output_dir, "annotations")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(ann_dir, exist_ok=True)
    images_json: List[Dict[str, Any]] = []
    anns_json: List[Dict[str, Any]] = []
    ann_seq = 1
    exported = 0
    total_shapes = 0
    copied = 0
    for img_id, rec in enumerate(records, start=1):
        if cancel_check is not None:
            cancel_check()
        sm: SampleModel = rec["sample"]
        w, h = rec["w"], rec["h"]
        stem = os.path.splitext(os.path.basename(sm.path))[0]
        if image_source == "preprocessed":
            ext = ".jpg"
            name = f"{stem}{ext}"
            k = 1
            while os.path.exists(os.path.join(img_dir, name)):
                name = f"{stem}_{k}{ext}"
                k += 1
            rec["image"].save(os.path.join(img_dir, name), format="JPEG", quality=95)
            copied += 1
        else:
            ext = os.path.splitext(sm.path)[1].lower() or ".png"
            name = f"{stem}{ext}"
            k = 1
            while os.path.exists(os.path.join(img_dir, name)):
                name = f"{stem}_{k}{ext}"
                k += 1
            if copy_images and os.path.isfile(sm.path):
                try:
                    shutil.copyfile(sm.path, os.path.join(img_dir, name))
                    copied += 1
                except OSError:
                    pass
        rec["file_name"] = name
        images_json.append({
            "id": img_id,
            "file_name": f"{split}/{name}",
            "width": int(w),
            "height": int(h),
        })
        for ann in rec["anns"]:
            x1, y1, bw, bh = ann["bbox"]
            item: Dict[str, Any] = {
                "id": ann_seq,
                "image_id": img_id,
                "category_id": cls_map[ann["label"]] + 1,
                "bbox": [round(x1, 3), round(y1, 3), round(bw, 3), round(bh, 3)],
                "area": round(max(1.0, float(bw * bh)), 3),
                "iscrowd": 0,
            }
            if seg and ann["poly"]:
                flat: List[float] = []
                for px, py in ann["poly"]:
                    flat.extend([round(px, 3), round(py, 3)])
                item["segmentation"] = [flat]
                item["area"] = round(max(1.0, _poly_area(ann["poly"])), 3)
            else:
                item["segmentation"] = []
            anns_json.append(item)
            ann_seq += 1
            total_shapes += 1
        exported += 1
        if on_record is not None:
            on_record()

    coco = {
        "info": {
            "description": "AiLabeling COCO 格式导出",
            "version": "1.0",
            "date_created": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "licenses": [],
        "images": images_json,
        "annotations": anns_json,
        "categories": [
            {"id": cls_map[lb] + 1, "name": lb, "supercategory": ""}
            for lb in classes
        ],
    }
    with open(
        os.path.join(ann_dir, f"instances_{split}.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)
    return exported, total_shapes, copied


def _write_coco_configs(out_dir: str, classes: List[str], has_test: bool) -> List[str]:
    configs_dir = os.path.join(out_dir, "configs")
    os.makedirs(configs_dir, exist_ok=True)
    names = "\n".join(f"  {i}: {lb}" for i, lb in enumerate(classes))
    yolo_lines = [
        "# Ultralytics YOLO 数据集配置（COCO 标注目录配套说明）",
        f"path: {os.path.abspath(out_dir)}",
        "train: images/train",
        "val: images/val",
    ]
    if has_test:
        yolo_lines.append("test: images/test")
    yolo_lines += [f"nc: {len(classes)}", "names:", names, ""]
    ultralytics_path = os.path.join(configs_dir, "ultralytics_coco.yaml")
    with open(ultralytics_path, "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines))
    readme_path = os.path.join(configs_dir, "mmdetection_README.md")
    class_list = ", ".join(f"'{c}'" for c in classes)
    readme = (
        "# COCO 导出目录与训练框架配置说明\n\n"
        f"- 图片目录：`images/train`、`images/val`"
        + ("、`images/test`" if has_test else "")
        + "\n"
        "- 标注目录：`annotations/instances_train.json`、`instances_val.json`"
        + ("、`instances_test.json`" if has_test else "")
        + "\n"
        f"- 类别（{len(classes)}）：{class_list}\n\n"
        "## Ultralytics\n\n"
        "可直接使用同目录 `ultralytics_coco.yaml`，或在训练脚本中指定 `data=configs/ultralytics_coco.yaml`。\n"
        "注意：Ultralytics 默认从 YOLO txt 标签读取；若直接用 COCO JSON 训练，"
        "需先转换为 YOLO 格式，或将 `annotations/` 提供给支持 COCO 的训练框架。\n\n"
        "## MMDetection\n\n"
        "在 dataset 配置中使用 `CocoDataset`：\n\n"
        "```python\n"
        "data_root = r'" + os.path.abspath(out_dir) + "'\n"
        "ann_file = 'annotations/instances_train.json'\n"
        "data_prefix = dict(img='images/train/')\n"
        f"metainfo = dict(classes={tuple(classes)!r})\n"
        "```\n"
    )
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme)
    return [
        os.path.relpath(ultralytics_path, out_dir).replace("\\", "/"),
        os.path.relpath(readme_path, out_dir).replace("\\", "/"),
    ]


def _export_single_dataset(
    db: Session,
    project: ProjectModel,
    *,
    fmt: str,
    output_dir: str = "",
    include_auto: bool = False,
    copy_images: bool = True,
    image_source: str = "original",
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    seed: int = 42,
    generate_configs: bool = False,
    source_set_ids: List[str],
    ops: List[Tuple[str, Dict[str, Any]]],
    output_folder: str,
    merge_sources: bool = False,
    scope_label: str = "",
    on_progress: Optional[Callable[[float, str, str], None]] = None,
    cancel_event=None,
) -> Dict[str, Any]:
    fmt = fmt if fmt in EXPORT_FORMATS else "yolo_det"

    def _emit(pct: float, message: str, log_line: str = "") -> None:
        if on_progress is not None:
            try:
                on_progress(max(0.0, min(1.0, float(pct))), message, log_line)
            except TaskCancelled:
                raise
            except Exception:  # noqa: BLE001
                pass

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise TaskCancelled()

    _check_cancel()
    label = scope_label or ",".join(source_set_ids)
    _emit(0.01, "准备导出数据集", f"format={fmt} · source={label}")

    out_dir = _resolve_output_dir(project, output_dir, output_folder)

    if fmt == "yolo_cls":
        for split in ("train", "val", "test"):
            split_dir = os.path.join(out_dir, split)
            if os.path.isdir(split_dir):
                shutil.rmtree(split_dir, ignore_errors=True)
    else:
        images_root = os.path.join(out_dir, "images")
        labels_root = os.path.join(out_dir, "labels")
        ann_root = os.path.join(out_dir, "annotations")
        for d in (images_root, labels_root, ann_root):
            os.makedirs(d, exist_ok=True)
            _clear_contents(d)
        configs_root = os.path.join(out_dir, "configs")
        if fmt.startswith("coco") and generate_configs and os.path.isdir(configs_root):
            shutil.rmtree(configs_root, ignore_errors=True)

    _check_cancel()
    _emit(0.03, "整理样本与标注", "开始读取样本并整理标注记录")
    built = _build_records(
        project, fmt, include_auto, image_source, source_set_ids, ops,
        on_step=lambda done, total, sm: _emit(
            0.03 + 0.47 * done / max(1, total),
            f"整理样本 {done}/{total}",
            f"样本 {done}/{total}: {sm.path}",
        ),
        cancel_check=_check_cancel,
    )
    records = built["records"]
    classes = built["classes"]
    cls_map = {lb: i for i, lb in enumerate(classes)}
    seg = fmt.endswith("_seg")
    effective_source = built["image_source"]

    _check_cancel()
    _emit(0.5, f"整理完成：{len(records)} 条记录，开始写入数据集")
    split_records = _split_records(records, val_ratio, test_ratio, seed)
    split_counts = {k: len(v) for k, v in split_records.items()}
    split_files: Dict[str, List[str]] = {}
    exported_images = 0
    total_shapes = 0
    copied_images = 0
    has_test = bool(split_records.get("test"))
    written_total = 0

    def _on_write_record() -> None:
        nonlocal written_total
        written_total += 1
        total_records = max(1, len(records))
        pct = 0.52 + 0.43 * min(1.0, written_total / total_records)
        _emit(
            pct,
            f"写入数据集 {written_total}/{len(records)}",
            f"写入第 {written_total} 条记录",
        )

    if fmt == "yolo_cls":
        for split in ("train", "val", "test"):
            items = split_records.get(split, [])
            if split == "test" and not items:
                continue
            _check_cancel()
            exp, shapes, copied = _write_yolo_cls_split(
                out_dir, split, items, copy_images, effective_source,
                on_record=_on_write_record, cancel_check=_check_cancel,
            )
            exported_images += exp
            total_shapes += shapes
            copied_images += copied
            split_files[split] = [r["file_name"] for r in items]
        _write_yolo_meta(out_dir, classes, has_test, task="cls")
    elif fmt.startswith("yolo"):
        task = (
            "seg" if seg else
            "obb" if fmt == "yolo_obb" else
            "pose" if fmt == "yolo_pose" else
            "det"
        )
        kpt_count = 0
        if task == "pose":
            kpt_count = max(
                (
                    len(ann.get("points") or [])
                    for rec in records for ann in rec["anns"]
                    if ann.get("kind") == "keypoint"
                ),
                default=0,
            )
        for split in ("train", "val", "test"):
            items = split_records.get(split, [])
            if split == "test" and not items:
                continue
            _check_cancel()
            exp, shapes, copied = _write_yolo_split(
                out_dir, split, items, cls_map, task,
                copy_images, effective_source, kpt_count=kpt_count,
                on_record=_on_write_record, cancel_check=_check_cancel,
            )
            exported_images += exp
            total_shapes += shapes
            copied_images += copied
            split_files[split] = [r["file_name"] for r in items]
        _write_yolo_meta(
            out_dir, classes, has_test, task=task, kpt_count=kpt_count
        )
    else:
        for split in ("train", "val", "test"):
            items = split_records.get(split, [])
            if split == "test" and not items:
                continue
            _check_cancel()
            exp, shapes, copied = _write_coco_split(
                out_dir, split, items, classes, cls_map, seg,
                copy_images, effective_source,
                on_record=_on_write_record, cancel_check=_check_cancel,
            )
            exported_images += exp
            total_shapes += shapes
            copied_images += copied
            split_files[split] = [r["file_name"] for r in items]

    _check_cancel()
    _emit(0.96, "写入校验报告与 manifest", "生成 validation.json / export_log.txt / manifest.json")
    config_files: List[str] = []
    if fmt.startswith("coco") and generate_configs:
        config_files = _write_coco_configs(out_dir, classes, has_test)

    validation_counts = dict(built.get("validation_counts", {}))
    validation_issues = list(built.get("issues", []))
    validation_path = os.path.join(out_dir, "validation.json")
    with open(validation_path, "w", encoding="utf-8") as f:
        json.dump({
            "format": fmt,
            "counts": validation_counts,
            "total": len(validation_issues),
            "issues": validation_issues,
        }, f, ensure_ascii=False, indent=2)
    log_path = os.path.join(out_dir, "export_log.txt")
    log_lines = [
        f"AiLabeling export log",
        f"format: {fmt}",
        f"source_set_ids: {', '.join(source_set_ids)}",
        f"output: {out_dir}",
        f"images: {exported_images}, shapes: {total_shapes}",
        f"validation issues: {len(validation_issues)} ({validation_counts})",
    ]
    for issue in validation_issues:
        log_lines.append(
            f"[{issue['code']}] sample_id={issue['sample_id']} "
            f"ann_id={issue['ann_id']} path={issue['sample_path']} :: {issue['message']}"
        )
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    manifest = {
        "name": os.path.basename(os.path.normpath(out_dir)),
        "task_type": fmt,
        "format": fmt,
        "source_set_ids": list(source_set_ids),
        "merge_sources": bool(merge_sources),
        "classes": list(classes),
        "images": int(exported_images),
        "boxes": int(total_shapes),
        "image_source": effective_source,
        "preprocess_chain": [step[0] for step in built["ops"]],
        "val_ratio": float(val_ratio or 0.0),
        "test_ratio": float(test_ratio or 0.0),
        "seed": int(seed),
        "splits": {
            "counts": split_counts,
            "files": split_files,
        },
        "validation": {
            "total": len(validation_issues),
            "counts": validation_counts,
        },
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_project": project.name,
    }
    if fmt.startswith("yolo"):
        manifest["data_yaml"] = "data.yaml"
        manifest["classes_txt"] = "classes.txt"
    else:
        manifest["image_root"] = "images"
        manifest["annotations_dir"] = "annotations"
    if config_files:
        manifest["configs"] = config_files
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    imported = int(exported_images)
    skipped_empty = built["skipped_empty"]
    skipped_no_size = built["skipped_no_size"]
    summary_parts = [
        f"输出目录：{out_dir}",
        f"格式：{fmt} · 来源：{label} · 图片源：{effective_source}",
        f"导出图片：{imported} 张 · 标注 {total_shapes} 条",
        f"划分：train {split_counts.get('train', 0)} / "
        f"val {split_counts.get('val', 0)} / test {split_counts.get('test', 0)}",
        f"类别({len(classes)})：{', '.join(classes) if classes else '（无）'}",
    ]
    if built["fallback_note"]:
        summary_parts.append(f"提示：{built['fallback_note']}")
    if skipped_empty:
        summary_parts.append(f"跳过(无有效标注)：{skipped_empty} 张")
    if skipped_no_size:
        summary_parts.append(f"跳过(缺尺寸/处理失败)：{skipped_no_size} 张")
    if validation_issues:
        summary_parts.append(
            f"校验：发现 {len(validation_issues)} 个问题"
            f"（{', '.join(f'{k} x{v}' for k, v in validation_counts.items())}），"
            "详见 validation.json / export_log.txt"
        )
    if config_files:
        summary_parts.append("训练框架配置：" + "、".join(config_files))
    try:
        db.commit()
    except Exception:  # noqa: BLE001
        pass
    _emit(0.99, "导出完成", f"输出目录：{out_dir}")
    return {
        "output_dir": out_dir,
        "task_type": fmt,
        "format": fmt,
        "image_source": effective_source,
        "source_set_ids": list(source_set_ids),
        "merge_sources": bool(merge_sources),
        "classes": classes,
        "exported_images": imported,
        "total_boxes": total_shapes,
        "copied_images": copied_images,
        "skipped_empty": skipped_empty,
        "skipped_no_size": skipped_no_size,
        "splits": split_counts,
        "validation": {
            "total": len(validation_issues),
            "counts": validation_counts,
            "report_path": validation_path,
            "log_path": log_path,
        },
        "summary": "\n".join(summary_parts),
    }


def _source_descriptors(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for src in sources or []:
        out.append({
            "annotation_set_id": str(src.get("annotation_set_id") or "default"),
            "node_id": str(src.get("node_id") or ""),
            "tool_id": str(src.get("tool_id") or ""),
            "name": str(src.get("name") or src.get("annotation_set_id") or "default"),
            "preprocess_chain": [
                tool_id for tool_id, _params in (src.get("preprocess_ops") or [])
            ],
        })
    return out


def export_dataset(
    db: Session,
    project: ProjectModel,
    *,
    fmt: str,
    output_dir: str = "",
    include_auto: bool = False,
    copy_images: bool = True,
    image_source: str = "original",
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    seed: int = 42,
    generate_configs: bool = False,
    node_id: str = "",
    source_set_ids: Optional[List[str]] = None,
    merge_sources: bool = False,
    on_progress: Optional[Callable[[float, str, str], None]] = None,
    cancel_event=None,
) -> Dict[str, Any]:
    """导出数据集：沿节点上游/显式标注集导出；多来源支持分别导出或合并导出。"""
    fmt = fmt if fmt in EXPORT_FORMATS else "yolo_det"
    pipeline = _load_json(project.pipeline_json, {}) or {}
    sources = resolve_export_sources(
        pipeline, str(node_id or ""), list(source_set_ids or [])
    )
    if not sources:
        sources = [{
            "node_id": "", "tool_id": "", "annotation_set_id": "default",
            "name": "default", "preprocess_ops": [],
        }]
    set_ids = [str(s.get("annotation_set_id") or "default") for s in sources]
    ops_list = [list(s.get("preprocess_ops") or []) for s in sources]
    do_merge = bool(merge_sources) or len(sources) == 1
    if do_merge:
        ops = ops_list[0] if ops_list else []
        if len(sources) > 1 and str(image_source or "original") == "preprocessed":
            hashes = {chain_hash(ops_i) for ops_i in ops_list}
            if len(hashes) > 1:
                raise ValueError(
                    "合并导出要求各上游来源使用相同预处理链，请改用分别导出或统一预处理链"
                )
        label = "合并上游来源" if (merge_sources and len(sources) > 1) else set_ids[0]
        report = _export_single_dataset(
            db, project, fmt=fmt, output_dir=output_dir,
            include_auto=include_auto, copy_images=copy_images,
            image_source=image_source, val_ratio=val_ratio,
            test_ratio=test_ratio, seed=seed,
            generate_configs=generate_configs,
            source_set_ids=set_ids, ops=ops,
            output_folder=fmt,
            merge_sources=bool(merge_sources),
            scope_label=label,
            on_progress=on_progress, cancel_event=cancel_event,
        )
        report["sources"] = _source_descriptors(sources)
        return report

    # 多来源分别导出
    reports: List[Dict[str, Any]] = []
    total = max(1, len(sources))
    for idx, src in enumerate(sources):
        sid = str(src.get("annotation_set_id") or "default")
        sub_progress = None
        if on_progress is not None:
            def _sub(pct, msg, log, _idx=idx, _sid=sid):
                on_progress(
                    (_idx + max(0.0, min(1.0, float(pct)))) / total,
                    f"[{_sid}] {msg}", log,
                )
            sub_progress = _sub
        rep = _export_single_dataset(
            db, project, fmt=fmt, output_dir=output_dir,
            include_auto=include_auto, copy_images=copy_images,
            image_source=image_source, val_ratio=val_ratio,
            test_ratio=test_ratio, seed=seed,
            generate_configs=generate_configs,
            source_set_ids=[sid], ops=list(src.get("preprocess_ops") or []),
            output_folder=f"{fmt}/{safe_set_folder(sid)}",
            merge_sources=False, scope_label=sid,
            on_progress=sub_progress, cancel_event=cancel_event,
        )
        reports.append(rep)
    classes: List[str] = []
    for rep in reports:
        for lb in rep.get("classes") or []:
            if lb not in classes:
                classes.append(lb)
    splits_total = {"train": 0, "val": 0, "test": 0}
    for rep in reports:
        for k, v in (rep.get("splits") or {}).items():
            splits_total[k] = splits_total.get(k, 0) + int(v or 0)
    out_dirs = [r["output_dir"] for r in reports]
    common_dir = os.path.commonpath(out_dirs) if out_dirs else os.path.abspath(output_dir or ".")
    sources_info = []
    for src, rep in zip(sources, reports):
        desc = _source_descriptors([src])[0]
        desc.update({
            "output_dir": rep["output_dir"],
            "images": rep.get("exported_images", 0),
            "boxes": rep.get("total_boxes", 0),
            "classes": rep.get("classes", []),
        })
        sources_info.append(desc)
    summary = [
        f"来源分别导出（{len(reports)} 个）：",
    ]
    for rep in reports:
        summary.append(
            f"  - {rep['output_dir']}：{rep.get('exported_images', 0)} 图 / "
            f"{rep.get('total_boxes', 0)} 标注"
        )
    return {
        "output_dir": common_dir,
        "task_type": fmt,
        "format": fmt,
        "image_source": image_source,
        "source_set_ids": set_ids,
        "merge_sources": False,
        "classes": classes,
        "exported_images": sum(int(r.get("exported_images", 0) or 0) for r in reports),
        "total_boxes": sum(int(r.get("total_boxes", 0) or 0) for r in reports),
        "copied_images": sum(int(r.get("copied_images", 0) or 0) for r in reports),
        "skipped_empty": sum(int(r.get("skipped_empty", 0) or 0) for r in reports),
        "skipped_no_size": sum(int(r.get("skipped_no_size", 0) or 0) for r in reports),
        "splits": splits_total,
        "validation": {},
        "exports": reports,
        "sources": sources_info,
        "summary": "\n".join(summary),
    }


# ---------------------------------------------------------------------- #
# PaddleOCR det / rec 导出（后台任务复用，带进度/取消）
# ---------------------------------------------------------------------- #
def _ocr_points(ann: AnnotationModel) -> List[List[float]]:
    coords = _load_json(ann.coords_json, [])
    pts: List[List[float]] = []
    if coords and isinstance(coords[0], (list, tuple)):
        for p in coords:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                pts.append([float(p[0]), float(p[1])])
    elif len(coords) >= 4:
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
    meta = _load_json(ann.meta_json, {}) if ann.meta_json else {}
    return bool(isinstance(meta, dict) and (meta.get("difficult") or meta.get("ignore")))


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


def _write_paddle_manifest(
    output_dir: str,
    project: ProjectModel,
    task_type: str,
    classes: List[str],
    images: int,
    boxes: int,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    manifest = {
        "name": os.path.basename(os.path.normpath(output_dir)),
        "task_type": task_type,
        "format": task_type,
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


def _export_paddle_single(
    db: Session,
    project: ProjectModel,
    *,
    mode: str = "det",
    output_dir: str = "",
    include_auto: bool = False,
    copy_images: bool = True,
    image_source: str = "original",
    source_set_ids: List[str],
    ops: List[Tuple[str, Dict[str, Any]]],
    output_folder: str,
    merge_sources: bool = False,
    scope_label: str = "",
    on_progress: Optional[Callable[[float, str, str], None]] = None,
    cancel_event=None,
) -> Dict[str, Any]:
    mode = mode if mode in ("det", "rec") else "det"
    task_type = f"paddleocr_{mode}"
    set_ids = {
        str(s or "default").strip() or "default"
        for s in (source_set_ids or [])
    } or {"default"}
    label_scope = scope_label or ",".join(source_set_ids)

    def _emit(pct: float, message: str, log_line: str = "") -> None:
        if on_progress is not None:
            try:
                on_progress(max(0.0, min(1.0, float(pct))), message, log_line)
            except TaskCancelled:
                raise
            except Exception:  # noqa: BLE001
                pass

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise TaskCancelled()

    _check_cancel()
    _emit(0.01, "准备导出 PaddleOCR 数据集", f"mode={mode} · source={label_scope}")
    output_dir = _resolve_output_dir(project, output_dir, output_folder)
    use_preprocessed = str(image_source or "original") == "preprocessed"
    ops = list(ops or []) if use_preprocessed else []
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

    ordered_samples = sorted(project.samples, key=lambda s: s.path)
    total_samples = max(1, len(ordered_samples))
    for sample_idx, sm in enumerate(ordered_samples):
        _check_cancel()
        anns = []
        for ann in sm.annotations:
            if str(ann.annotation_set_id or "default") not in set_ids:
                continue
            if ann.type not in ("ocr_quad", "poly", "rect"):
                continue
            if not include_auto and ann.producer != "manual":
                continue
            pts = _ocr_points(ann)
            if len(pts) < 4:
                continue
            anns.append((ann, pts))
        if not anns:
            skipped_empty += 1
            _emit(
                0.05 + 0.9 * (sample_idx + 1) / total_samples,
                f"整理 OCR 样本 {sample_idx + 1}/{len(ordered_samples)}",
                f"跳过无有效 OCR 标注样本：{sm.path}",
            )
            continue

        processed_img = None
        affine = None
        if effective_source == "preprocessed":
            try:
                derived = ensure_derived(
                    project, sm, ops, use_cache=True, save_file=True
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
            if copy_images:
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
            try:
                if processed_img is not None:
                    img = processed_img
                else:
                    with Image.open(sm.path) as raw:
                        img = raw.convert("RGB")
                for idx, (ann, pts) in enumerate(anns):
                    _check_cancel()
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
            except TaskCancelled:
                raise
            except Exception:  # noqa: BLE001
                skipped_empty += 1
        _emit(
            0.05 + 0.9 * (sample_idx + 1) / total_samples,
            f"导出 OCR 样本 {sample_idx + 1}/{len(ordered_samples)}",
            f"处理样本：{sm.path}",
        )

    _check_cancel()
    _emit(0.96, "写入 OCR 标注文件与 manifest", "生成 label 文件并写入 manifest")
    label_file = "label.txt" if mode == "det" else "rec_gt.txt"
    with open(os.path.join(output_dir, label_file), "w", encoding="utf-8") as f:
        f.write("\n".join(label_lines) + ("\n" if label_lines else ""))

    classes = sorted({
        (json.loads(ann.coords_json) and ann.label) or "text"
        for sm in project.samples for ann in sm.annotations
        if str(ann.annotation_set_id or "default") in set_ids
        and ann.type in ("ocr_quad", "poly", "rect")
        and (include_auto or ann.producer == "manual")
    })
    _write_paddle_manifest(
        output_dir, project, task_type, classes, exported_images, total_texts,
        extra={
            "label_file": label_file,
            "mode": mode,
            "source_set_ids": list(source_set_ids),
            "merge_sources": bool(merge_sources),
            "image_source": effective_source,
        },
    )

    summary_parts = [
        f"输出目录：{output_dir}",
        f"模式：{mode} · 来源：{label_scope} · 导出 {exported_images} 条 · 文本 {total_texts} 条",
        f"标注文件：{label_file}",
    ]
    if skipped_empty:
        summary_parts.append(f"跳过(无有效OCR标注)：{skipped_empty} 张")
    try:
        db.commit()
    except Exception:  # noqa: BLE001
        pass
    _emit(0.99, "导出完成", f"输出目录：{output_dir}")
    return {
        "output_dir": output_dir,
        "task_type": task_type,
        "format": task_type,
        "image_source": effective_source,
        "source_set_ids": list(source_set_ids),
        "merge_sources": bool(merge_sources),
        "classes": classes,
        "exported_images": exported_images,
        "total_boxes": total_texts,
        "copied_images": copied_images,
        "skipped_empty": skipped_empty,
        "skipped_no_size": 0,
        "splits": {},
        "validation": {},
        "summary": "\n".join(summary_parts),
    }


def export_paddleocr_dataset(
    db: Session,
    project: ProjectModel,
    *,
    mode: str = "det",
    output_dir: str = "",
    include_auto: bool = False,
    copy_images: bool = True,
    image_source: str = "original",
    node_id: str = "",
    source_set_ids: Optional[List[str]] = None,
    merge_sources: bool = False,
    on_progress: Optional[Callable[[float, str, str], None]] = None,
    cancel_event=None,
) -> Dict[str, Any]:
    mode = mode if mode in ("det", "rec") else "det"
    task_type = f"paddleocr_{mode}"
    pipeline = _load_json(project.pipeline_json, {}) or {}
    sources = resolve_export_sources(
        pipeline, str(node_id or ""), list(source_set_ids or [])
    )
    if not sources:
        sources = [{
            "node_id": "", "tool_id": "", "annotation_set_id": "default",
            "name": "default", "preprocess_ops": [],
        }]
    set_ids = [str(s.get("annotation_set_id") or "default") for s in sources]
    ops_list = [list(s.get("preprocess_ops") or []) for s in sources]
    do_merge = bool(merge_sources) or len(sources) == 1
    if do_merge:
        ops = ops_list[0] if ops_list else []
        if len(sources) > 1 and str(image_source or "original") == "preprocessed":
            hashes = {chain_hash(ops_i) for ops_i in ops_list}
            if len(hashes) > 1:
                raise ValueError(
                    "合并导出要求各上游来源使用相同预处理链，请改用分别导出或统一预处理链"
                )
        label = "合并上游来源" if (merge_sources and len(sources) > 1) else set_ids[0]
        rep = _export_paddle_single(
            db, project, mode=mode, output_dir=output_dir,
            include_auto=include_auto, copy_images=copy_images,
            image_source=image_source, source_set_ids=set_ids, ops=ops,
            output_folder=task_type, merge_sources=bool(merge_sources),
            scope_label=label, on_progress=on_progress, cancel_event=cancel_event,
        )
        rep["sources"] = _source_descriptors(sources)
        return rep

    reports: List[Dict[str, Any]] = []
    total = max(1, len(sources))
    for idx, src in enumerate(sources):
        sid = str(src.get("annotation_set_id") or "default")
        sub_progress = None
        if on_progress is not None:
            def _sub(pct, msg, log, _idx=idx, _sid=sid):
                on_progress(
                    (_idx + max(0.0, min(1.0, float(pct)))) / total,
                    f"[{_sid}] {msg}", log,
                )
            sub_progress = _sub
        rep = _export_paddle_single(
            db, project, mode=mode, output_dir=output_dir,
            include_auto=include_auto, copy_images=copy_images,
            image_source=image_source, source_set_ids=[sid],
            ops=list(src.get("preprocess_ops") or []),
            output_folder=f"{task_type}/{safe_set_folder(sid)}",
            merge_sources=False, scope_label=sid,
            on_progress=sub_progress, cancel_event=cancel_event,
        )
        reports.append(rep)
    classes: List[str] = []
    for rep in reports:
        for lb in rep.get("classes") or []:
            if lb not in classes:
                classes.append(lb)
    out_dirs = [r["output_dir"] for r in reports]
    common_dir = os.path.commonpath(out_dirs) if out_dirs else os.path.abspath(output_dir or ".")
    sources_info = []
    for src, rep in zip(sources, reports):
        desc = _source_descriptors([src])[0]
        desc.update({
            "output_dir": rep["output_dir"],
            "images": rep.get("exported_images", 0),
            "boxes": rep.get("total_boxes", 0),
            "classes": rep.get("classes", []),
        })
        sources_info.append(desc)
    summary = [
        f"OCR 来源分别导出（{len(reports)} 个）：",
        *[
            f"  - {rep['output_dir']}：{rep.get('exported_images', 0)} 图 / "
            f"{rep.get('total_boxes', 0)} 标注"
            for rep in reports
        ],
    ]
    return {
        "output_dir": common_dir,
        "task_type": task_type,
        "format": task_type,
        "image_source": image_source,
        "source_set_ids": set_ids,
        "merge_sources": False,
        "classes": classes,
        "exported_images": sum(int(r.get("exported_images", 0) or 0) for r in reports),
        "total_boxes": sum(int(r.get("total_boxes", 0) or 0) for r in reports),
        "copied_images": sum(int(r.get("copied_images", 0) or 0) for r in reports),
        "skipped_empty": sum(int(r.get("skipped_empty", 0) or 0) for r in reports),
        "skipped_no_size": 0,
        "splits": {},
        "validation": {},
        "exports": reports,
        "sources": sources_info,
        "summary": "\n".join(summary),
    }
