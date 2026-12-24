"""标准数据集导出：YOLO / COCO（检测、实例分割）+ 可复现 train/val/test 划分。

支持两种图片源：
- original：直接使用原图；
- preprocessed：按项目流程中的预处理节点顺序处理原图，并把标注坐标从原图
  映射到预处理结果图坐标系后输出。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PIL import Image
from sqlalchemy.orm import Session

from backend.models import AnnotationModel, ProjectModel, SampleModel
from backend.services.preprocess_service import (
    PREPROCESS_TOOLS,
    Affine,
    apply_affine_point,
    apply_preprocess_chain,
)
from backend.services.project_service import resolve_project_root
from backend.tools_registry import TOOL_REGISTRY, default_params

EXPORT_FORMATS = ("yolo_det", "yolo_seg", "coco_det", "coco_seg")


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


def _resolve_output_dir(project: ProjectModel, output_dir: str, folder_name: str) -> str:
    """输出根目录后统一追加一级格式文件夹（如 yolo_det / coco_seg）。"""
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


def preprocess_ops_for_project(project: ProjectModel) -> List[Tuple[str, Dict[str, Any]]]:
    """按流程顺序提取项目中的预处理节点（tool_id, params）。"""
    pipeline = _load_json(project.pipeline_json, {}) or {}
    nodes = pipeline.get("nodes", []) if isinstance(pipeline, dict) else []
    ordered = sorted(
        [n for n in nodes if isinstance(n, dict)],
        key=lambda n: (int(n.get("level", 0) or 0), int(n.get("order", 0) or 0)),
    )
    ops: List[Tuple[str, Dict[str, Any]]] = []
    for node in ordered:
        tool_id = str(node.get("tool_id") or "")
        if tool_id not in PREPROCESS_TOOLS or tool_id not in TOOL_REGISTRY:
            continue
        params = default_params(tool_id)
        if isinstance(node.get("params"), dict):
            params.update(node["params"])
        ops.append((tool_id, params))
    return ops


def _annotation_points(ann: AnnotationModel, seg: bool) -> Optional[List[Tuple[float, float]]]:
    if not ann.label:
        return None
    if seg:
        if ann.type not in ("rect", "poly", "ocr_quad"):
            return None
    elif ann.type != "rect":
        return None
    coords = _load_json(ann.coords_json, [])
    if not isinstance(coords, list) or not coords:
        return None
    if isinstance(coords[0], (list, tuple)):
        pts = [
            (float(p[0]), float(p[1]))
            for p in coords
            if isinstance(p, (list, tuple)) and len(p) >= 2
        ]
        return pts if len(pts) >= 3 else None
    if len(coords) >= 4:
        x1, y1, x2, y2 = [float(v) for v in coords[:4]]
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return None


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
) -> Dict[str, Any]:
    seg = fmt.endswith("_seg")
    use_preprocessed = image_source == "preprocessed"
    ops = preprocess_ops_for_project(project) if use_preprocessed else []
    effective_source = "preprocessed" if (use_preprocessed and ops) else "original"
    fallback_note = (
        "流程中未配置预处理节点，已回退为原图导出"
        if use_preprocessed and not ops else ""
    )

    records: List[Dict[str, Any]] = []
    labels: set = set()
    skipped_empty = 0
    skipped_no_size = 0

    for sm in sorted(project.samples, key=lambda s: s.path):
        raw: List[Tuple[AnnotationModel, List[Tuple[float, float]]]] = []
        for ann in sm.annotations:
            if not include_auto and ann.producer != "manual":
                continue
            pts = _annotation_points(ann, seg)
            if pts is not None:
                raw.append((ann, pts))
        if not raw:
            skipped_empty += 1
            continue

        processed_img: Optional[Image.Image] = None
        affine: Affine = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        if effective_source == "preprocessed":
            if not sm.path or not os.path.isfile(sm.path):
                skipped_no_size += 1
                continue
            try:
                with Image.open(sm.path) as im:
                    processed_img, affine, _ = apply_preprocess_chain(im.convert("RGB"), ops)
                w, h = processed_img.size
            except Exception:  # noqa: BLE001
                skipped_no_size += 1
                continue
        else:
            w, h = _sample_size(sm)
            if w <= 0 or h <= 0:
                skipped_no_size += 1
                continue

        anns_out: List[Dict[str, Any]] = []
        for ann, pts in raw:
            mapped = [
                _clamp_point(apply_affine_point(affine, p), w, h) for p in pts
            ]
            x1, y1, x2, y2 = _bbox_of(mapped)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1e-6 or bh <= 1e-6:
                continue
            poly = mapped
            if seg and (len(poly) < 3 or _poly_area(poly) <= 1e-6):
                continue
            anns_out.append({
                "label": ann.label,
                "bbox": (x1, y1, bw, bh),
                "poly": poly if seg else None,
            })
            labels.add(ann.label)
        if not anns_out:
            skipped_empty += 1
            continue
        records.append({
            "sample": sm,
            "image": processed_img,
            "w": w,
            "h": h,
            "anns": anns_out,
        })

    return {
        "records": records,
        "classes": sorted(labels),
        "skipped_empty": skipped_empty,
        "skipped_no_size": skipped_no_size,
        "image_source": effective_source,
        "fallback_note": fallback_note,
        "ops": ops if effective_source == "preprocessed" else [],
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


def _write_yolo_meta(output_dir: str, classes: List[str], has_test: bool) -> None:
    names = "\n".join(f"  {i}: {lb}" for i, lb in enumerate(classes))
    lines = [
        "# AiLabeling YOLO 格式导出",
        f"path: {os.path.abspath(output_dir)}",
        "train: images/train",
        "val: images/val",
    ]
    if has_test:
        lines.append("test: images/test")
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
    seg: bool,
    copy_images: bool,
    image_source: str,
) -> Tuple[int, int, int]:
    img_dir = os.path.join(output_dir, "images", split)
    lbl_dir = os.path.join(output_dir, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    exported = 0
    total_shapes = 0
    copied = 0
    for rec in records:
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
            if seg:
                coords: List[str] = []
                for px, py in ann["poly"]:
                    coords.append(f"{max(0.0, min(1.0, px / w)):.6f}")
                    coords.append(f"{max(0.0, min(1.0, py / h)):.6f}")
                if len(coords) >= 6:
                    lines.append(f"{cls_id} " + " ".join(coords))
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
    return exported, total_shapes, copied


def _write_coco_split(
    output_dir: str,
    split: str,
    records: List[Dict[str, Any]],
    classes: List[str],
    cls_map: Dict[str, int],
    seg: bool,
    copy_images: bool,
    image_source: str,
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
) -> Dict[str, Any]:
    fmt = fmt if fmt in EXPORT_FORMATS else "yolo_det"
    out_dir = _resolve_output_dir(project, output_dir, fmt)

    images_root = os.path.join(out_dir, "images")
    labels_root = os.path.join(out_dir, "labels")
    ann_root = os.path.join(out_dir, "annotations")
    for d in (images_root, labels_root, ann_root):
        os.makedirs(d, exist_ok=True)
        _clear_contents(d)

    built = _build_records(project, fmt, include_auto, image_source)
    records = built["records"]
    classes = built["classes"]
    cls_map = {lb: i for i, lb in enumerate(classes)}
    seg = fmt.endswith("_seg")
    effective_source = built["image_source"]

    split_records = _split_records(records, val_ratio, test_ratio, seed)
    split_counts = {k: len(v) for k, v in split_records.items()}
    split_files: Dict[str, List[str]] = {}
    exported_images = 0
    total_shapes = 0
    copied_images = 0

    if fmt.startswith("yolo"):
        for split in ("train", "val", "test"):
            items = split_records.get(split, [])
            if split == "test" and not items:
                continue
            exp, shapes, copied = _write_yolo_split(
                out_dir, split, items, cls_map, seg, copy_images, effective_source
            )
            exported_images += exp
            total_shapes += shapes
            copied_images += copied
            split_files[split] = [r["file_name"] for r in items]
        _write_yolo_meta(out_dir, classes, bool(split_records.get("test")))
    else:
        for split in ("train", "val", "test"):
            items = split_records.get(split, [])
            if split == "test" and not items:
                continue
            exp, shapes, copied = _write_coco_split(
                out_dir, split, items, classes, cls_map, seg,
                copy_images, effective_source,
            )
            exported_images += exp
            total_shapes += shapes
            copied_images += copied
            split_files[split] = [r["file_name"] for r in items]

    manifest = {
        "name": os.path.basename(os.path.normpath(out_dir)),
        "task_type": fmt,
        "format": fmt,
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
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_project": project.name,
    }
    if fmt.startswith("yolo"):
        manifest["data_yaml"] = "data.yaml"
        manifest["classes_txt"] = "classes.txt"
    else:
        manifest["image_root"] = "images"
        manifest["annotations_dir"] = "annotations"
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    imported = int(exported_images)
    skipped_empty = built["skipped_empty"]
    skipped_no_size = built["skipped_no_size"]
    summary_parts = [
        f"输出目录：{out_dir}",
        f"格式：{fmt} · 图片源：{effective_source}",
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
    return {
        "output_dir": out_dir,
        "task_type": fmt,
        "format": fmt,
        "image_source": effective_source,
        "classes": classes,
        "exported_images": imported,
        "total_boxes": total_shapes,
        "copied_images": copied_images,
        "skipped_empty": skipped_empty,
        "skipped_no_size": skipped_no_size,
        "splits": split_counts,
        "summary": "\n".join(summary_parts),
    }
