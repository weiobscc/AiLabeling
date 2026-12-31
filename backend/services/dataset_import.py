"""标准标注格式导入服务：Pascal VOC、YOLO(det/seg)、COCO(det/seg)、PaddleOCR。

导入会把图片加入项目样本池（已存在则复用），并按标签映射写入人工标注，
可用于导入已有数据集继续标注或通过再次导出做格式转换。
"""
from __future__ import annotations

import json
import os
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from sqlalchemy.orm import Session

from backend.models import (
    AnnotationModel,
    LabelModel,
    ProjectModel,
    SampleModel,
    new_ann_id,
)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif")


def _norm_key(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def _abs(path: str) -> str:
    return os.path.normpath(os.path.abspath(path))


def _iter_files(root: str, exts: Tuple[str, ...]) -> List[str]:
    found: List[str] = []
    for base, _dirs, files in os.walk(root):
        for fn in sorted(files):
            if fn.lower().endswith(exts):
                found.append(os.path.join(base, fn))
    return found


def _image_size(path: str) -> Tuple[int, int]:
    try:
        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:  # noqa: BLE001
        return 0, 0


def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(path, "r", encoding="gbk", errors="ignore") as f:
            return f.read()
    except OSError:
        return ""


def _resolve_image(source: str, ref: Optional[str], stem: str,
                   images_by_stem: Dict[str, List[str]],
                   images_by_name: Dict[str, str],
                   extra_candidates: Optional[List[str]] = None) -> Optional[str]:
    candidates: List[str] = []
    if extra_candidates:
        candidates.extend(extra_candidates)
    if ref:
        ref_norm = ref.replace("\\", "/")
        candidates.extend([
            os.path.join(source, ref_norm),
            os.path.join(source, "images", ref_norm),
            os.path.join(source, os.path.basename(ref_norm)),
            os.path.join(source, "images", os.path.basename(ref_norm)),
        ])
    if stem:
        candidates.extend(images_by_stem.get(stem, []))
    if ref:
        name = os.path.basename(ref.replace("\\", "/"))
        if name in images_by_name:
            candidates.append(images_by_name[name])
    seen = set()
    for cand in candidates:
        key = _norm_key(cand)
        if key in seen:
            continue
        seen.add(key)
        if os.path.isfile(cand):
            return _abs(cand)
    return None


def _add_ann(entry: Dict[str, Any], label: str, coords: List[Any],
             ann_type: str, text: str = "", meta: Optional[Dict[str, Any]] = None) -> None:
    if ann_type == "ocr_quad":
        label = "text"
    label = str(label or "").strip() or "object"
    entry["annotations"].append({
        "type": ann_type,
        "label": label,
        "coords": coords,
        "text": text or "",
        "meta": dict(meta or {}),
    })


def _ensure_entry(entries: Dict[str, Dict[str, Any]], image: str,
                  width: int = 0, height: int = 0) -> Dict[str, Any]:
    key = _norm_key(image)
    if key not in entries:
        w, h = width, height
        if w <= 0 or h <= 0:
            w, h = _image_size(image)
        entries[key] = {
            "image": _abs(image),
            "width": int(w or 0),
            "height": int(h or 0),
            "annotations": [],
        }
    return entries[key]


# ---------------------------------------------------------------------- #
# YOLO
# ---------------------------------------------------------------------- #
def _parse_yaml_names(text: str) -> List[str]:
    names: List[str] = []
    lines = text.splitlines()
    for idx, raw in enumerate(lines):
        line = raw.strip()
        if not line.startswith("names:"):
            continue
        rest = line[len("names:"):].strip()
        if rest.startswith("["):
            raw_list = rest.strip("[]")
            names = [
                p.strip().strip("'\"") for p in raw_list.split(",") if p.strip()
            ]
            break
        if rest and not rest.startswith("#"):
            names = [rest.strip("'\"")]
        for nxt in lines[idx + 1:]:
            s = nxt.strip()
            if not s:
                continue
            if not nxt.startswith((" ", "\t", "-")):
                break
            if s.startswith("-"):
                names.append(s[1:].strip().strip("'\""))
            elif ":" in s:
                key, val = s.split(":", 1)
                if key.strip().isdigit():
                    val = val.strip().strip("'\"")
                    while len(names) <= int(key.strip()):
                        names.append(f"class_{len(names)}")
                    names[int(key.strip())] = val
        break
    return [n for n in names if n]


def _yolo_class_names(source: str, txt_files: List[str]) -> List[str]:
    for name in ("classes.txt", "obj.names"):
        path = os.path.join(source, name)
        if os.path.isfile(path):
            lines = [ln.strip() for ln in _read_text(path).splitlines()]
            names = [ln for ln in lines if ln and not ln.startswith("#")]
            if names:
                return names
    for name in ("data.yaml", "data.yml"):
        path = os.path.join(source, name)
        if os.path.isfile(path):
            names = _parse_yaml_names(_read_text(path))
            if names:
                return names
    # 兼容 classes.txt 位于 labels 目录
    for tf in txt_files:
        parent = os.path.dirname(tf)
        if os.path.basename(parent).lower() == "labels":
            cand = os.path.join(os.path.dirname(parent), "classes.txt")
            if os.path.isfile(cand):
                names = [ln.strip() for ln in _read_text(cand).splitlines() if ln.strip()]
                if names:
                    return names
    return []


def _yolo_kpt_shape(source: str) -> Optional[int]:
    for name in ("data.yaml", "data.yml"):
        path = os.path.join(source, name)
        if not os.path.isfile(path):
            continue
        for line in _read_text(path).splitlines():
            s = line.strip()
            if not s.startswith("kpt_shape"):
                continue
            val = s.split(":", 1)[1] if ":" in s else ""
            parts = [p.strip() for p in val.strip().strip("[]").split(",") if p.strip()]
            if parts and parts[0].isdigit():
                return int(parts[0])
    return None


def _parse_yolo(source: str, warnings: List[str], task: str = "") -> Tuple[Dict[str, Dict[str, Any]], str]:
    images = _iter_files(source, IMAGE_EXTS)
    images_by_stem: Dict[str, List[str]] = {}
    images_by_name: Dict[str, str] = {}
    for p in images:
        stem = os.path.splitext(os.path.basename(p))[0]
        images_by_stem.setdefault(stem, []).append(p)
        images_by_name.setdefault(os.path.basename(p).lower(), p)

    all_txt = _iter_files(source, (".txt",))
    skip_names = {"classes.txt", "obj.names", "label.txt", "rec_gt.txt"}
    label_files = [
        tf for tf in all_txt
        if os.path.basename(tf).lower() not in skip_names
        and os.path.splitext(os.path.basename(tf))[0] in images_by_stem
        and not os.path.basename(tf).lower().startswith(("readme", "requirements"))
    ]
    if not label_files:
        raise ValueError("未找到 YOLO 标注文件（labels/*.txt）")

    names = _yolo_class_names(source, label_files)
    kpt_count = _yolo_kpt_shape(source)
    entries: Dict[str, Dict[str, Any]] = {}
    seg_found = False
    pose_found = False
    obb_found = False

    for tf in label_files:
        stem = os.path.splitext(os.path.basename(tf))[0]
        ref = None
        parent_name = os.path.basename(os.path.dirname(tf)).lower()
        if parent_name in ("train", "val", "test", "valid"):
            ext_guess = ".jpg"
            ref = f"{parent_name}/{stem}{ext_guess}"
        extra: List[str] = []
        label_parent = os.path.dirname(tf)
        # labels 与 images 平级或位于 split 下
        for img_base in ("images", "JPEGImages"):
            extra.append(os.path.join(os.path.dirname(label_parent), img_base, f"{stem}.jpg"))
            extra.append(os.path.join(os.path.dirname(label_parent), img_base, f"{stem}.png"))
            extra.append(os.path.join(source, img_base, parent_name, f"{stem}.jpg"))
            extra.append(os.path.join(source, img_base, parent_name, f"{stem}.png"))
        img = _resolve_image(source, ref, stem, images_by_stem, images_by_name, extra)
        if img is None:
            warnings.append(f"YOLO 标注无法匹配图片：{os.path.basename(tf)}")
            continue
        entry = _ensure_entry(entries, img)
        w, h = entry["width"], entry["height"]
        if w <= 0 or h <= 0:
            warnings.append(f"图片尺寸无效：{os.path.basename(img)}")
            continue
        for line_no, line in enumerate(_read_text(tf).splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            raw_cls = parts[0]
            if raw_cls.lstrip("-").isdigit():
                cls_idx = int(raw_cls)
                while cls_idx >= len(names):
                    names.append(f"class_{len(names)}")
                label = names[cls_idx]
            else:
                label = raw_cls
                if label not in names:
                    names.append(label)
            try:
                vals = [float(v) for v in parts[1:]]
            except ValueError:
                warnings.append(f"YOLO 数值无效：{os.path.basename(tf)} 第 {line_no} 行")
                continue
            is_pose = task == "pose" or (
                task == "" and kpt_count is not None
                and len(vals) == 4 + 3 * kpt_count
            )
            if is_pose and len(vals) >= 7:
                cx, cy, bw, bh = vals[:4]
                rest = vals[4:]
                triples = len(rest) // 3
                kpts: List[List[float]] = []
                visibility: List[int] = []
                for i in range(triples):
                    px, py, v = rest[i * 3], rest[i * 3 + 1], rest[i * 3 + 2]
                    if v > 0:
                        kpts.append([
                            round(max(0.0, min(1.0, px)) * w, 1),
                            round(max(0.0, min(1.0, py)) * h, 1),
                        ])
                        visibility.append(int(round(v)))
                x1 = max(0.0, min(1.0, cx - bw / 2.0)) * w
                x2 = max(0.0, min(1.0, cx + bw / 2.0)) * w
                y1 = max(0.0, min(1.0, cy - bh / 2.0)) * h
                y2 = max(0.0, min(1.0, cy + bh / 2.0)) * h
                meta: Dict[str, Any] = {
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "visibility": visibility,
                }
                if kpt_count:
                    meta["keypoints_total"] = int(kpt_count)
                if kpts:
                    _add_ann(entry, label, kpts, "keypoint", meta=meta)
                    pose_found = True
            elif task == "obb" and len(vals) >= 8:
                pts = []
                for i in range(0, 8, 2):
                    px = max(0.0, min(1.0, vals[i])) * w
                    py = max(0.0, min(1.0, vals[i + 1])) * h
                    pts.append([round(px, 1), round(py, 1)])
                _add_ann(entry, label, pts, "obb")
                obb_found = True
            elif len(vals) >= 6 and len(vals) % 2 == 0:
                pts = []
                for i in range(0, len(vals), 2):
                    px = max(0.0, min(1.0, vals[i])) * w
                    py = max(0.0, min(1.0, vals[i + 1])) * h
                    pts.append([round(px, 1), round(py, 1)])
                if len(pts) >= 3:
                    _add_ann(entry, label, pts, "poly")
                    seg_found = True
            elif len(vals) >= 4:
                cx, cy, bw, bh = vals[:4]
                x1 = max(0.0, min(1.0, cx - bw / 2.0)) * w
                x2 = max(0.0, min(1.0, cx + bw / 2.0)) * w
                y1 = max(0.0, min(1.0, cy - bh / 2.0)) * h
                y2 = max(0.0, min(1.0, cy + bh / 2.0)) * h
                if x2 > x1 and y2 > y1:
                    _add_ann(entry, label, [
                        round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)
                    ], "rect")
    if pose_found:
        return entries, "yolo_pose"
    if obb_found:
        return entries, "yolo_obb"
    return entries, ("yolo_seg" if seg_found else "yolo_det")


def _parse_yolo_cls(source: str, warnings: List[str]) -> Tuple[Dict[str, Dict[str, Any]], str]:
    """解析 YOLO 分类目录（train/val/<类别>/图片 或 <类别>/图片）。"""
    images = _iter_files(source, IMAGE_EXTS)
    entries: Dict[str, Dict[str, Any]] = {}
    split_names = {"train", "val", "test", "valid"}
    for img in images:
        rel = os.path.relpath(img, source).replace("\\", "/")
        parts = rel.split("/")
        if len(parts) < 2:
            warnings.append(f"分类图片缺少类别目录：{rel}")
            continue
        parent = parts[-2]
        if parent.lower() in split_names:
            if len(parts) < 3:
                warnings.append(f"分类图片缺少类别目录：{rel}")
                continue
            parent = parts[-3]
        entry = _ensure_entry(entries, img)
        _add_ann(entry, parent, [], "cls")
    if not entries:
        raise ValueError("未找到 YOLO 分类目录（应为 train/val/<类别>/图片）")
    return entries, "yolo_cls"


# ---------------------------------------------------------------------- #
# COCO
# ---------------------------------------------------------------------- #
def _parse_coco(source: str, warnings: List[str]) -> Tuple[Dict[str, Dict[str, Any]], str]:
    images = _iter_files(source, IMAGE_EXTS)
    images_by_stem: Dict[str, List[str]] = {}
    images_by_name: Dict[str, str] = {}
    for p in images:
        stem = os.path.splitext(os.path.basename(p))[0]
        images_by_stem.setdefault(stem, []).append(p)
        images_by_name.setdefault(os.path.basename(p).lower(), p)

    json_files = _iter_files(source, (".json",))
    entries: Dict[str, Dict[str, Any]] = {}
    seg_found = False
    loaded_any = False
    for jf in json_files:
        if os.path.basename(jf).lower() == "manifest.json":
            continue
        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(data, dict):
            continue
        if not all(k in data for k in ("images", "annotations", "categories")):
            continue
        loaded_any = True
        cat_map = {
            c.get("id"): str(c.get("name") or "").strip()
            for c in data.get("categories", []) if isinstance(c, dict)
        }
        img_map: Dict[Any, str] = {}
        for im in data.get("images", []):
            if not isinstance(im, dict):
                continue
            file_name = str(im.get("file_name") or "").replace("\\", "/")
            extra = [
                os.path.join(source, "images", file_name),
                os.path.join(source, file_name),
            ]
            if "/" in file_name:
                split, rest = file_name.split("/", 1)
                extra.append(os.path.join(source, "images", split, rest))
                extra.append(os.path.join(source, "images", rest))
            stem = os.path.splitext(os.path.basename(file_name))[0]
            resolved = _resolve_image(
                source, file_name, stem, images_by_stem, images_by_name, extra
            )
            if resolved is None:
                warnings.append(f"COCO 图片不存在：{file_name}")
                continue
            img_map[im.get("id")] = resolved
            _ensure_entry(
                entries, resolved,
                int(im.get("width") or 0), int(im.get("height") or 0),
            )
        for ann in data.get("annotations", []):
            if not isinstance(ann, dict):
                continue
            img = img_map.get(ann.get("image_id"))
            if img is None:
                continue
            label = cat_map.get(ann.get("category_id"), "")
            if not label:
                continue
            entry = _ensure_entry(entries, img)
            seg = ann.get("segmentation")
            poly_pts: List[List[float]] = []
            if isinstance(seg, list) and seg:
                first = seg[0]
                if isinstance(first, list) and len(first) >= 6:
                    for i in range(0, len(first) - 1, 2):
                        poly_pts.append([
                            round(float(first[i]), 1),
                            round(float(first[i + 1]), 1),
                        ])
            if len(poly_pts) >= 3:
                _add_ann(entry, label, poly_pts, "poly")
                seg_found = True
                continue
            bbox = ann.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                try:
                    x, y, bw, bh = [float(v) for v in bbox[:4]]
                except (TypeError, ValueError):
                    continue
                if bw > 0 and bh > 0:
                    _add_ann(entry, label, [
                        round(x, 1), round(y, 1), round(x + bw, 1), round(y + bh, 1)
                    ], "rect")
    if not loaded_any:
        raise ValueError("未找到 COCO 标注 JSON（需包含 images/annotations/categories）")
    return entries, ("coco_seg" if seg_found else "coco_det")


# ---------------------------------------------------------------------- #
# Pascal VOC
# ---------------------------------------------------------------------- #
def _parse_voc(source: str, warnings: List[str]) -> Tuple[Dict[str, Dict[str, Any]], str]:
    xml_files = _iter_files(source, (".xml",))
    images = _iter_files(source, IMAGE_EXTS)
    images_by_stem: Dict[str, List[str]] = {}
    images_by_name: Dict[str, str] = {}
    for p in images:
        stem = os.path.splitext(os.path.basename(p))[0]
        images_by_stem.setdefault(stem, []).append(p)
        images_by_name.setdefault(os.path.basename(p).lower(), p)
    entries: Dict[str, Dict[str, Any]] = {}
    parsed_any = False
    for xf in xml_files:
        try:
            root = ET.parse(xf).getroot()
        except Exception:  # noqa: BLE001
            continue
        if root.tag.lower() != "annotation":
            continue
        filename = (root.findtext("filename") or "").strip()
        stem = os.path.splitext(os.path.basename(filename))[0] if filename else os.path.splitext(os.path.basename(xf))[0]
        parent = os.path.dirname(xf)
        extra = [
            os.path.join(parent, filename),
            os.path.join(os.path.dirname(parent), "JPEGImages", filename),
            os.path.join(os.path.dirname(parent), "images", filename),
            os.path.join(source, "JPEGImages", filename),
            os.path.join(source, "images", filename),
            os.path.join(source, filename),
        ]
        img = _resolve_image(source, filename, stem, images_by_stem, images_by_name, extra)
        if img is None:
            warnings.append(f"VOC 标注无法匹配图片：{os.path.basename(xf)}")
            continue
        size = root.find("size")
        w = int(float(size.findtext("width") or 0)) if size is not None else 0
        h = int(float(size.findtext("height") or 0)) if size is not None else 0
        entry = _ensure_entry(entries, img, w, h)
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip()
            bnd = obj.find("bndbox")
            if not name or bnd is None:
                continue
            try:
                x1 = float(bnd.findtext("xmin") or 0)
                y1 = float(bnd.findtext("ymin") or 0)
                x2 = float(bnd.findtext("xmax") or 0)
                y2 = float(bnd.findtext("ymax") or 0)
            except ValueError:
                continue
            if x2 > x1 and y2 > y1:
                _add_ann(entry, name, [x1, y1, x2, y2], "rect")
        parsed_any = True
    if not parsed_any and not xml_files:
        raise ValueError("未找到 Pascal VOC XML 标注文件")
    return entries, "voc"


# ---------------------------------------------------------------------- #
# PaddleOCR
# ---------------------------------------------------------------------- #
def _parse_paddleocr(source: str, mode: str,
                     warnings: List[str]) -> Tuple[Dict[str, Dict[str, Any]], str]:
    images = _iter_files(source, IMAGE_EXTS)
    images_by_stem: Dict[str, List[str]] = {}
    images_by_name: Dict[str, str] = {}
    for p in images:
        stem = os.path.splitext(os.path.basename(p))[0]
        images_by_stem.setdefault(stem, []).append(p)
        images_by_name.setdefault(os.path.basename(p).lower(), p)

    entries: Dict[str, Dict[str, Any]] = {}
    if mode == "det":
        files = []
        for cand in ("label.txt",):
            p = os.path.join(source, cand)
            if os.path.isfile(p):
                files.append(p)
        if not files:
            files = [
                f for f in _iter_files(source, (".txt",))
                if os.path.basename(f).lower() == "label.txt"
            ]
        if not files:
            raise ValueError("未找到 PaddleOCR 检测标注文件 label.txt")
        for lf in files:
            for line in _read_text(lf).splitlines():
                line = line.strip()
                if not line or "\t" not in line:
                    continue
                rel_path, payload = line.split("\t", 1)
                stem = os.path.splitext(os.path.basename(rel_path))[0]
                img = _resolve_image(source, rel_path, stem, images_by_stem, images_by_name)
                if img is None:
                    warnings.append(f"OCR 标注图片不存在：{rel_path}")
                    continue
                try:
                    items = json.loads(payload)
                except Exception:  # noqa: BLE001
                    warnings.append(f"OCR 标注 JSON 无效：{rel_path}")
                    continue
                if not isinstance(items, list):
                    items = [items]
                entry = _ensure_entry(entries, img)
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    pts = []
                    for p in item.get("points") or []:
                        if isinstance(p, (list, tuple)) and len(p) >= 2:
                            pts.append([round(float(p[0]), 1), round(float(p[1]), 1)])
                    if len(pts) < 3:
                        continue
                    meta: Dict[str, Any] = {}
                    if item.get("difficult") or item.get("ignore"):
                        meta["difficult"] = True
                    _add_ann(entry, "text", pts, "ocr_quad",
                             str(item.get("transcription") or ""), meta=meta)
        return entries, "paddleocr_det"

    files = []
    p = os.path.join(source, "rec_gt.txt")
    if os.path.isfile(p):
        files.append(p)
    if not files:
        files = [
            f for f in _iter_files(source, (".txt",))
            if os.path.basename(f).lower() == "rec_gt.txt"
        ]
    if not files:
        raise ValueError("未找到 PaddleOCR 识别标注文件 rec_gt.txt")
    for lf in files:
        for line in _read_text(lf).splitlines():
            line = line.strip()
            if not line or "\t" not in line:
                continue
            cols = line.split("\t")
            rel_path = cols[0]
            text = cols[1] if len(cols) > 1 else ""
            meta: Dict[str, Any] = {}
            if len(cols) > 2 and cols[2].strip().lower() in (
                "1", "true", "yes", "difficult", "ignore",
            ):
                meta["difficult"] = True
            stem = os.path.splitext(os.path.basename(rel_path))[0]
            img = _resolve_image(source, rel_path, stem, images_by_stem, images_by_name)
            if img is None:
                warnings.append(f"OCR 识别图片不存在：{rel_path}")
                continue
            entry = _ensure_entry(entries, img)
            w, h = entry["width"], entry["height"]
            if w > 0 and h > 0:
                pts = [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]]
                _add_ann(entry, "text", pts, "ocr_quad", text, meta=meta)
    return entries, "paddleocr_rec"


# ---------------------------------------------------------------------- #
# 统一入口
# ---------------------------------------------------------------------- #
def _manifest_format(source: str) -> str:
    path = os.path.join(source, "manifest.json")
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return str(data.get("format") or data.get("task_type") or "").lower()
    except Exception:  # noqa: BLE001
        return ""
    return ""


def _detect_format(source: str) -> str:
    if os.path.isfile(os.path.join(source, "label.txt")):
        return "paddleocr"
    if os.path.isfile(os.path.join(source, "rec_gt.txt")):
        return "paddleocr_rec"
    xmls = _iter_files(source, (".xml",))
    if xmls:
        # 粗略判断 VOC：存在 annotation 根节点
        for xf in xmls[:5]:
            try:
                if ET.parse(xf).getroot().tag.lower() == "annotation":
                    return "voc"
            except Exception:  # noqa: BLE001
                continue
    jsons = _iter_files(source, (".json",))
    for jf in jsons[:10]:
        if os.path.basename(jf).lower() == "manifest.json":
            continue
        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and all(
                k in data for k in ("images", "annotations", "categories")
            ):
                return "coco"
        except Exception:  # noqa: BLE001
            continue
    if _yolo_kpt_shape(source) is not None:
        if os.path.exists(os.path.join(source, "data.yaml")) or os.path.exists(
            os.path.join(source, "data.yml")
        ):
            return "yolo_pose"
    has_yolo_labels = any(
        os.path.basename(os.path.dirname(f)).lower() == "labels"
        or os.path.exists(os.path.join(source, "classes.txt"))
        or os.path.exists(os.path.join(source, "data.yaml"))
        for f in _iter_files(source, (".txt",))
    )
    if has_yolo_labels or os.path.exists(os.path.join(source, "data.yaml")):
        return "yolo"
    images = _iter_files(source, IMAGE_EXTS)
    if any("/" in os.path.relpath(p, source).replace("\\", "/") for p in images):
        return "yolo_cls"
    return "auto"


def parse_dataset(source_path: str, fmt: str = "auto") -> Tuple[List[Dict[str, Any]], str, List[str]]:
    source = _abs(source_path)
    if not os.path.isdir(source):
        raise ValueError(f"导入目录不存在：{source_path}")
    warnings: List[str] = []
    fmt = (fmt or "auto").lower()
    known_yolo = ("yolo", "yolo_det", "yolo_seg", "yolo_obb", "yolo_pose", "yolo_cls")
    if fmt in ("auto", "") and _manifest_format(source) in known_yolo:
        fmt = _manifest_format(source)
    if fmt in ("auto", "", "yolo", "coco", "voc", "paddleocr"):
        family = _detect_format(source) if fmt in ("auto", "") else fmt
        if family == "auto":
            raise ValueError("无法识别数据集格式（支持 YOLO / COCO / Pascal VOC / PaddleOCR）")
        fmt = family
    if fmt in ("yolo", "yolo_det", "yolo_seg", "yolo_obb", "yolo_pose"):
        task = {
            "yolo_seg": "seg", "yolo_obb": "obb", "yolo_pose": "pose",
        }.get(fmt, "")
        entries, real_fmt = _parse_yolo(source, warnings, task)
    elif fmt == "yolo_cls":
        entries, real_fmt = _parse_yolo_cls(source, warnings)
    elif fmt in ("coco", "coco_det", "coco_seg"):
        entries, real_fmt = _parse_coco(source, warnings)
    elif fmt in ("voc", "pascal_voc"):
        entries, real_fmt = _parse_voc(source, warnings)
    elif fmt in ("paddleocr", "paddleocr_det"):
        entries, real_fmt = _parse_paddleocr(source, "det", warnings)
    elif fmt == "paddleocr_rec":
        entries, real_fmt = _parse_paddleocr(source, "rec", warnings)
    else:
        raise ValueError(f"不支持的导入格式：{fmt}")
    return list(entries.values()), real_fmt, warnings


def _coords_signature(ann_type: str, label: str, coords: List[Any], text: str) -> str:
    def _round(v):
        if isinstance(v, (list, tuple)):
            return [_round(x) for x in v]
        try:
            return round(float(v), 3)
        except (TypeError, ValueError):
            return v
    return json.dumps(
        [ann_type, label, _round(coords), text or ""],
        ensure_ascii=False, sort_keys=True,
    )


def import_dataset(
    db: Session,
    project: ProjectModel,
    source_path: str,
    fmt: str = "auto",
    label_map: Optional[Dict[str, str]] = None,
    replace_existing: bool = False,
    producer: str = "manual",
    annotation_set_id: str = "default",
) -> Dict[str, Any]:
    ann_set = str(annotation_set_id or "default").strip() or "default"
    entries, real_fmt, warnings = parse_dataset(source_path, fmt)
    label_map = dict(label_map or {})
    warnings = list(warnings)

    existing_samples = {
        _norm_key(s.path): s
        for s in db.query(SampleModel).filter(SampleModel.project_id == project.id).all()
    }
    existing_labels = {lb.name for lb in project.labels if lb.name}
    new_labels: set = set()

    samples_created = 0
    samples_matched = 0
    annotations_imported = 0
    annotations_skipped = 0

    for entry in entries:
        img_path = _abs(entry["image"])
        if not os.path.isfile(img_path):
            warnings.append(f"图片不存在，已跳过：{img_path}")
            continue
        key = _norm_key(img_path)
        sample = existing_samples.get(key)
        if sample is None:
            sample = SampleModel(
                sample_id=img_path,
                path=img_path,
                width=int(entry.get("width") or 0),
                height=int(entry.get("height") or 0),
                project_id=project.id,
                status="pending",
            )
            db.add(sample)
            db.flush()
            existing_samples[key] = sample
            samples_created += 1
        else:
            samples_matched += 1
            if (not sample.width or not sample.height) and entry.get("width"):
                sample.width = int(entry["width"])
                sample.height = int(entry["height"])

        existing_anns = db.query(AnnotationModel).filter(
            AnnotationModel.sample_id == sample.id,
            AnnotationModel.annotation_set_id == ann_set,
        ).all()
        if replace_existing and existing_anns:
            db.query(AnnotationModel).filter(
                AnnotationModel.sample_id == sample.id,
                AnnotationModel.annotation_set_id == ann_set,
            ).delete(synchronize_session=False)
            db.flush()
            existing_anns = []
        signatures = {
            _coords_signature(a.type, a.label,
                              json.loads(a.coords_json) if a.coords_json else [],
                              a.text or "")
            for a in existing_anns
        }
        sample_imported = 0
        for raw in entry.get("annotations", []):
            ann_type = raw.get("type") or "rect"
            label = str(label_map.get(raw.get("label", ""), raw.get("label", ""))).strip() or "object"
            if ann_type == "ocr_quad":
                label = "text"
            coords = raw.get("coords") or []
            text = str(raw.get("text") or "")
            meta = dict(raw.get("meta") or {})
            sig = _coords_signature(ann_type, label, coords, text)
            if sig in signatures:
                annotations_skipped += 1
                continue
            signatures.add(sig)
            ann = AnnotationModel(
                ann_id=new_ann_id(),
                type=ann_type,
                label=label,
                coords_json=json.dumps(coords, ensure_ascii=False),
                text=text,
                producer=producer,
                locked=False,
                meta_json=json.dumps(meta, ensure_ascii=False),
                annotation_set_id=ann_set,
                sample_id=sample.id,
            )
            db.add(ann)
            annotations_imported += 1
            sample_imported += 1
            if (ann_type != "ocr_quad" and label not in existing_labels
                    and label not in new_labels):
                new_labels.add(label)
                db.add(LabelModel(name=label, project_id=project.id))
        if sample_imported and producer == "manual":
            if sample.status == "pending":
                sample.status = "labeled"

    project.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    db.commit()
    return {
        "format": real_fmt,
        "samples_created": samples_created,
        "samples_matched": samples_matched,
        "annotations_imported": annotations_imported,
        "annotations_skipped": annotations_skipped,
        "labels_created": len(new_labels),
        "warnings": warnings[:50],
        "summary": (
            f"导入完成（{real_fmt}）：新增样本 {samples_created} · 复用样本 {samples_matched} · "
            f"导入标注 {annotations_imported} · 跳过重复 {annotations_skipped} · "
            f"新增标签 {len(new_labels)}"
            + (f" · 警告 {len(warnings)} 条" if warnings else "")
        ),
    }
