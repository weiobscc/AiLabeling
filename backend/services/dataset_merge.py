"""数据集合并服务：把多份同类型的标准数据集合并为一个数据集。

支持格式：
    yolo_det / yolo_seg / yolo_obb / yolo_pose / yolo_cls
    coco_det / coco_seg
    paddleocr_det / paddleocr_rec

策略：
    - class_strategy: union（按类别名合并并重映射） / strict（类别必须完全一致）
    - conflict_policy: rename（自动重命名） / skip（跳过） / overwrite（覆盖）
    - split_policy: keep（保留源划分） / resplit（合并后重新划分，支持 YOLO/COCO）
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from backend.models import ProjectModel
from backend.services.project_service import resolve_project_root
from backend.services.task_status import TaskCancelled

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif")
SPLIT_NAMES = {"train", "val", "valid", "test"}
YOLO_DET_TASKS = ("yolo_det", "yolo_seg", "yolo_obb", "yolo_pose")
COCO_TASKS = ("coco_det", "coco_seg")
PADDLE_TASKS = ("paddleocr_det", "paddleocr_rec")
MERGEABLE_FORMATS = (
    *YOLO_DET_TASKS, "yolo_cls", *COCO_TASKS, *PADDLE_TASKS,
)


# ---------------------------------------------------------------------- #
# 通用辅助
# ---------------------------------------------------------------------- #
def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            return fh.read()
    except UnicodeDecodeError:
        with open(path, "r", encoding="gbk", errors="ignore") as fh:
            return fh.read()
    except OSError:
        return ""


def _iter_files(root: str, exts: Tuple[str, ...]) -> List[str]:
    found: List[str] = []
    for base, _dirs, files in os.walk(root):
        for name in sorted(files):
            if name.lower().endswith(exts):
                found.append(os.path.join(base, name))
    return found


def _read_json(path: str, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _manifest_of(source: str) -> Dict[str, Any]:
    data = _read_json(os.path.join(source, "manifest.json"), {})
    return data if isinstance(data, dict) else {}


def _normalize_split(name: Any) -> str:
    text = str(name or "").strip().lower()
    if text in ("valid", "validation"):
        return "val"
    if text in ("train", "val", "test"):
        return text
    return "train"


def _image_size(path: str) -> Tuple[int, int]:
    try:
        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:  # noqa: BLE001
        return 0, 0


def _clear_dir(path: str) -> None:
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


def _prepare_output_dir(out_dir: str, task_type: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name in ("images", "labels", "annotations", "configs",
                 "train", "val", "test"):
        p = os.path.join(out_dir, name)
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
    for name in ("data.yaml", "data.yml", "classes.txt", "label.txt",
                 "rec_gt.txt", "manifest.json", "merge_report.json",
                 "validation.json", "export_log.txt"):
        p = os.path.join(out_dir, name)
        if os.path.isfile(p):
            try:
                os.remove(p)
            except OSError:
                pass
    if task_type in YOLO_DET_TASKS:
        for split in ("train", "val"):
            os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
            os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)
    elif task_type in COCO_TASKS:
        os.makedirs(os.path.join(out_dir, "annotations"), exist_ok=True)
        for split in ("train", "val"):
            os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
    elif task_type == "paddleocr_det" or task_type == "paddleocr_rec":
        os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    elif task_type == "yolo_cls":
        for split in ("train", "val"):
            os.makedirs(os.path.join(out_dir, split), exist_ok=True)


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
            names = [p.strip().strip("'\"") for p in raw_list.split(",") if p.strip()]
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


def _yolo_kpt_count(source: str) -> int:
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
    return 0


def _read_manifest_classes(source: str, manifest: Dict[str, Any]) -> List[str]:
    raw = manifest.get("classes")
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    return []


def _yolo_classes(source: str, manifest: Dict[str, Any]) -> List[str]:
    classes = _read_manifest_classes(source, manifest)
    if classes:
        return classes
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
    return []


def _detect_format(source: str, manifest: Optional[Dict[str, Any]] = None) -> str:
    manifest = manifest if manifest is not None else _manifest_of(source)
    fmt = str(manifest.get("format") or manifest.get("task_type") or "").strip().lower()
    if fmt in MERGEABLE_FORMATS:
        return fmt
    if fmt in ("yolo", "paddleocr"):
        # manifest 使用系列名时继续通过文件特征判断
        pass
    if os.path.isfile(os.path.join(source, "label.txt")):
        return "paddleocr_det"
    if os.path.isfile(os.path.join(source, "rec_gt.txt")):
        return "paddleocr_rec"
    for jf in _iter_files(source, (".json",)):
        if os.path.basename(jf).lower() == "manifest.json":
            continue
        data = _read_json(jf, {})
        if isinstance(data, dict) and all(
            k in data for k in ("images", "annotations", "categories")
        ):
            seg = any(
                isinstance(a, dict) and a.get("segmentation")
                for a in data.get("annotations", [])
            )
            return "coco_seg" if seg else "coco_det"
    image_files = _iter_files(source, IMAGE_EXTS)
    rels = [os.path.relpath(p, source).replace("\\", "/") for p in image_files]
    has_split_dirs = any(
        rel.split("/")[0].lower() in SPLIT_NAMES and len(rel.split("/")) >= 3
        for rel in rels
    )
    if has_split_dirs and not os.path.isdir(os.path.join(source, "labels")):
        if not os.path.isfile(os.path.join(source, "classes.txt")):
            # 分类目录通常没有 labels/；检查子目录是否为类别目录
            parts = [r.split("/") for r in rels]
            if any(len(p) >= 3 and p[1] not in ("images", "labels") for p in parts):
                # 若没有 data.yaml 且标签目录不存在，优先分类
                if not any(
                    os.path.basename(os.path.dirname(f)).lower() == "labels"
                    for f in _iter_files(source, (".txt",))
                ):
                    return "yolo_cls"
    return "yolo_det"


def _validate_output_dir(
    out_dir: str, sources: List[str], project: ProjectModel
) -> str:
    out_abs = os.path.abspath(out_dir)
    root_abs = os.path.abspath(resolve_project_root(project, create=False))
    if out_abs == root_abs:
        raise ValueError("输出目录不能是项目根目录")
    if out_abs == os.path.abspath(os.sep):
        raise ValueError("输出目录不能是磁盘根目录")
    for src in sources:
        src_abs = os.path.abspath(src)
        if out_abs == src_abs or out_abs.startswith(src_abs + os.sep):
            raise ValueError(f"输出目录不能与输入数据集目录相同或位于其内部：{src}")
    return out_abs


def _merge_classes(
    class_lists: List[List[str]],
    strict: bool,
    fallback: Optional[List[str]] = None,
) -> List[str]:
    cleaned: List[List[str]] = [
        [str(x).strip() for x in (lst or []) if str(x).strip()]
        for lst in class_lists
    ]
    nonempty = [lst for lst in cleaned if lst]
    if not nonempty:
        return list(fallback or [])
    if strict:
        first = nonempty[0]
        for idx, lst in enumerate(cleaned[1:], start=2):
            if lst != first:
                raise ValueError(
                    f"类别不一致（严格模式）：数据集1={first}，数据集{idx}={lst}"
                )
        return list(first)
    merged: List[str] = []
    seen = set()
    for lst in cleaned:
        for name in lst:
            if name not in seen:
                seen.add(name)
                merged.append(name)
    return merged


def _assign_split(records: List[Dict[str, Any]], val_ratio: float, test_ratio: float, seed: int) -> None:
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

    def _score(rec: Dict[str, Any]) -> str:
        key = f"{seed}:{rec.get('source', '')}:{rec.get('rel', '')}"
        return hashlib.sha1(key.encode("utf-8")).hexdigest()

    ordered = sorted(records, key=_score)
    for i, rec in enumerate(ordered):
        if i < n_train:
            rec["split"] = "train"
        elif i < n_train + n_val:
            rec["split"] = "val"
        else:
            rec["split"] = "test"


def _write_yolo_meta(out_dir: str, classes: List[str], has_test: bool, task: str, kpt_count: int = 0) -> None:
    names = "\n".join(f"  {i}: {lb}" for i, lb in enumerate(classes))
    if task == "cls":
        lines = [
            "# AiLabeling 数据集合并",
            f"path: {os.path.abspath(out_dir)}",
            "train: train",
            "val: val",
        ]
        if has_test:
            lines.append("test: test")
    else:
        lines = [
            f"# AiLabeling 数据集合并（{task}）",
            f"path: {os.path.abspath(out_dir)}",
            "train: images/train",
            "val: images/val",
        ]
        if has_test:
            lines.append("test: images/test")
        if task == "pose" and kpt_count > 0:
            lines.append(f"kpt_shape: [{kpt_count}, 3]")
    lines += [f"nc: {len(classes)}", "names:", names, ""]
    with open(os.path.join(out_dir, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    with open(os.path.join(out_dir, "classes.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(classes) + ("\n" if classes else ""))


def _write_merge_manifest(
    out_dir: str,
    project: ProjectModel,
    task_type: str,
    classes: List[str],
    images: int,
    boxes: int,
    splits: Dict[str, int],
    sources: List[Dict[str, Any]],
    options: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {
        "name": os.path.basename(os.path.normpath(out_dir)),
        "task_type": task_type,
        "format": task_type,
        "classes": list(classes),
        "images": int(images),
        "boxes": int(boxes),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_project": project.name,
        "merged": True,
        "merged_sources": sources,
        "merge_options": options,
        "splits": {"counts": dict(splits)},
    }
    if task_type.startswith("yolo"):
        manifest["data_yaml"] = "data.yaml"
        manifest["classes_txt"] = "classes.txt"
    elif task_type.startswith("coco"):
        manifest["image_root"] = "images"
        manifest["annotations_dir"] = "annotations"
    elif task_type.startswith("paddleocr"):
        manifest["image_root"] = "images"
        manifest["label_file"] = "label.txt" if task_type.endswith("_det") else "rec_gt.txt"
    if extra:
        manifest.update(extra)
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    return manifest


def _emit(progress: Optional[Callable[[float, str, str], None]], pct: float, msg: str, log: str = "") -> None:
    if progress is None:
        return
    try:
        progress(max(0.0, min(1.0, float(pct))), msg, log)
    except TaskCancelled:
        raise
    except Exception:  # noqa: BLE001
        pass


def _check_cancel(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise TaskCancelled()


class _NameAllocator:
    """按策略分配输出文件名（同作用域内按 stem 去重）。"""

    def __init__(self, policy: str) -> None:
        self.policy = policy if policy in ("rename", "skip", "overwrite") else "rename"
        self.used: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _key(scope: str, stem: str) -> str:
        return f"{scope}|{str(stem).lower()}"

    def allocate(self, scope: str, stem: str) -> Tuple[Optional[str], bool, Optional[Dict[str, Any]]]:
        """返回 (输出 stem 或 None, 是否跳过, 被覆盖的旧条目)。"""
        stem = str(stem or "image")
        key = self._key(scope, stem)
        if key not in self.used:
            return stem, False, None
        if self.policy == "skip":
            return None, True, None
        if self.policy == "overwrite":
            return stem, False, self.used[key]
        idx = 1
        while self._key(scope, f"{stem}_{idx}") in self.used:
            idx += 1
        return f"{stem}_{idx}", False, None

    def register(self, scope: str, stem: str, info: Dict[str, Any]) -> None:
        self.used[self._key(scope, stem)] = info


# ---------------------------------------------------------------------- #
# YOLO det / seg / obb / pose
# ---------------------------------------------------------------------- #
def _label_index(source: str) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for p in _iter_files(source, (".txt",)):
        low = os.path.basename(p).lower()
        if low in ("classes.txt", "obj.names", "label.txt", "rec_gt.txt", "readme.txt"):
            continue
        if os.path.basename(os.path.dirname(p)).lower() in ("labels", "train", "val", "test", "valid"):
            stem = os.path.splitext(os.path.basename(p))[0]
            out.setdefault(stem, []).append(p)
    return out


def _find_yolo_label(source: str, rel: str, split: str, stem: str,
                     index: Dict[str, List[str]]) -> Optional[str]:
    parts = rel.replace("\\", "/").split("/")
    candidates: List[str] = []
    if "images" in parts:
        i = parts.index("images")
        p2 = list(parts)
        p2[i] = "labels"
        p2[-1] = f"{stem}.txt"
        candidates.append(os.path.join(source, *p2))
    candidates.extend([
        os.path.join(source, "labels", split, f"{stem}.txt"),
        os.path.join(source, "labels", f"{stem}.txt"),
        os.path.join(source, f"{stem}.txt"),
    ])
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    files = index.get(stem) or []
    if len(files) == 1:
        return files[0]
    for f in files:
        if os.path.basename(os.path.dirname(f)).lower() == split:
            return f
    return files[0] if files else None


def _read_yolo_records(
    source: str, task_type: str,
) -> Tuple[List[Dict[str, Any]], List[str], int, int]:
    manifest = _manifest_of(source)
    raw_classes = _yolo_classes(source, manifest)
    index = _label_index(source)
    records: List[Dict[str, Any]] = []
    missing_labels = 0
    for image in _iter_files(source, IMAGE_EXTS):
        rel = os.path.relpath(image, source).replace("\\", "/")
        parts = rel.split("/")
        split = "train"
        for i, part in enumerate(parts[:-1]):
            if part.lower() in SPLIT_NAMES:
                split = _normalize_split(part)
                break
        stem = os.path.splitext(os.path.basename(image))[0]
        lbl = _find_yolo_label(source, rel, split, stem, index)
        if lbl is None:
            missing_labels += 1
            continue
        lines_raw = _read_text(lbl).splitlines()
        names: List[str] = list(raw_classes)
        lines: List[List[str]] = []
        for raw in lines_raw:
            s = raw.strip()
            if not s:
                continue
            tokens = s.split()
            if len(tokens) < 2:
                continue
            try:
                old_id = int(float(tokens[0]))
            except ValueError:
                continue
            while len(names) <= old_id:
                names.append(f"class_{len(names)}")
            lines.append([names[old_id]] + tokens[1:])
        if not raw_classes:
            # 无 classes 文件时用解析出来的 class_N 补齐
            raw_classes = names
        records.append({
            "source": source,
            "image": image,
            "rel": rel,
            "split": split,
            "stem": stem,
            "ext": os.path.splitext(image)[1].lower() or ".png",
            "lines": lines,
        })
    # 同一数据集内可能不同 label 文件引用到未声明的类别，统一补全
    if not raw_classes:
        raw_classes = []
    all_names = list(raw_classes)
    for rec in records:
        for tokens in rec["lines"]:
            if tokens[0] not in all_names:
                all_names.append(tokens[0])
    return records, all_names, missing_labels, _yolo_kpt_count(source)


def _merge_yolo_family(
    project: ProjectModel,
    sources: List[str],
    out_dir: str,
    task_type: str,
    *,
    copy_images: bool,
    class_strategy: str,
    conflict_policy: str,
    split_policy: str,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    on_progress=None,
    cancel_event=None,
) -> Tuple[List[str], int, int, int, Dict[str, int], List[Dict[str, Any]], int]:
    task = {
        "yolo_det": "det", "yolo_seg": "seg",
        "yolo_obb": "obb", "yolo_pose": "pose",
    }.get(task_type, "det")
    all_records: List[Dict[str, Any]] = []
    source_classes: List[List[str]] = []
    source_reports: List[Dict[str, Any]] = []
    skipped_missing = 0
    kpt_count = 0
    total_src = max(1, len(sources))
    for si, src in enumerate(sources):
        _check_cancel(cancel_event)
        _emit(on_progress, 0.05 + 0.2 * si / total_src,
              f"读取数据集 {si + 1}/{len(sources)}", f"读取：{src}")
        recs, classes, missing, kpt = _read_yolo_records(src, task_type)
        kpt_count = max(kpt_count, kpt)
        source_classes.append(classes)
        all_records.extend(recs)
        skipped_missing += missing
        source_reports.append({
            "path": src, "task_type": task_type, "classes": classes,
            "images": len(recs), "boxes": sum(len(r["lines"]) for r in recs),
        })
    classes = _merge_classes(
        source_classes, class_strategy == "strict",
        fallback=_yolo_classes(sources[0], _manifest_of(sources[0])) or ["object"],
    )
    cls_map = {name: i for i, name in enumerate(classes)}
    if not all_records:
        raise ValueError("没有可合并的有效 YOLO 样本")
    if split_policy == "resplit":
        _assign_split(all_records, val_ratio, test_ratio, seed)
    else:
        for rec in all_records:
            rec["split"] = _normalize_split(rec.get("split"))
    # 先按策略分配输出名称，再写文件（overwrite 会替换旧条目）
    allocator = _NameAllocator(conflict_policy)
    entries: Dict[str, Dict[str, Any]] = {}
    skipped_conflict = 0
    for ri, rec in enumerate(all_records):
        _check_cancel(cancel_event)
        if ri % max(1, len(all_records) // 20) == 0:
            _emit(on_progress, 0.28 + 0.35 * ri / max(1, len(all_records)),
                  f"整理样本 {ri + 1}/{len(all_records)}", "")
        split = rec["split"]
        scope = split
        out_stem, skip, old = allocator.allocate(scope, rec["stem"])
        if skip or out_stem is None:
            skipped_conflict += 1
            continue
        key = f"{split}|{out_stem}"
        entries[key] = dict(rec, split=split, out_stem=out_stem)
        allocator.register(scope, out_stem, {"key": key})
    exported_images = 0
    total_boxes = 0
    copied_images = 0
    splits_count = {"train": 0, "val": 0, "test": 0}
    for idx, (key, rec) in enumerate(entries.items()):
        _check_cancel(cancel_event)
        if idx % max(1, len(entries) // 20) == 0:
            _emit(on_progress, 0.63 + 0.32 * idx / max(1, len(entries)),
                  f"写入合并数据集 {idx + 1}/{len(entries)}", "")
        split = rec["split"]
        out_stem = rec["out_stem"]
        ext = rec["ext"]
        img_dir = os.path.join(out_dir, "images", split)
        lbl_dir = os.path.join(out_dir, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        out_img = os.path.join(img_dir, f"{out_stem}{ext}")
        if copy_images and os.path.isfile(rec["image"]):
            try:
                shutil.copyfile(rec["image"], out_img)
                copied_images += 1
            except OSError:
                pass
        lines_out: List[str] = []
        for tokens in rec["lines"]:
            cls_name = tokens[0]
            if cls_name not in cls_map:
                # strict 下理论上不会出现；union 下补入类别
                cls_map[cls_name] = len(classes)
                classes.append(cls_name)
            cls_id = cls_map[cls_name]
            if len(tokens) >= 2:
                lines_out.append(f"{cls_id} " + " ".join(tokens[1:]))
        with open(os.path.join(lbl_dir, f"{out_stem}.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines_out) + ("\n" if lines_out else ""))
        exported_images += 1
        total_boxes += len(lines_out)
        splits_count[split] = splits_count.get(split, 0) + 1
    has_test = splits_count.get("test", 0) > 0
    _write_yolo_meta(out_dir, classes, has_test, task=task, kpt_count=kpt_count)
    return (
        classes, exported_images, total_boxes, copied_images, splits_count,
        source_reports, skipped_conflict + skipped_missing,
    )


# ---------------------------------------------------------------------- #
# YOLO cls
# ---------------------------------------------------------------------- #
def _merge_yolo_cls(
    project: ProjectModel,
    sources: List[str],
    out_dir: str,
    task_type: str,
    *,
    copy_images: bool,
    class_strategy: str,
    conflict_policy: str,
    split_policy: str,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    on_progress=None,
    cancel_event=None,
) -> Tuple[List[str], int, int, int, Dict[str, int], List[Dict[str, Any]], int]:
    all_records: List[Dict[str, Any]] = []
    source_classes: List[List[str]] = []
    source_reports: List[Dict[str, Any]] = []
    skipped = 0
    for si, src in enumerate(sources):
        _check_cancel(cancel_event)
        _emit(on_progress, 0.05 + 0.2 * si / max(1, len(sources)),
              f"读取分类数据集 {si + 1}/{len(sources)}", f"读取：{src}")
        manifest = _manifest_of(src)
        classes = _read_manifest_classes(src, manifest)
        dirs: List[str] = []
        recs: List[Dict[str, Any]] = []
        for image in _iter_files(src, IMAGE_EXTS):
            rel = os.path.relpath(image, src).replace("\\", "/")
            parts = rel.split("/")
            if len(parts) >= 3 and parts[0].lower() in SPLIT_NAMES:
                split = _normalize_split(parts[0])
                cls_name = parts[1]
            elif len(parts) >= 2:
                split = "train"
                cls_name = parts[-2]
            else:
                skipped += 1
                continue
            if cls_name.lower() in ("images", "labels"):
                skipped += 1
                continue
            if cls_name not in dirs:
                dirs.append(cls_name)
            stem = os.path.splitext(os.path.basename(image))[0]
            recs.append({
                "source": src, "image": image, "rel": rel, "split": split,
                "stem": stem, "class_name": cls_name,
                "ext": os.path.splitext(image)[1].lower() or ".png",
            })
        if not classes:
            classes = list(dirs)
        source_classes.append(classes)
        all_records.extend(recs)
        source_reports.append({
            "path": src, "task_type": task_type, "classes": classes,
            "images": len(recs), "boxes": len(recs),
        })
    classes = _merge_classes(
        source_classes, class_strategy == "strict",
        fallback=source_classes[0] if source_classes else ["class_a"],
    )
    # 合并可能出现的未声明类别
    if class_strategy != "strict":
        for rec in all_records:
            if rec["class_name"] not in classes:
                classes.append(rec["class_name"])
    if not all_records:
        raise ValueError("没有可合并的有效分类样本")
    if split_policy == "resplit":
        _assign_split(all_records, val_ratio, test_ratio, seed)
    else:
        for rec in all_records:
            rec["split"] = _normalize_split(rec.get("split"))
    allocator = _NameAllocator(conflict_policy)
    entries: Dict[str, Dict[str, Any]] = {}
    skipped_conflict = 0
    for ri, rec in enumerate(all_records):
        _check_cancel(cancel_event)
        scope = f"{rec['split']}|{rec['class_name']}"
        out_stem, skip, old = allocator.allocate(scope, rec["stem"])
        if skip or out_stem is None:
            skipped_conflict += 1
            continue
        key = f"{rec['split']}|{rec['class_name']}|{out_stem}"
        entries[key] = dict(rec, out_stem=out_stem)
        allocator.register(scope, out_stem, {"key": key})
    exported_images = 0
    copied_images = 0
    splits_count = {"train": 0, "val": 0, "test": 0}
    for idx, (key, rec) in enumerate(entries.items()):
        _check_cancel(cancel_event)
        if idx % max(1, len(entries) // 20) == 0:
            _emit(on_progress, 0.63 + 0.32 * idx / max(1, len(entries)),
                  f"写入分类数据集 {idx + 1}/{len(entries)}", "")
        split = rec["split"]
        cls_name = str(rec["class_name"]).replace("/", "_").replace("\\", "_")
        dest_dir = os.path.join(out_dir, split, cls_name)
        os.makedirs(dest_dir, exist_ok=True)
        out_img = os.path.join(dest_dir, f"{rec['out_stem']}{rec['ext']}")
        if copy_images and os.path.isfile(rec["image"]):
            try:
                shutil.copyfile(rec["image"], out_img)
                copied_images += 1
            except OSError:
                pass
        exported_images += 1
        splits_count[split] = splits_count.get(split, 0) + 1
    has_test = splits_count.get("test", 0) > 0
    _write_yolo_meta(out_dir, classes, has_test, task="cls")
    return (
        classes, exported_images, exported_images, copied_images, splits_count,
        source_reports, skipped + skipped_conflict,
    )


# ---------------------------------------------------------------------- #
# COCO
# ---------------------------------------------------------------------- #
def _merge_coco(
    project: ProjectModel,
    sources: List[str],
    out_dir: str,
    task_type: str,
    *,
    copy_images: bool,
    class_strategy: str,
    conflict_policy: str,
    split_policy: str,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    on_progress=None,
    cancel_event=None,
) -> Tuple[List[str], int, int, int, Dict[str, int], List[Dict[str, Any]], int]:
    seg = task_type == "coco_seg"
    all_records: List[Dict[str, Any]] = []
    source_classes: List[List[str]] = []
    source_reports: List[Dict[str, Any]] = []
    skipped = 0
    for si, src in enumerate(sources):
        _check_cancel(cancel_event)
        _emit(on_progress, 0.05 + 0.2 * si / max(1, len(sources)),
              f"读取 COCO 数据集 {si + 1}/{len(sources)}", f"读取：{src}")
        manifest = _manifest_of(src)
        classes = _read_manifest_classes(src, manifest)
        json_files = [
            f for f in _iter_files(src, (".json",))
            if os.path.basename(f).lower() != "manifest.json"
        ]
        loaded = False
        for jf in json_files:
            data = _read_json(jf, {})
            if not (isinstance(data, dict)
                    and all(k in data for k in ("images", "annotations", "categories"))):
                continue
            loaded = True
            base = os.path.basename(jf)
            split = "train"
            if base.startswith("instances_") and base.endswith(".json"):
                split = _normalize_split(base[len("instances_"):-len(".json")])
            cat_map = {
                c.get("id"): str(c.get("name") or "").strip()
                for c in data.get("categories", [])
                if isinstance(c, dict) and str(c.get("name") or "").strip()
            }
            cats_ordered: List[str] = []
            for c in data.get("categories", []):
                if not isinstance(c, dict):
                    continue
                name = str(c.get("name") or "").strip()
                if name and name not in cats_ordered:
                    cats_ordered.append(name)
            if not classes:
                classes = cats_ordered
            img_map: Dict[Any, str] = {}
            img_meta: Dict[Any, Dict[str, Any]] = {}
            for im in data.get("images", []):
                if not isinstance(im, dict):
                    continue
                fn = str(im.get("file_name") or "").replace("\\", "/")
                if not fn:
                    continue
                name = os.path.basename(fn)
                candidates = [
                    os.path.join(src, "images", fn),
                    os.path.join(src, "images", split, name),
                    os.path.join(src, fn),
                    os.path.join(src, "images", name),
                    os.path.join(src, split, name),
                ]
                resolved = next((c for c in candidates if os.path.isfile(c)), None)
                if resolved is None:
                    skipped += 1
                    continue
                img_map[im.get("id")] = resolved
                w = int(im.get("width") or 0)
                h = int(im.get("height") or 0)
                if w <= 0 or h <= 0:
                    w, h = _image_size(resolved)
                img_meta[im.get("id")] = {
                    "width": w, "height": h, "file_name": name,
                    "split": split,
                }
            anns_by_img: Dict[Any, List[Dict[str, Any]]] = {}
            for ann in data.get("annotations", []):
                if not isinstance(ann, dict):
                    continue
                iid = ann.get("image_id")
                if iid not in img_map:
                    continue
                cat_name = cat_map.get(ann.get("category_id"), "")
                if not cat_name:
                    continue
                extra = {
                    k: v for k, v in ann.items()
                    if k not in ("id", "image_id", "category_id")
                }
                anns_by_img.setdefault(iid, []).append({
                    "label": cat_name, "extra": extra,
                })
            for iid, image_path in img_map.items():
                anns = anns_by_img.get(iid) or []
                if not anns:
                    continue
                meta = img_meta.get(iid, {})
                rel = os.path.relpath(image_path, src).replace("\\", "/")
                stem = os.path.splitext(os.path.basename(image_path))[0]
                all_records.append({
                    "source": src, "image": image_path, "rel": rel,
                    "split": split, "stem": stem,
                    "ext": os.path.splitext(image_path)[1].lower() or ".png",
                    "width": int(meta.get("width") or 0),
                    "height": int(meta.get("height") or 0),
                    "anns": anns,
                })
        if not loaded:
            raise ValueError(f"未找到 COCO 标注 JSON：{src}")
        source_classes.append(classes)
        src_recs = [r for r in all_records if r["source"] == src]
        source_reports.append({
            "path": src, "task_type": task_type, "classes": classes,
            "images": len(src_recs),
            "boxes": sum(len(r["anns"]) for r in src_recs),
        })
    classes = _merge_classes(
        source_classes, class_strategy == "strict",
        fallback=source_classes[0] if source_classes else ["object"],
    )
    cls_map = {name: i + 1 for i, name in enumerate(classes)}
    if not all_records:
        raise ValueError("没有可合并的有效 COCO 样本")
    if split_policy == "resplit":
        _assign_split(all_records, val_ratio, test_ratio, seed)
    else:
        for rec in all_records:
            rec["split"] = _normalize_split(rec.get("split"))
    allocator = _NameAllocator(conflict_policy)
    entries: Dict[str, Dict[str, Any]] = {}
    skipped_conflict = 0
    for ri, rec in enumerate(all_records):
        _check_cancel(cancel_event)
        if ri % max(1, len(all_records) // 20) == 0:
            _emit(on_progress, 0.28 + 0.35 * ri / max(1, len(all_records)),
                  f"整理 COCO 样本 {ri + 1}/{len(all_records)}", "")
        split = rec["split"]
        out_stem, skip, old = allocator.allocate(split, rec["stem"])
        if skip or out_stem is None:
            skipped_conflict += 1
            continue
        key = f"{split}|{out_stem}"
        entries[key] = dict(rec, split=split, out_stem=out_stem)
        allocator.register(split, out_stem, {"key": key})
    exported_images = 0
    total_boxes = 0
    copied_images = 0
    splits_count = {"train": 0, "val": 0, "test": 0}
    per_split: Dict[str, Dict[str, Any]] = {
        "train": {"images": [], "annotations": []},
        "val": {"images": [], "annotations": []},
        "test": {"images": [], "annotations": []},
    }
    for idx, (key, rec) in enumerate(entries.items()):
        _check_cancel(cancel_event)
        if idx % max(1, len(entries) // 20) == 0:
            _emit(on_progress, 0.63 + 0.30 * idx / max(1, len(entries)),
                  f"写入 COCO 数据集 {idx + 1}/{len(entries)}", "")
        split = rec["split"]
        img_dir = os.path.join(out_dir, "images", split)
        os.makedirs(img_dir, exist_ok=True)
        out_name = f"{rec['out_stem']}{rec['ext']}"
        if copy_images and os.path.isfile(rec["image"]):
            try:
                shutil.copyfile(rec["image"], os.path.join(img_dir, out_name))
                copied_images += 1
            except OSError:
                pass
        bucket = per_split[split]
        img_id = len(bucket["images"]) + 1
        bucket["images"].append({
            "id": img_id,
            "file_name": f"{split}/{out_name}",
            "width": int(rec.get("width") or 0),
            "height": int(rec.get("height") or 0),
        })
        for ann in rec["anns"]:
            label = ann["label"]
            if label not in cls_map:
                cls_map[label] = len(classes) + 1
                classes.append(label)
            extra = dict(ann.get("extra") or {})
            extra.pop("id", None)
            extra.pop("image_id", None)
            extra.pop("category_id", None)
            item = {
                "id": len(bucket["annotations"]) + 1,
                "image_id": img_id,
                "category_id": cls_map[label],
            }
            item.update(extra)
            if not isinstance(item.get("bbox"), list):
                item["bbox"] = list(item.get("bbox") or [])
            if "area" not in item:
                try:
                    bw, bh = item["bbox"][2], item["bbox"][3]
                    item["area"] = round(max(1.0, float(bw) * float(bh)), 3)
                except Exception:  # noqa: BLE001
                    item["area"] = 1.0
            item.setdefault("iscrowd", 0)
            if "segmentation" not in item:
                item["segmentation"] = []
            if seg and not item.get("segmentation"):
                item["segmentation"] = []
            bucket["annotations"].append(item)
            total_boxes += 1
        exported_images += 1
        splits_count[split] = splits_count.get(split, 0) + 1
    ann_dir = os.path.join(out_dir, "annotations")
    os.makedirs(ann_dir, exist_ok=True)
    cats_json = [
        {"id": cls_map[lb], "name": lb, "supercategory": ""}
        for lb in classes
    ]
    for split in ("train", "val", "test"):
        if split == "test" and not per_split[split]["images"]:
            continue
        coco = {
            "info": {
                "description": "AiLabeling 数据集合并（COCO）",
                "version": "1.0",
                "date_created": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "licenses": [],
            "images": per_split[split]["images"],
            "annotations": per_split[split]["annotations"],
            "categories": cats_json,
        }
        with open(
            os.path.join(ann_dir, f"instances_{split}.json"),
            "w", encoding="utf-8",
        ) as fh:
            json.dump(coco, fh, ensure_ascii=False, indent=2)
    return (
        classes, exported_images, total_boxes, copied_images, splits_count,
        source_reports, skipped + skipped_conflict,
    )


# ---------------------------------------------------------------------- #
# PaddleOCR det / rec
# ---------------------------------------------------------------------- #
def _resolve_ocr_image(source: str, rel_path: str, images_by_name: Dict[str, str]) -> Optional[str]:
    rel = str(rel_path or "").replace("\\", "/").strip()
    candidates = [
        os.path.join(source, rel),
        os.path.join(source, "images", os.path.basename(rel)),
        os.path.join(source, os.path.basename(rel)),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    name = os.path.basename(rel).lower()
    return images_by_name.get(name)


def _merge_paddle(
    project: ProjectModel,
    sources: List[str],
    out_dir: str,
    task_type: str,
    *,
    copy_images: bool,
    class_strategy: str,
    conflict_policy: str,
    split_policy: str,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    on_progress=None,
    cancel_event=None,
) -> Tuple[List[str], int, int, int, Dict[str, int], List[Dict[str, Any]], int]:
    det = task_type == "paddleocr_det"
    all_records: List[Dict[str, Any]] = []
    source_classes: List[List[str]] = []
    source_reports: List[Dict[str, Any]] = []
    skipped = 0
    for si, src in enumerate(sources):
        _check_cancel(cancel_event)
        _emit(on_progress, 0.05 + 0.2 * si / max(1, len(sources)),
              f"读取 OCR 数据集 {si + 1}/{len(sources)}", f"读取：{src}")
        manifest = _manifest_of(src)
        classes = _read_manifest_classes(src, manifest) or ["text"]
        images_by_name = {
            os.path.basename(p).lower(): p
            for p in _iter_files(src, IMAGE_EXTS)
        }
        label_file = "label.txt" if det else "rec_gt.txt"
        label_path = os.path.join(src, label_file)
        if not os.path.isfile(label_path):
            raise ValueError(f"缺少 {label_file}：{src}")
        recs: List[Dict[str, Any]] = []
        for raw in _read_text(label_path).splitlines():
            line = raw.strip()
            if not line or "\t" not in line:
                continue
            rel_path, payload = line.split("\t", 1)
            img = _resolve_ocr_image(src, rel_path, images_by_name)
            if img is None:
                skipped += 1
                continue
            stem = os.path.splitext(os.path.basename(img))[0]
            ext = os.path.splitext(img)[1].lower() or ".png"
            boxes = 1
            if det:
                try:
                    items = json.loads(payload)
                    boxes = len(items) if isinstance(items, list) else 1
                except ValueError:
                    boxes = 1
            recs.append({
                "source": src, "image": img, "rel": rel_path,
                "stem": stem, "ext": ext,
                "payload": payload, "boxes": boxes,
            })
        all_records.extend(recs)
        source_classes.append(classes)
        source_reports.append({
            "path": src, "task_type": task_type, "classes": classes,
            "images": len(recs), "boxes": sum(r["boxes"] for r in recs),
        })
    classes = _merge_classes(
        source_classes, class_strategy == "strict", fallback=["text"],
    )
    if not all_records:
        raise ValueError("没有可合并的有效 OCR 样本")
    allocator = _NameAllocator(conflict_policy)
    entries: Dict[str, Dict[str, Any]] = {}
    skipped_conflict = 0
    for rec in all_records:
        _check_cancel(cancel_event)
        out_stem, skip, old = allocator.allocate("ocr", rec["stem"])
        if skip or out_stem is None:
            skipped_conflict += 1
            continue
        entries[out_stem] = dict(rec, out_stem=out_stem)
        allocator.register("ocr", out_stem, {"out_stem": out_stem})
    exported_images = 0
    total_boxes = 0
    copied_images = 0
    lines_out: List[str] = []
    for idx, (key, rec) in enumerate(entries.items()):
        _check_cancel(cancel_event)
        if idx % max(1, len(entries) // 20) == 0:
            _emit(on_progress, 0.4 + 0.5 * idx / max(1, len(entries)),
                  f"写入 OCR 数据集 {idx + 1}/{len(entries)}", "")
        out_name = f"{rec['out_stem']}{rec['ext']}"
        if copy_images and os.path.isfile(rec["image"]):
            try:
                shutil.copyfile(rec["image"], os.path.join(out_dir, "images", out_name))
                copied_images += 1
            except OSError:
                pass
        lines_out.append(f"images/{out_name}\t{rec['payload']}")
        exported_images += 1
        total_boxes += int(rec.get("boxes") or 0) if det else 1
    label_file = "label.txt" if det else "rec_gt.txt"
    with open(os.path.join(out_dir, label_file), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines_out) + ("\n" if lines_out else ""))
    return (
        classes, exported_images, total_boxes, copied_images,
        {"train": exported_images}, source_reports, skipped + skipped_conflict,
    )


# ---------------------------------------------------------------------- #
# 统一入口
# ---------------------------------------------------------------------- #
def merge_datasets(
    project: ProjectModel,
    dataset_paths: List[str],
    *,
    output_dir: str = "",
    copy_images: bool = True,
    class_strategy: str = "union",
    conflict_policy: str = "rename",
    split_policy: str = "keep",
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    seed: int = 42,
    on_progress: Optional[Callable[[float, str, str], None]] = None,
    cancel_event=None,
) -> Dict[str, Any]:
    raw_paths = [str(p or "").strip() for p in (dataset_paths or []) if str(p or "").strip()]
    paths: List[str] = []
    for p in raw_paths:
        abs_p = os.path.abspath(p)
        if abs_p not in paths:
            paths.append(abs_p)
    if not paths:
        raise ValueError("请至少添加一个数据集目录")
    for p in paths:
        if not os.path.isdir(p):
            raise ValueError(f"数据集目录不存在：{p}")

    class_strategy = str(class_strategy or "union").strip().lower()
    if class_strategy not in ("union", "strict"):
        raise ValueError(f"不支持的类别策略：{class_strategy}")
    conflict_policy = str(conflict_policy or "rename").strip().lower()
    if conflict_policy not in ("rename", "skip", "overwrite"):
        raise ValueError(f"不支持的重名处理策略：{conflict_policy}")
    split_policy = str(split_policy or "keep").strip().lower()
    if split_policy not in ("keep", "resplit"):
        raise ValueError(f"不支持的划分策略：{split_policy}")

    _check_cancel(cancel_event)
    _emit(on_progress, 0.01, "校验输入数据集", f"待合并数据集数量：{len(paths)}")
    formats: List[str] = []
    for p in paths:
        fmt = _detect_format(p, _manifest_of(p))
        if fmt not in MERGEABLE_FORMATS:
            raise ValueError(f"不支持的数据集格式：{fmt}（{p}）")
        formats.append(fmt)
    if len(set(formats)) != 1:
        detail = "，".join(
            f"{os.path.basename(p.strip(os.sep))}={fmt}"
            for p, fmt in zip(paths, formats)
        )
        raise ValueError(f"只能合并同类型数据集：{detail}")
    task_type = formats[0]

    root = resolve_project_root(project, create=True)
    raw_output = str(output_dir or "").strip()
    if raw_output:
        if os.path.isabs(raw_output):
            out_dir = os.path.abspath(raw_output)
        else:
            out_dir = os.path.abspath(os.path.join(root, raw_output))
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join(root, "datasets", f"merged_{task_type}_{stamp}")
        out_dir = base
        idx = 2
        while os.path.exists(out_dir):
            out_dir = f"{base}_{idx}"
            idx += 1
    out_dir = _validate_output_dir(out_dir, paths, project)
    _prepare_output_dir(out_dir, task_type)

    progress_cb = on_progress
    if task_type in YOLO_DET_TASKS:
        result = _merge_yolo_family(
            project, paths, out_dir, task_type,
            copy_images=copy_images, class_strategy=class_strategy,
            conflict_policy=conflict_policy, split_policy=split_policy,
            val_ratio=val_ratio, test_ratio=test_ratio, seed=seed,
            on_progress=progress_cb, cancel_event=cancel_event,
        )
    elif task_type == "yolo_cls":
        result = _merge_yolo_cls(
            project, paths, out_dir, task_type,
            copy_images=copy_images, class_strategy=class_strategy,
            conflict_policy=conflict_policy, split_policy=split_policy,
            val_ratio=val_ratio, test_ratio=test_ratio, seed=seed,
            on_progress=progress_cb, cancel_event=cancel_event,
        )
    elif task_type in COCO_TASKS:
        result = _merge_coco(
            project, paths, out_dir, task_type,
            copy_images=copy_images, class_strategy=class_strategy,
            conflict_policy=conflict_policy, split_policy=split_policy,
            val_ratio=val_ratio, test_ratio=test_ratio, seed=seed,
            on_progress=progress_cb, cancel_event=cancel_event,
        )
    else:
        result = _merge_paddle(
            project, paths, out_dir, task_type,
            copy_images=copy_images, class_strategy=class_strategy,
            conflict_policy=conflict_policy, split_policy=split_policy,
            val_ratio=val_ratio, test_ratio=test_ratio, seed=seed,
            on_progress=progress_cb, cancel_event=cancel_event,
        )
    classes, images, boxes, copied, splits, source_reports, skipped = result
    options = {
        "copy_images": bool(copy_images),
        "class_strategy": class_strategy,
        "conflict_policy": conflict_policy,
        "split_policy": split_policy,
        "val_ratio": float(val_ratio or 0.0),
        "test_ratio": float(test_ratio or 0.0),
        "seed": int(seed or 0),
    }
    _emit(on_progress, 0.97, "写入合并 manifest", f"输出目录：{out_dir}")
    manifest = _write_merge_manifest(
        out_dir, project, task_type, classes, images, boxes, splits,
        source_reports, options,
        extra={"skipped": int(skipped), "sources_count": len(paths)},
    )
    summary_lines = [
        f"输出目录：{out_dir}",
        f"格式：{task_type} · 合并 {len(paths)} 个数据集",
        f"图片：{images} 张 · 标注：{boxes} 条 · 复制图片：{copied} 张",
        f"类别({len(classes)})：{', '.join(classes) if classes else '（无）'}",
    ]
    if task_type in YOLO_DET_TASKS or task_type in COCO_TASKS or task_type == "yolo_cls":
        summary_lines.append(
            f"划分：train {splits.get('train', 0)} / "
            f"val {splits.get('val', 0)} / test {splits.get('test', 0)}"
        )
    if skipped:
        summary_lines.append(f"跳过样本：{skipped} 张")
    _emit(on_progress, 0.99, "数据集合并完成", f"输出目录：{out_dir}")
    return {
        "output_dir": out_dir,
        "task_type": task_type,
        "format": task_type,
        "classes": classes,
        "exported_images": int(images),
        "total_boxes": int(boxes),
        "copied_images": int(copied),
        "skipped": int(skipped),
        "splits": dict(splits),
        "sources": source_reports,
        "sources_count": len(paths),
        "merge_options": options,
        "manifest": manifest,
        "summary": "\n".join(summary_lines),
    }
