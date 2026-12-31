"""项目文件夹快照与导入 —— 使项目目录可整体压缩/拷贝到另一台电脑继续标注。

项目目录内自动维护便携数据：
- ``project.json``：项目元数据、流程、标签、标注集与样本清单
- ``annotations/sample_<id>.json``：每个样本的标注列表（增量更新）
- ``images/``：样本图片的便携副本（原图不在项目目录内时自动复制）
"""
from __future__ import annotations

import itertools
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlalchemy import event
from sqlalchemy.orm import Session

from backend.database import SessionLocal
from backend.models import (
    AnnotationModel,
    AnnotationSetModel,
    LabelModel,
    ProjectModel,
    SampleModel,
    new_ann_id,
)
from backend.services.pipeline_service import (
    EMPTY_PIPELINE,
    normalize_pipeline,
    pipeline_annotation_sets,
)
from backend.services.project_service import (
    default_project_root,
    ensure_project_dirs,
)

SNAPSHOT_FORMAT = "ailabeling_project"
SNAPSHOT_SCHEMA = 1
SNAPSHOT_FILE = "project.json"

_SNAPSHOT_LOCK = threading.RLock()
_HOOKS_INSTALLED = False
_SKIP_WALK_DIRS = {"images", "derived", "datasets", "runs", "models", "annotations"}


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _load_json(text: Any, default: Any) -> Any:
    if isinstance(text, (dict, list)):
        return text
    if not text:
        return default
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return default


def _atomic_write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    os.replace(tmp, path)


def _is_within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath(
            [os.path.abspath(path), os.path.abspath(root)]
        ) == os.path.abspath(root)
    except ValueError:
        return False


def _copy_if_needed(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        need_copy = not os.path.isfile(dst)
        if not need_copy:
            need_copy = (
                os.path.getsize(src) != os.path.getsize(dst)
                or os.path.getmtime(src) > os.path.getmtime(dst)
            )
        if need_copy:
            shutil.copy2(src, dst)
    except OSError:
        pass


def _portable_image_path(
    root_dir: str, sample: SampleModel, preferred_rel: str = ""
) -> str:
    src = os.path.abspath(sample.path) if sample.path else ""
    if not src or not os.path.isfile(src):
        return ""
    if _is_within(src, root_dir):
        return os.path.relpath(src, root_dir).replace(os.sep, "/")
    if preferred_rel:
        pref_abs = os.path.abspath(
            os.path.join(root_dir, preferred_rel.replace("/", os.sep))
        )
        if _is_within(pref_abs, root_dir):
            _copy_if_needed(src, pref_abs)
            return preferred_rel.replace("\\", "/")
    base = os.path.basename(src)
    stem, ext = os.path.splitext(base)
    img_dir = os.path.join(root_dir, "images")
    dst = os.path.join(img_dir, base)
    if not os.path.isfile(dst):
        _copy_if_needed(src, dst)
        if os.path.isfile(dst):
            return f"images/{base}"
    filename = f"{stem}__s{sample.id}{ext}"
    dst = os.path.join(img_dir, filename)
    _copy_if_needed(src, dst)
    return f"images/{filename}"


def _annotation_to_dict(a: AnnotationModel) -> Dict[str, Any]:
    return {
        "ann_id": a.ann_id,
        "type": a.type,
        "label": a.label,
        "coords": _load_json(a.coords_json, []),
        "text": a.text or "",
        "producer": a.producer,
        "confidence": a.confidence,
        "locked": bool(a.locked),
        "meta": _load_json(a.meta_json, {}),
        "annotation_set_id": a.annotation_set_id or "default",
        "source_node_id": a.source_node_id or "",
    }


def _write_sample_sidecar(db: Session, project: ProjectModel, root: str, sample_id: int) -> None:
    sample = db.get(SampleModel, sample_id)
    if sample is None or sample.project_id != project.id:
        return
    anns = (
        db.query(AnnotationModel)
        .filter(AnnotationModel.sample_id == sample_id)
        .order_by(AnnotationModel.id)
        .all()
    )
    payload = {
        "sample_key": str(sample_id),
        "annotations": [_annotation_to_dict(a) for a in anns],
    }
    rel = os.path.join("annotations", f"sample_{sample_id}.json")
    _atomic_write_json(os.path.join(root, rel), payload)


def sync_project_snapshot(
    db: Session,
    project: ProjectModel,
    sample_ids: Optional[Set[int]] = None,
    force_manifest: bool = False,
) -> None:
    """写入/更新项目目录内的便携快照（project.json + 标注侧车 + 图片副本）。"""
    if project is None:
        return
    with _SNAPSHOT_LOCK:
        root = os.path.abspath(
            project.root_dir or default_project_root(project.name)
        )
        ensure_project_dirs(root)
        manifest_path = os.path.join(root, SNAPSHOT_FILE)
        need_manifest = force_manifest or not os.path.isfile(manifest_path)
        if need_manifest:
            old_paths: Dict[str, str] = {}
            if os.path.isfile(manifest_path):
                try:
                    with open(manifest_path, "r", encoding="utf-8-sig") as fh:
                        old_manifest = json.load(fh)
                    if isinstance(old_manifest, dict):
                        for item in old_manifest.get("samples") or []:
                            if isinstance(item, dict) and item.get("key"):
                                old_paths[str(item["key"])] = str(item.get("path") or "")
                except (OSError, ValueError):
                    old_paths = {}
            samples = list(project.samples or [])
            samples.sort(key=lambda s: (s.path or "", s.id or 0))
            entries: List[Dict[str, Any]] = []
            for s in samples:
                rel = _portable_image_path(
                    root, s, preferred_rel=old_paths.get(str(s.id), "")
                )
                entries.append({
                    "key": str(s.id),
                    "path": rel,
                    "original_path": s.path or "",
                    "width": int(s.width or 0),
                    "height": int(s.height or 0),
                    "parent_id": s.parent_id or "",
                    "status": s.status or "pending",
                    "meta": _load_json(s.meta_json, {}),
                    "annotations_file": f"annotations/sample_{s.id}.json",
                })
            set_rows = []
            for row in (
                db.query(AnnotationSetModel)
                .filter(AnnotationSetModel.project_id == project.id)
                .order_by(AnnotationSetModel.created_at, AnnotationSetModel.id)
                .all()
            ):
                set_rows.append({
                    "id": row.id,
                    "name": row.name or row.id,
                    "labels": _load_json(row.labels_json, []) or [],
                    "created_at": row.created_at or "",
                    "updated_at": row.updated_at or "",
                })
            labels = [
                lb.name
                for lb in sorted(project.labels or [], key=lambda x: x.id or 0)
                if lb.name
            ]
            manifest = {
                "format": SNAPSHOT_FORMAT,
                "schema_version": SNAPSHOT_SCHEMA,
                "exported_at": _now(),
                "project": {
                    "name": project.name,
                    "task_type": project.task_type or "yolo_detect",
                    "pipeline": _load_json(project.pipeline_json, EMPTY_PIPELINE) or EMPTY_PIPELINE,
                    "settings": _load_json(project.settings_json, {}) or {},
                    "source_folder": project.source_folder or "",
                    "original_root": root,
                },
                "labels": labels,
                "annotation_sets": set_rows,
                "samples": entries,
            }
            _atomic_write_json(manifest_path, manifest)
            valid_sidecars = {f"sample_{s.id}.json" for s in samples}
            ann_dir = os.path.join(root, "annotations")
            try:
                for fn in os.listdir(ann_dir):
                    if (
                        fn.startswith("sample_")
                        and fn.endswith(".json")
                        and fn not in valid_sidecars
                    ):
                        try:
                            os.remove(os.path.join(ann_dir, fn))
                        except OSError:
                            pass
            except OSError:
                pass
            write_ids = {int(s.id) for s in samples if s.id is not None}
        else:
            write_ids = {int(sid) for sid in (sample_ids or set()) if sid}
        for sid in write_ids:
            _write_sample_sidecar(db, project, root, sid)


def _collect_snapshot_changes(session: Session, *_args) -> None:
    if session.info.get("_snapshot_writer_session"):
        return
    info = session.info
    manifest_dirty = bool(info.get("_snap_manifest_dirty", False))
    project_ids: Set[int] = info.setdefault("_snap_project_ids", set())
    project_names: Set[str] = info.setdefault("_snap_project_names", set())
    sample_ids: Set[int] = info.setdefault("_snap_sample_ids", set())
    objects = itertools.chain(session.new, session.dirty, session.deleted)
    for obj in objects:
        if isinstance(obj, ProjectModel):
            if obj in session.deleted:
                continue
            manifest_dirty = True
            if obj.id:
                project_ids.add(int(obj.id))
            elif obj.name:
                project_names.add(str(obj.name))
        elif isinstance(obj, (LabelModel, AnnotationSetModel)):
            manifest_dirty = True
            if obj.project_id:
                project_ids.add(int(obj.project_id))
        elif isinstance(obj, SampleModel):
            manifest_dirty = True
            if obj.project_id:
                project_ids.add(int(obj.project_id))
        elif isinstance(obj, AnnotationModel):
            if obj.sample_id:
                sample_ids.add(int(obj.sample_id))
    info["_snap_manifest_dirty"] = manifest_dirty
    info["_snap_project_ids"] = project_ids
    info["_snap_project_names"] = project_names
    info["_snap_sample_ids"] = sample_ids


def _flush_pending_snapshots(session: Session, *_args) -> None:
    if session.info.get("_snapshot_writer_session"):
        return
    info = session.info
    manifest_dirty = bool(info.pop("_snap_manifest_dirty", False))
    project_ids = info.pop("_snap_project_ids", set()) or set()
    project_names = info.pop("_snap_project_names", set()) or set()
    sample_ids = info.pop("_snap_sample_ids", set()) or set()
    if not (manifest_dirty or project_ids or project_names or sample_ids):
        return
    try:
        with SessionLocal() as db:
            db.info["_snapshot_writer_session"] = True
            targets: Dict[int, Set[int]] = {
                int(pid): set() for pid in project_ids
            }
            for nm in project_names:
                row = db.query(ProjectModel).filter(ProjectModel.name == nm).first()
                if row is not None:
                    targets.setdefault(int(row.id), set())
            if sample_ids:
                rows = (
                    db.query(SampleModel.id, SampleModel.project_id)
                    .filter(SampleModel.id.in_(sample_ids))
                    .all()
                )
                for sid, pid in rows:
                    targets.setdefault(int(pid), set()).add(int(sid))
            for pid, sids in targets.items():
                project = db.get(ProjectModel, pid)
                if project is None:
                    continue
                sync_project_snapshot(
                    db,
                    project,
                    sample_ids=sids,
                    force_manifest=manifest_dirty,
                )
            db.rollback()
    except Exception:  # noqa: BLE001 - 快照同步失败不影响主流程
        pass


def _discard_pending_snapshots(session: Session, *_args) -> None:
    info = session.info
    if info.get("_snapshot_writer_session"):
        return
    info.pop("_snap_manifest_dirty", None)
    info.pop("_snap_project_ids", None)
    info.pop("_snap_project_names", None)
    info.pop("_snap_sample_ids", None)


def register_project_snapshot_listeners() -> None:
    """注册全局 Session 监听器，项目数据提交后自动同步便携快照。"""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    event.listen(Session, "before_flush", _collect_snapshot_changes)
    event.listen(Session, "after_commit", _flush_pending_snapshots)
    event.listen(Session, "after_rollback", _discard_pending_snapshots)
    _HOOKS_INSTALLED = True


# ---------------------------------------------------------------------- #
# 项目导入
# ---------------------------------------------------------------------- #
def _sanitize_project_name(name: str) -> str:
    raw = str(name or "").strip() or "imported_project"
    for ch in '\\/:*?"<>|':
        raw = raw.replace(ch, "_")
    raw = raw.strip(" .")
    return raw or "imported_project"


def _unique_project_name(db: Session, base: str) -> str:
    candidate = base
    idx = 2
    while db.query(ProjectModel.id).filter(ProjectModel.name == candidate).first():
        candidate = f"{base}_{idx}"
        idx += 1
    return candidate


def _safe_extract_zip(zip_path: str, dest: str) -> None:
    dest_abs = os.path.abspath(dest)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename or ""
            if not name or name.endswith("/"):
                continue
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                continue
            norm = name.replace("\\", "/")
            if norm.startswith("/") or ".." in norm.split("/"):
                raise ValueError(f"压缩包包含非法路径：{name}")
            target = os.path.abspath(os.path.join(dest_abs, norm.replace("/", os.sep)))
            if os.path.commonpath([target, dest_abs]) != dest_abs:
                raise ValueError(f"压缩包包含非法路径：{name}")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _find_project_dir(base: str, max_depth: int = 4) -> Optional[str]:
    base_abs = os.path.abspath(base)
    if os.path.isfile(os.path.join(base_abs, SNAPSHOT_FILE)):
        return base_abs
    for cur, dirs, files in os.walk(base_abs):
        rel = os.path.relpath(cur, base_abs)
        depth = 0 if rel == "." else len(rel.split(os.sep))
        if depth >= max_depth:
            dirs[:] = []
            continue
        dirs[:] = sorted(
            d for d in dirs if d not in _SKIP_WALK_DIRS and not d.startswith(".")
        )
        if SNAPSHOT_FILE in files:
            return cur
    return None


def _resolve_imported_image(root: str, entry: Dict[str, Any]) -> Tuple[str, str]:
    root_abs = os.path.abspath(root)
    rel = str(entry.get("path") or "").replace("\\", "/").strip()
    orig = str(entry.get("original_path") or "").strip()
    candidates: List[str] = []
    if rel:
        if os.path.isabs(rel):
            candidates.append(os.path.abspath(rel))
        else:
            cand = os.path.abspath(os.path.join(root_abs, rel.replace("/", os.sep)))
            if _is_within(cand, root_abs):
                candidates.append(cand)
    for ref in (orig, rel):
        if not ref:
            continue
        base = os.path.basename(ref.replace("\\", "/"))
        if base:
            candidates.append(os.path.abspath(os.path.join(root_abs, "images", base)))
    for cand in candidates:
        if os.path.isfile(cand):
            return cand, ""
    fallback = (
        candidates[-1]
        if candidates
        else os.path.abspath(os.path.join(root_abs, "images", "missing_image.png"))
    )
    return fallback, f"样本图片未找到：{rel or orig or fallback}"


def _load_import_annotations(root: str, entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    rel = str(entry.get("annotations_file") or "").replace("\\", "/").strip()
    if rel:
        path = os.path.abspath(os.path.join(root, rel.replace("/", os.sep)))
        if _is_within(path, os.path.abspath(root)) and os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8-sig") as fh:
                    payload = json.load(fh)
            except (OSError, ValueError):
                payload = []
            if isinstance(payload, dict):
                payload = payload.get("annotations") or []
            if isinstance(payload, list):
                return [x for x in payload if isinstance(x, dict)]
    inline = entry.get("annotations")
    if isinstance(inline, list):
        return [x for x in inline if isinstance(x, dict)]
    return []


def _remap_pipeline_paths(
    pipeline: Dict[str, Any], old_root: str, new_root: str, images_dir: str
) -> Dict[str, Any]:
    def rewrite(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: rewrite(v) for k, v in value.items()}
        if isinstance(value, list):
            return [rewrite(v) for v in value]
        if isinstance(value, str) and old_root and value.startswith(old_root):
            return new_root + value[len(old_root):]
        return value

    for node in pipeline.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        params = node.get("params")
        if isinstance(params, dict):
            params = rewrite(params)
            if node.get("tool_id") == "image_loader":
                params["folder"] = images_dir
            node["params"] = params
    return pipeline


def import_project_from_path(
    db: Session,
    source_path: str,
    name: str = "",
    root_dir: str = "",
) -> Dict[str, Any]:
    src = os.path.abspath(str(source_path or "").strip()) if source_path else ""
    if not src or not os.path.exists(src):
        raise ValueError("项目来源不存在")
    tmp_extract: Optional[str] = None
    try:
        if os.path.isfile(src):
            if not src.lower().endswith(".zip"):
                raise ValueError("仅支持导入项目文件夹或 .zip 压缩包")
            tmp_extract = tempfile.mkdtemp(prefix="ailabeling_project_zip_")
            _safe_extract_zip(src, tmp_extract)
            project_dir = _find_project_dir(tmp_extract)
        else:
            project_dir = _find_project_dir(src, max_depth=2)
        if not project_dir:
            raise ValueError(
                "未找到项目快照文件 project.json，请确认选择的是 AiLabeling 项目文件夹或其压缩包"
            )
        manifest_path = os.path.join(project_dir, SNAPSHOT_FILE)
        try:
            with open(manifest_path, "r", encoding="utf-8-sig") as fh:
                manifest = json.load(fh)
        except (OSError, ValueError) as exc:
            raise ValueError(f"读取项目快照失败：{exc}") from exc
        if not isinstance(manifest, dict) or manifest.get("format") != SNAPSHOT_FORMAT:
            raise ValueError("不是有效的 AiLabeling 项目快照（format 不匹配）")
        try:
            schema_version = int(manifest.get("schema_version") or 0)
        except (TypeError, ValueError):
            schema_version = 0
        if schema_version != SNAPSHOT_SCHEMA:
            raise ValueError(f"不支持的项目快照版本：{manifest.get('schema_version')}")

        meta = manifest.get("project") if isinstance(manifest.get("project"), dict) else {}
        raw_name = str(name or meta.get("name") or "").strip()
        if not raw_name:
            raw_name = os.path.basename(os.path.normpath(project_dir)) or "imported_project"
        final_name = _unique_project_name(db, _sanitize_project_name(raw_name))

        if str(root_dir or "").strip():
            target_abs = os.path.abspath(str(root_dir).strip())
        else:
            target_abs = os.path.abspath(default_project_root(final_name))
            if os.path.exists(target_abs):
                parent = os.path.dirname(target_abs)
                stem = os.path.basename(target_abs)
                idx = 2
                while os.path.exists(target_abs):
                    target_abs = os.path.join(parent, f"{stem}_{idx}")
                    idx += 1
        src_abs = os.path.abspath(project_dir)
        if src_abs != target_abs:
            if _is_within(target_abs, src_abs) or _is_within(src_abs, target_abs):
                raise ValueError("目标项目目录与来源目录不能互相包含")
            os.makedirs(target_abs, exist_ok=True)
            shutil.copytree(src_abs, target_abs, dirs_exist_ok=True)
        ensure_project_dirs(target_abs)
        images_dir = os.path.join(target_abs, "images")

        raw_pipeline = meta.get("pipeline")
        if not isinstance(raw_pipeline, dict):
            raw_pipeline = dict(EMPTY_PIPELINE)
        try:
            pipeline = normalize_pipeline(raw_pipeline)
        except ValueError as exc:
            raise ValueError(f"项目快照流程无效：{exc}") from exc

        now = _now()
        existing_set_ids = {
            str(row[0]) for row in db.query(AnnotationSetModel.id).all() if row[0]
        }
        used_set_ids = set(existing_set_ids)
        snapshot_sets = (
            manifest.get("annotation_sets")
            if isinstance(manifest.get("annotation_sets"), list)
            else []
        )
        merged_sets: Dict[str, Dict[str, Any]] = {}
        for row in snapshot_sets:
            if not isinstance(row, dict):
                continue
            sid = str(row.get("id") or "").strip()
            if not sid:
                continue
            labels = row.get("labels") if isinstance(row.get("labels"), list) else []
            merged_sets[sid] = {
                "id": sid,
                "name": str(row.get("name") or sid),
                "labels": [str(x) for x in labels if str(x).strip()],
                "created_at": str(row.get("created_at") or now),
                "updated_at": str(row.get("updated_at") or now),
            }
        for item in pipeline_annotation_sets(pipeline):
            sid = str(item.get("id") or "").strip()
            if sid and sid not in merged_sets:
                merged_sets[sid] = {
                    "id": sid,
                    "name": str(item.get("name") or sid),
                    "labels": [],
                    "created_at": now,
                    "updated_at": now,
                }
        set_id_map: Dict[str, str] = {}
        assigned_sets: List[Tuple[str, Dict[str, Any]]] = []
        for sid, row in merged_sets.items():
            new_sid = sid
            if new_sid in used_set_ids:
                new_sid = f"set_{uuid.uuid4().hex[:12]}"
                while new_sid in used_set_ids:
                    new_sid = f"set_{uuid.uuid4().hex[:12]}"
                set_id_map[sid] = new_sid
            used_set_ids.add(new_sid)
            assigned_sets.append((new_sid, row))
        if set_id_map:
            for node in pipeline.get("nodes") or []:
                if not isinstance(node, dict):
                    continue
                params = node.get("params")
                if isinstance(params, dict):
                    old_sid = str(params.get("annotation_set_id") or "")
                    if old_sid in set_id_map:
                        params["annotation_set_id"] = set_id_map[old_sid]
            try:
                pipeline = normalize_pipeline(pipeline)
            except ValueError:
                pass
        old_root = str(meta.get("original_root") or "").strip()
        pipeline = _remap_pipeline_paths(pipeline, old_root, target_abs, images_dir)
        settings = meta.get("settings") if isinstance(meta.get("settings"), dict) else {}

        project = ProjectModel(
            name=final_name,
            created_at=now,
            updated_at=now,
            source_folder=images_dir,
            root_dir=target_abs,
            task_type=str(meta.get("task_type") or "yolo_detect"),
            pipeline_json=json.dumps(pipeline, ensure_ascii=False),
            settings_json=json.dumps(settings, ensure_ascii=False),
        )
        db.add(project)
        db.flush()

        for new_sid, row in assigned_sets:
            db.add(AnnotationSetModel(
                id=new_sid,
                project_id=project.id,
                name=str(row.get("name") or new_sid),
                labels_json=json.dumps(row.get("labels") or [], ensure_ascii=False),
                created_at=str(row.get("created_at") or now),
                updated_at=str(row.get("updated_at") or now),
            ))

        label_names: List[str] = []
        seen_labels: Set[str] = set()
        for nm in manifest.get("labels") or []:
            nm = str(nm or "").strip()
            if nm and nm not in seen_labels:
                seen_labels.add(nm)
                label_names.append(nm)
                db.add(LabelModel(name=nm, project_id=project.id))

        warnings: List[str] = []
        sample_count = 0
        ann_count = 0
        raw_samples = manifest.get("samples") if isinstance(manifest.get("samples"), list) else []
        for entry in raw_samples:
            if not isinstance(entry, dict):
                continue
            img_path, warning = _resolve_imported_image(target_abs, entry)
            if warning:
                warnings.append(warning)
            meta_dict = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
            sample = SampleModel(
                sample_id=img_path,
                path=img_path,
                width=int(entry.get("width") or 0),
                height=int(entry.get("height") or 0),
                parent_id=str(entry.get("parent_id") or ""),
                status=str(entry.get("status") or "pending"),
                meta_json=json.dumps(meta_dict, ensure_ascii=False),
                project_id=project.id,
            )
            db.add(sample)
            db.flush()
            sample_count += 1
            for raw in _load_import_annotations(target_abs, entry):
                ann_type = str(raw.get("type") or "rect")
                if ann_type == "ocr_quad":
                    label = "text"
                else:
                    label = str(raw.get("label") or "object").strip() or "object"
                    if label not in seen_labels:
                        seen_labels.add(label)
                        label_names.append(label)
                        db.add(LabelModel(name=label, project_id=project.id))
                coords = raw.get("coords") if isinstance(raw.get("coords"), list) else []
                meta_raw = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
                old_sid = str(raw.get("annotation_set_id") or "default").strip() or "default"
                new_sid = set_id_map.get(old_sid, old_sid)
                ann = AnnotationModel(
                    ann_id=new_ann_id(),
                    type=ann_type,
                    label=label,
                    coords_json=json.dumps(coords, ensure_ascii=False),
                    text=str(raw.get("text") or ""),
                    producer=str(raw.get("producer") or "manual"),
                    confidence=raw.get("confidence"),
                    locked=bool(raw.get("locked")),
                    meta_json=json.dumps(meta_raw, ensure_ascii=False),
                    annotation_set_id=new_sid,
                    source_node_id=str(raw.get("source_node_id") or ""),
                    sample_id=sample.id,
                )
                db.add(ann)
                ann_count += 1

        project.updated_at = now
        db.commit()
        db.refresh(project)
        summary = (
            f"项目导入完成：样本 {sample_count} · 标注 {ann_count} · "
            f"标签 {len(label_names)} · 标注集 {len(assigned_sets)}"
            + (f" · 警告 {len(warnings)} 条" if warnings else "")
        )
        return {
            "project": project,
            "samples_imported": sample_count,
            "annotations_imported": ann_count,
            "labels_created": len(label_names),
            "annotation_sets_created": len(assigned_sets),
            "warnings": warnings[:50],
            "summary": summary,
        }
    finally:
        if tmp_extract:
            shutil.rmtree(tmp_extract, ignore_errors=True)
