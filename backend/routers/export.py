"""数据集导出 API 路由（按上游标注集导出，支持分别/合并导出）、后台导出任务与项目数据集扫描。"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from PIL import Image
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import ProjectModel, SampleModel
from backend.schemas import (
    DatasetInfo,
    ExportPaddleOCRRequest,
    ExportRequest,
    ExportResponse,
    ExportStats,
    JobResponse,
)
from backend.services import job_service
from backend.services.dataset_export import (
    export_dataset as run_export_dataset,
    export_paddleocr_dataset,
)
from backend.services.pipeline_service import resolve_export_sources
from backend.services.preprocess_service import (
    chain_hash,
    derived_meta,
)

router = APIRouter(prefix="/api/export", tags=["export"])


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


def _allowed_types(fmt: str) -> tuple:
    if fmt.startswith("paddleocr"):
        return ("ocr_quad", "poly", "rect")
    if fmt == "yolo_cls":
        return ("cls",)
    if fmt == "yolo_pose":
        return ("keypoint",)
    if fmt == "yolo_obb":
        return ("obb",)
    if fmt.endswith("_seg"):
        return ("rect", "poly", "ocr_quad", "obb")
    return ("rect",)


def _preview_source(
    project: ProjectModel,
    fmt: str,
    include_auto: bool,
    requested_source: str,
    src: Dict[str, Any],
) -> Dict[str, Any]:
    sid = str(src.get("annotation_set_id") or "default")
    name = str(src.get("name") or sid)
    ops = list(src.get("preprocess_ops") or []) if requested_source == "preprocessed" else []
    effective_source = "preprocessed" if (requested_source == "preprocessed" and ops) else "original"
    chain = [tool_id for tool_id, _ in ops]
    ch = chain_hash(ops) if ops else ""
    fallback_note = (
        f"来源「{name}」未配置预处理节点，导出将回退为原图"
        if requested_source == "preprocessed" and not ops else ""
    )
    cached_derived = 0
    if effective_source == "preprocessed":
        for sm in project.samples:
            info = derived_meta(sm, ch)
            if (
                info.get("chain_hash") == ch
                and info.get("path")
                and os.path.isfile(str(info["path"]))
            ):
                cached_derived += 1
    allowed_types = _allowed_types(fmt)
    is_paddle = fmt.startswith("paddleocr")
    images = boxes = texts = no_size = empty = 0
    labels: set = set()
    for sm in project.samples:
        shape_count = 0
        for ann in sm.annotations:
            if str(ann.annotation_set_id or "default") != sid:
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
        if (w <= 0 or h <= 0) and effective_source != "preprocessed":
            no_size += 1
            continue
        if (w <= 0 or h <= 0) and effective_source == "preprocessed":
            info = derived_meta(sm, ch)
            if not (
                info.get("chain_hash") == ch
                and info.get("path")
                and os.path.isfile(str(info["path"]))
            ):
                no_size += 1
                continue
        images += 1
        boxes += shape_count
        if is_paddle:
            texts += shape_count
    return {
        "annotation_set_id": sid,
        "node_id": str(src.get("node_id") or ""),
        "tool_id": str(src.get("tool_id") or ""),
        "name": name,
        "images": images,
        "boxes": boxes,
        "texts": texts,
        "classes": len(labels),
        "no_size": no_size,
        "empty": empty,
        "requested_image_source": requested_source,
        "image_source": effective_source,
        "preprocess_chain": chain,
        "fallback_note": fallback_note,
        "cached_derived": cached_derived,
    }


@router.get("/preview/{project_id}", response_model=ExportStats)
def preview_export(
    project_id: int,
    include_auto: bool = False,
    format: str = "yolo_det",
    image_source: str = "original",
    node_id: str = "",
    source_set_ids: Optional[List[str]] = Query(None),
    merge_sources: bool = False,
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")

    fmt = str(format)
    requested_source = "preprocessed" if str(image_source or "original") == "preprocessed" else "original"
    pipeline = {}
    try:
        pipeline = json.loads(project.pipeline_json or "{}") or {}
    except (ValueError, TypeError):
        pipeline = {}
    sources = resolve_export_sources(
        pipeline, str(node_id or ""), list(source_set_ids or [])
    )
    if not sources:
        sources = [{
            "node_id": "", "tool_id": "", "annotation_set_id": "default",
            "name": "default", "preprocess_ops": [],
        }]
    if merge_sources and len(sources) > 1 and requested_source == "preprocessed":
        hashes = {
            chain_hash(list(s.get("preprocess_ops") or []))
            for s in sources
        }
        if len(hashes) > 1:
            raise HTTPException(
                status_code=400,
                detail="合并导出要求各上游来源使用相同预处理链，请改用分别导出或统一预处理链",
            )
    src_stats = [
        _preview_source(project, fmt, include_auto, requested_source, s)
        for s in sources
    ]
    aggregate = len(src_stats) == 1 or bool(merge_sources)
    first = src_stats[0] if src_stats else {}
    images = sum(int(s["images"]) for s in src_stats)
    boxes = sum(int(s["boxes"]) for s in src_stats)
    texts = sum(int(s["texts"]) for s in src_stats)
    no_size = sum(int(s["no_size"]) for s in src_stats)
    empty = sum(int(s["empty"]) for s in src_stats)
    return ExportStats(
        images=images,
        boxes=boxes,
        texts=texts,
        classes=sum(int(s["classes"]) for s in src_stats) if not aggregate else int(first.get("classes", 0)),
        no_size=no_size,
        empty=empty,
        requested_image_source=requested_source,
        image_source=str(first.get("image_source") or "original"),
        source_set_ids=[str(s["annotation_set_id"]) for s in src_stats],
        merge_sources=bool(merge_sources),
        sources=src_stats,
        preprocess_chain=list(first.get("preprocess_chain") or []),
        fallback_note=str(first.get("fallback_note") or ""),
        cached_derived=int(first.get("cached_derived") or 0),
    )


def _export_dataset(body: ExportRequest, db: Session):
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    try:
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
            node_id=body.node_id,
            source_set_ids=list(body.source_set_ids or []),
            merge_sources=body.merge_sources,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/dataset", response_model=ExportResponse)
@router.post("/yolo", response_model=ExportResponse)
def export_dataset(body: ExportRequest, db: Session = Depends(get_db)):
    return ExportResponse(**_export_dataset(body, db))


@router.post("/paddleocr", response_model=ExportResponse)
def export_paddleocr(body: ExportPaddleOCRRequest, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    try:
        report = export_paddleocr_dataset(
            db,
            project,
            mode=body.mode,
            output_dir=body.output_dir,
            include_auto=body.include_auto,
            copy_images=body.copy_images,
            node_id=body.node_id,
            source_set_ids=list(body.source_set_ids or []),
            merge_sources=body.merge_sources,
            image_source=body.image_source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ExportResponse(**report)


# ---------------------------------------------------------------------- #
# 后台导出任务（非阻塞 + 阶段进度 + 取消）
# ---------------------------------------------------------------------- #
@router.post("/dataset/tasks", response_model=JobResponse, status_code=201)
def create_export_dataset_task(body: ExportRequest, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    params = {
        "project_id": body.project_id,
        "output_dir": body.output_dir,
        "include_auto": body.include_auto,
        "copy_images": body.copy_images,
        "format": body.format,
        "image_source": body.image_source,
        "val_ratio": body.val_ratio,
        "test_ratio": body.test_ratio,
        "seed": body.seed,
        "generate_configs": body.generate_configs,
        "node_id": body.node_id,
        "source_set_ids": list(body.source_set_ids or []),
        "merge_sources": body.merge_sources,
        "mock_interval": body.mock_interval,
    }
    return job_service.create_export_job(
        db, body.project_id, "export_dataset", params,
        name=f"导出-{body.format}-{len(params['source_set_ids'])}源",
    )


@router.post("/paddleocr/tasks", response_model=JobResponse, status_code=201)
def create_export_paddleocr_task(body: ExportPaddleOCRRequest, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    mode = body.mode if body.mode in ("det", "rec") else "det"
    params = {
        "project_id": body.project_id,
        "output_dir": body.output_dir,
        "mode": mode,
        "include_auto": body.include_auto,
        "copy_images": body.copy_images,
        "node_id": body.node_id,
        "source_set_ids": list(body.source_set_ids or []),
        "merge_sources": body.merge_sources,
        "image_source": body.image_source,
        "mock_interval": body.mock_interval,
    }
    return job_service.create_export_job(
        db, body.project_id, "export_paddleocr", params,
        name=f"导出-paddleocr_{mode}-{len(params['source_set_ids'])}源",
    )


def _get_export_job(job_id: int, db: Session) -> dict:
    try:
        job = job_service.get_job(db, job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if job.get("job_type") not in job_service.EXPORT_JOB_TYPES:
        raise HTTPException(status_code=404, detail="导出任务不存在")
    return job


@router.get("/tasks/{job_id}", response_model=JobResponse)
def get_export_task(job_id: int, db: Session = Depends(get_db)):
    return _get_export_job(job_id, db)


@router.post("/tasks/{job_id}/cancel", response_model=JobResponse)
def cancel_export_task(job_id: int, db: Session = Depends(get_db)):
    _get_export_job(job_id, db)
    try:
        return job_service.cancel_job(db, job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/projects/{project_id}/export-tasks", response_model=List[JobResponse])
def list_export_tasks(
    project_id: int,
    limit: int = Query(20, ge=1, le=200),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    return job_service.list_jobs(
        db, project_id, job_types=set(job_service.EXPORT_JOB_TYPES), limit=limit
    )


@router.get("/datasets/{project_id}", response_model=List[DatasetInfo])
def list_datasets(project_id: int, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    from backend.services.project_service import resolve_project_root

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
