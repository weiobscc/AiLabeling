"""数据集导出 API 路由（YOLO / COCO / PaddleOCR）、后台导出任务与项目数据集扫描。"""
from __future__ import annotations

import json
import os
from typing import Dict, List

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
from backend.services.pipeline_service import DEFAULT_BRANCH_ID
from backend.services.preprocess_service import (
    branch_chain_hash,
    branch_derived_meta,
    branch_preprocess_ops,
)
from backend.services.project_service import resolve_project_root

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


@router.get("/preview/{project_id}", response_model=ExportStats)
def preview_export(
    project_id: int,
    include_auto: bool = False,
    format: str = "yolo_det",
    branch_id: str = "default",
    image_source: str = "original",
    merge_branches: bool = False,
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")

    fmt = str(format)
    branch = str(branch_id or DEFAULT_BRANCH_ID).strip() or DEFAULT_BRANCH_ID
    requested_source = "preprocessed" if str(image_source or "original") == "preprocessed" else "original"
    ops = branch_preprocess_ops(project, branch) if requested_source == "preprocessed" else []
    effective_source = "preprocessed" if (requested_source == "preprocessed" and ops) else "original"
    chain = [tool_id for tool_id, _ in ops]
    chain_hash = branch_chain_hash(ops) if ops else ""
    fallback_note = (
        f"分支「{branch}」未配置预处理节点，导出将回退为原图"
        if requested_source == "preprocessed" and not ops else ""
    )
    cached_derived = 0
    if effective_source == "preprocessed":
        for sm in project.samples:
            info = branch_derived_meta(sm, branch)
            if (
                info.get("chain_hash") == chain_hash
                and info.get("path")
                and os.path.isfile(str(info["path"]))
            ):
                cached_derived += 1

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
            if not merge_branches and str(ann.branch_id or DEFAULT_BRANCH_ID) != branch:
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
            info = branch_derived_meta(sm, branch)
            if not (
                info.get("chain_hash") == chain_hash
                and info.get("path")
                and os.path.isfile(str(info["path"]))
            ):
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
        requested_image_source=requested_source,
        image_source=effective_source,
        branch_id="merged" if merge_branches else branch,
        merge_branches=bool(merge_branches),
        preprocess_chain=chain,
        fallback_note=fallback_note,
        cached_derived=cached_derived,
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
        merge_branches=body.merge_branches,
    )


@router.post("/dataset", response_model=ExportResponse)
@router.post("/yolo", response_model=ExportResponse)
def export_dataset(body: ExportRequest, db: Session = Depends(get_db)):
    return _export_dataset(body, db)


@router.post("/paddleocr", response_model=ExportResponse)
def export_paddleocr(body: ExportPaddleOCRRequest, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    report = export_paddleocr_dataset(
        db,
        project,
        mode=body.mode,
        output_dir=body.output_dir,
        include_auto=body.include_auto,
        copy_images=body.copy_images,
        branch_id=body.branch_id,
        merge_branches=body.merge_branches,
        image_source=body.image_source,
    )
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
        "branch_id": body.branch_id,
        "merge_branches": body.merge_branches,
        "mock_interval": body.mock_interval,
    }
    return job_service.create_export_job(
        db, body.project_id, "export_dataset", params,
        name=f"导出-{body.format}-{body.branch_id}",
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
        "branch_id": body.branch_id,
        "merge_branches": body.merge_branches,
        "image_source": body.image_source,
        "mock_interval": body.mock_interval,
    }
    return job_service.create_export_job(
        db, body.project_id, "export_paddleocr", params,
        name=f"导出-paddleocr_{mode}-{body.branch_id}",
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
