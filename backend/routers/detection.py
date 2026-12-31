"""模型推理 API 路由（统一推理节点 model_infer，当前 Mock 引擎）。

- `POST /api/detection/run`：同步推理接口（保留兼容）；
- `POST /api/detection/tasks`：后台推理任务（非阻塞，支持进度/失败统计/取消），
  由统一任务队列执行，按 `auto:<tool_id>:<node_id>` 归属并写入指定标注集；
- `GET /api/detection/tasks/{job_id}` / `POST .../cancel` / 项目推理任务列表。
"""
from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import AnnotationModel, ProjectModel, SampleModel
from backend.schemas import DetectionRequest, DetectionResponse, JobResponse
from backend.services import job_service
from backend.services.inference_engines import (
    EngineUnavailable,
    default_engine_for_task,
    engine_status,
)
from backend.services.inference_service import (
    normalize_request,
    run_inference_sample,
)

router = APIRouter(prefix="/api/detection", tags=["detection"])


@router.get("/engines")
def list_inference_engines():
    """返回可用推理引擎与当前环境就绪状态（未安装不影响启动，附明确提示）。"""
    return {
        "engines": engine_status(),
        "default_engine": "auto",
        "task_default_engines": {
            task: default_engine_for_task(task) for task in ("detect", "segment", "obb", "pose", "classify", "ocr")
        },
    }


@router.post("/run", response_model=List[DetectionResponse])
def run_detection(body: DetectionRequest, db: Session = Depends(get_db)):
    sample_ids = body.sample_ids
    if not sample_ids:
        raise HTTPException(status_code=400, detail="请指定需要推理的样本 ID")
    try:
        meta = normalize_request(
            task=body.task,
            model=body.model,
            tool_id=body.tool_id,
            node_id=body.node_id,
            annotation_set_id=body.annotation_set_id,
            engine=body.engine,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    results: List[DetectionResponse] = []
    project_cache: dict = {}
    try:
        for sid in sample_ids:
            s = db.query(SampleModel).filter(SampleModel.id == sid).first()
            if not s:
                continue
            project = project_cache.get(s.project_id)
            if project is None:
                project = db.query(ProjectModel).filter(
                    ProjectModel.id == s.project_id
                ).first()
                project_cache[s.project_id] = project
            info: dict = {}
            dets = run_inference_sample(
                db,
                project,
                s,
                tool_id=meta["tool_id"],
                node_id=meta["node_id"],
                task=meta["task"],
                model=meta["model"],
                conf=body.conf,
                iou=body.iou,
                annotation_set_id=meta["annotation_set_id"],
                image_source=body.image_source,
                engine=meta["requested_engine"],
                delete_existing=True,
                commit=False,
                strict=False,
                info=info,
            )
            results.append(DetectionResponse(
                sample_id=sid,
                results=dets,
                count=len(dets),
                engine=str(info.get("engine") or ""),
                fallback_reason=str(info.get("fallback_reason") or ""),
            ))
    except EngineUnavailable as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    db.commit()
    return results


@router.post("/tasks", response_model=JobResponse, status_code=201)
def create_inference_task(body: DetectionRequest, db: Session = Depends(get_db)):
    """创建后台推理任务（非阻塞执行，前端轮询状态/进度/取消）。"""
    if not body.sample_ids:
        raise HTTPException(status_code=400, detail="请指定需要推理的样本 ID")
    try:
        meta = normalize_request(
            task=body.task,
            model=body.model,
            tool_id=body.tool_id,
            node_id=body.node_id,
            annotation_set_id=body.annotation_set_id,
            engine=body.engine,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    project_id = int(body.project_id or 0)
    if project_id <= 0:
        first = db.query(SampleModel).filter(
            SampleModel.id == int(body.sample_ids[0])
        ).first()
        if first is None:
            raise HTTPException(status_code=400, detail="请指定项目或有效样本 ID")
        project_id = int(first.project_id)
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")

    params = {
        "project_id": project_id,
        "sample_ids": [int(x) for x in body.sample_ids],
        "tool_id": meta["tool_id"],
        "node_id": meta["node_id"],
        "task": meta["task"],
        "model": meta["model"],
        "conf": float(body.conf),
        "iou": float(body.iou),
        "annotation_set_id": meta["annotation_set_id"],
        "image_source": str(body.image_source or "original"),
        "mock_interval": max(0.0, float(body.mock_interval or 0.0)),
        "engine": meta["requested_engine"],
    }
    name = (body.name or "").strip() or f"推理-{meta['task']}-{meta['model']}"
    job = job_service.create_inference_job(db, project_id, params, name=name)
    return job


@router.get("/tasks/{job_id}", response_model=JobResponse)
def get_inference_task(job_id: int, db: Session = Depends(get_db)):
    try:
        job = job_service.get_job(db, job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if job.get("job_type") != job_service.INFER_JOB_TYPE:
        raise HTTPException(status_code=404, detail="推理任务不存在")
    return job


@router.post("/tasks/{job_id}/cancel", response_model=JobResponse)
def cancel_inference_task(job_id: int, db: Session = Depends(get_db)):
    try:
        job = job_service.get_job(db, job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if job.get("job_type") != job_service.INFER_JOB_TYPE:
        raise HTTPException(status_code=404, detail="推理任务不存在")
    try:
        return job_service.cancel_job(db, job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/projects/{project_id}/inference-tasks", response_model=List[JobResponse])
def list_inference_tasks(
    project_id: int,
    limit: int = Query(20, ge=1, le=200),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    return job_service.list_jobs(
        db, project_id, job_types={job_service.INFER_JOB_TYPE}, limit=limit
    )


@router.post("/clear")
def clear_detection(
    sample_id: int,
    producer: str = "auto:model_infer:default:",
    annotation_set_id: str = "default",
    db: Session = Depends(get_db),
):
    s = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="样本不存在")
    ann_set = str(annotation_set_id or "default").strip() or "default"
    q = db.query(AnnotationModel).filter(
        AnnotationModel.sample_id == s.id,
        AnnotationModel.annotation_set_id == ann_set,
        (AnnotationModel.producer == producer)
        | AnnotationModel.producer.startswith(producer),
    )
    cleared = q.delete(synchronize_session=False)
    db.commit()
    return {"cleared": cleared}
