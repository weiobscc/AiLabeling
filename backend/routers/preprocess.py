"""传统预处理 API 路由：单节点预览、节点上游链同步/后台预处理任务。"""
from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import ProjectModel
from backend.schemas import (
    ChainPreprocessRequest,
    ChainPreprocessResponse,
    ChainPreprocessResult,
    JobResponse,
    PreprocessPreviewRequest,
    PreprocessPreviewResponse,
    PreprocessRequest,
    PreprocessResponse,
    PreprocessResult,
)
from backend.services import job_service
from backend.services.preprocess_service import (
    preview_node_preprocess,
    run_node_preprocess,
    run_preprocess,
)

router = APIRouter(prefix="/api/preprocess", tags=["preprocess"])


@router.post("/run", response_model=PreprocessResponse)
def preprocess_run(body: PreprocessRequest, db: Session = Depends(get_db)):
    try:
        results = run_preprocess(
            db,
            project_id=body.project_id,
            tool_id=body.tool_id,
            params=body.params,
            sample_ids=body.sample_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PreprocessResponse(
        results=[PreprocessResult(**r) for r in results],
        tool_id=body.tool_id,
        params=body.params,
    )


@router.post("/node", response_model=ChainPreprocessResponse)
def preprocess_node(body: ChainPreprocessRequest, db: Session = Depends(get_db)):
    """按节点上游预处理链生成/复用派生图（同步预览/兼容接口）。"""
    try:
        report = run_node_preprocess(
            db,
            project_id=body.project_id,
            node_id=body.node_id,
            sample_ids=body.sample_ids,
            include_self=True,
            use_cache=body.use_cache,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ChainPreprocessResponse(
        node_id=report.get("node_id", body.node_id),
        chain_hash=report["chain_hash"],
        ops=report["ops"],
        results=[ChainPreprocessResult(**r) for r in report["results"]],
    )


@router.post("/preview", response_model=PreprocessPreviewResponse)
def preprocess_preview(
    body: PreprocessPreviewRequest, db: Session = Depends(get_db)
):
    """内存中预览预处理链效果（不落盘、不写缓存，用于原图/预览切换）。"""
    try:
        report = preview_node_preprocess(
            db,
            project_id=body.project_id,
            node_id=body.node_id,
            sample_id=body.sample_id,
            include_self=body.include_self,
            max_size=body.max_size,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PreprocessPreviewResponse(**report)


@router.post("/tasks", response_model=JobResponse, status_code=201)
def create_preprocess_task(body: ChainPreprocessRequest, db: Session = Depends(get_db)):
    """创建后台节点上游预处理链任务（整批生成，支持进度/取消）。"""
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    params = {
        "project_id": body.project_id,
        "node_id": body.node_id,
        "sample_ids": body.sample_ids,
        "use_cache": body.use_cache,
        "mock_interval": body.mock_interval,
    }
    return job_service.create_preprocess_job(
        db, body.project_id, params,
        name=f"预处理-{body.node_id or 'chain'}",
    )


def _get_preprocess_job(job_id: int, db: Session) -> dict:
    try:
        job = job_service.get_job(db, job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if job.get("job_type") != job_service.PREPROCESS_JOB_TYPE:
        raise HTTPException(status_code=404, detail="预处理任务不存在")
    return job


@router.get("/tasks/{job_id}", response_model=JobResponse)
def get_preprocess_task(job_id: int, db: Session = Depends(get_db)):
    return _get_preprocess_job(job_id, db)


@router.post("/tasks/{job_id}/cancel", response_model=JobResponse)
def cancel_preprocess_task(job_id: int, db: Session = Depends(get_db)):
    _get_preprocess_job(job_id, db)
    try:
        return job_service.cancel_job(db, job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/projects/{project_id}/preprocess-tasks", response_model=List[JobResponse])
def list_preprocess_tasks(
    project_id: int,
    limit: int = Query(20, ge=1, le=200),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    return job_service.list_jobs(
        db, project_id, job_types={job_service.PREPROCESS_JOB_TYPE}, limit=limit
    )
