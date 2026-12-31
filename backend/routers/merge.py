"""数据集合并 API 路由：后台合并任务（同类型多数据集合并为单个标准数据集）。"""
from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import ProjectModel
from backend.schemas import JobResponse, MergeRequest
from backend.services import job_service
from backend.services.dataset_merge import merge_datasets

router = APIRouter(prefix="/api/merge", tags=["merge"])


@router.post("/run")
def merge_now(body: MergeRequest, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    try:
        return merge_datasets(
            project,
            dataset_paths=list(body.dataset_paths or []),
            output_dir=body.output_dir,
            copy_images=body.copy_images,
            class_strategy=body.class_strategy,
            conflict_policy=body.conflict_policy,
            split_policy=body.split_policy,
            val_ratio=body.val_ratio,
            test_ratio=body.test_ratio,
            seed=body.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/tasks", response_model=JobResponse, status_code=201)
def create_merge_task(body: MergeRequest, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    paths = [str(p).strip() for p in (body.dataset_paths or []) if str(p).strip()]
    if not paths:
        raise HTTPException(status_code=400, detail="请至少添加一个数据集目录")
    params = {
        "project_id": body.project_id,
        "dataset_paths": paths,
        "output_dir": body.output_dir,
        "copy_images": body.copy_images,
        "class_strategy": body.class_strategy,
        "conflict_policy": body.conflict_policy,
        "split_policy": body.split_policy,
        "val_ratio": body.val_ratio,
        "test_ratio": body.test_ratio,
        "seed": body.seed,
        "mock_interval": body.mock_interval,
    }
    return job_service.create_merge_job(
        db, body.project_id, params,
        name=f"合并数据集-{len(paths)}份",
    )


def _get_merge_job(job_id: int, db: Session) -> dict:
    try:
        job = job_service.get_job(db, job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if job.get("job_type") != job_service.MERGE_JOB_TYPE:
        raise HTTPException(status_code=404, detail="数据集合并任务不存在")
    return job


@router.get("/tasks/{job_id}", response_model=JobResponse)
def get_merge_task(job_id: int, db: Session = Depends(get_db)):
    return _get_merge_job(job_id, db)


@router.post("/tasks/{job_id}/cancel", response_model=JobResponse)
def cancel_merge_task(job_id: int, db: Session = Depends(get_db)):
    _get_merge_job(job_id, db)
    try:
        return job_service.cancel_job(db, job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/projects/{project_id}/merge-tasks", response_model=List[JobResponse])
def list_merge_tasks(
    project_id: int,
    limit: int = Query(20, ge=1, le=200),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    return job_service.list_jobs(
        db, project_id, job_types={job_service.MERGE_JOB_TYPE}, limit=limit
    )
