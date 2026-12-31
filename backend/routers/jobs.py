"""训练任务队列 API 路由。"""
from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import ProjectModel
from backend.schemas import JobCreate, JobResponse
from backend.services.job_service import (
    INFER_JOB_TYPE,
    TRAIN_JOB_TYPES,
    cancel_job,
    create_job,
    get_job,
    list_jobs,
)

router = APIRouter(prefix="/api", tags=["jobs"])


@router.get("/projects/{project_id}/jobs", response_model=List[JobResponse])
def get_project_jobs(
    project_id: int,
    include_infer: bool = False,
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    types = set(TRAIN_JOB_TYPES)
    if include_infer:
        types.add(INFER_JOB_TYPE)
    return list_jobs(db, project_id, job_types=types)


@router.post("/projects/{project_id}/jobs", response_model=JobResponse, status_code=201)
def post_project_job(project_id: int, body: JobCreate, db: Session = Depends(get_db)):
    try:
        return create_job(db, project_id, body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_single_job(job_id: int, db: Session = Depends(get_db)):
    try:
        return get_job(db, job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/cancel", response_model=JobResponse)
def post_cancel_job(job_id: int, db: Session = Depends(get_db)):
    try:
        return cancel_job(db, job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
