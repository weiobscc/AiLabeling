"""项目管理 API 路由。"""
from __future__ import annotations

import json
import time
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import AnnotationModel, LabelModel, ProjectModel, SampleModel, ToolModel
from backend.schemas import MessageResponse, ProjectCreate, ProjectResponse, ProjectUpdate

router = APIRouter(prefix="/api/projects", tags=["projects"])


def _project_to_response(p: ProjectModel) -> ProjectResponse:
    labels = [lb.name for lb in p.labels]
    tool_ids = [t.tool_id for t in sorted(p.tools, key=lambda x: x.position)]
    settings = json.loads(p.settings_json) if p.settings_json else {}
    return ProjectResponse(
        id=p.id,
        name=p.name,
        created_at=p.created_at,
        updated_at=p.updated_at,
        source_folder=p.source_folder,
        labels=labels,
        tool_ids=tool_ids,
        settings=settings,
        sample_count=len(p.samples),
    )


@router.get("", response_model=List[ProjectResponse])
def list_projects(db: Session = Depends(get_db)):
    projects = db.query(ProjectModel).order_by(ProjectModel.name).all()
    return [_project_to_response(p) for p in projects]


@router.post("", response_model=ProjectResponse, status_code=201)
def create_project(body: ProjectCreate, db: Session = Depends(get_db)):
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="项目名称不能为空")
    existing = db.query(ProjectModel).filter(ProjectModel.name == name).first()
    if existing:
        raise HTTPException(status_code=400, detail=f"项目已存在：{name}")

    now = time.strftime("%Y-%m-%d %H:%M:%S")
    project = ProjectModel(
        name=name,
        created_at=now,
        updated_at=now,
    )
    db.add(project)
    db.flush()
    db.add(LabelModel(name="object", project_id=project.id))
    db.commit()
    db.refresh(project)
    return _project_to_response(project)


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(project_id: int, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    return _project_to_response(project)


@router.put("/{project_id}", response_model=ProjectResponse)
def update_project(project_id: int, body: ProjectUpdate, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")

    if body.name is not None:
        project.name = body.name
    if body.source_folder is not None:
        project.source_folder = body.source_folder
    if body.settings is not None:
        project.settings_json = json.dumps(body.settings, ensure_ascii=False)

    if body.labels is not None:
        existing = {lb.name for lb in project.labels}
        for lb_name in body.labels:
            lb_name = lb_name.strip()
            if lb_name and lb_name not in existing:
                db.add(LabelModel(name=lb_name, project_id=project.id))
                existing.add(lb_name)

    if body.tools is not None:
        db.query(ToolModel).filter(ToolModel.project_id == project_id).delete()
        for i, tool_id in enumerate(body.tools):
            db.add(ToolModel(tool_id=tool_id, position=i, project_id=project.id))

    project.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    db.commit()
    db.refresh(project)
    return _project_to_response(project)


@router.delete("/{project_id}", response_model=MessageResponse)
def delete_project(project_id: int, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    db.delete(project)
    db.commit()
    return MessageResponse(message=f"项目「{project.name}」已删除")


@router.get("/{project_id}/labels", response_model=List[str])
def get_labels(project_id: int, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    collected = set()
    for lb in project.labels:
        collected.add(lb.name)
    for sample in project.samples:
        for ann in sample.annotations:
            if ann.label:
                collected.add(ann.label)
    return sorted(collected)