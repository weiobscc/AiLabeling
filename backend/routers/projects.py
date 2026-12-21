"""项目管理 API 路由。"""
from __future__ import annotations

import json
import time
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import (
    AnnotationModel,
    LabelModel,
    ProjectModel,
    SampleModel,
    ToolModel,
)
from backend.schemas import (
    LabelCreate,
    LabelDeleteResponse,
    MessageResponse,
    ProjectCreate,
    ProjectResponse,
    ProjectUpdate,
)
from backend.services.pipeline_service import (
    EMPTY_PIPELINE,
    normalize_pipeline,
    pipeline_from_tools,
    pipeline_tool_ids,
)
from backend.services.project_service import default_project_root, ensure_project_dirs

router = APIRouter(prefix="/api/projects", tags=["projects"])


def _load_json(text: str, default):
    if not text:
        return default
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return default


def _project_pipeline(project: ProjectModel) -> dict:
    pipeline = _load_json(project.pipeline_json, EMPTY_PIPELINE)
    if not isinstance(pipeline, dict):
        pipeline = dict(EMPTY_PIPELINE)
    if not pipeline.get("nodes") and project.tools:
        legacy = [t.tool_id for t in sorted(project.tools, key=lambda x: x.position)]
        if legacy:
            return pipeline_from_tools(legacy)
    return pipeline


def _project_to_response(p: ProjectModel) -> ProjectResponse:
    labels = [lb.name for lb in p.labels]
    pipeline = _project_pipeline(p)
    tool_ids = pipeline_tool_ids(pipeline)
    if not tool_ids and p.tools:
        tool_ids = [t.tool_id for t in sorted(p.tools, key=lambda x: x.position)]
    settings = _load_json(p.settings_json, {})
    return ProjectResponse(
        id=p.id,
        name=p.name,
        created_at=p.created_at,
        updated_at=p.updated_at,
        source_folder=p.source_folder,
        root_dir=p.root_dir or "",
        task_type=p.task_type or "yolo_detect",
        labels=labels,
        tool_ids=tool_ids,
        pipeline=pipeline,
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

    root_dir = body.root_dir.strip() if body.root_dir else default_project_root(name)
    root_dir = ensure_project_dirs(root_dir)

    now = time.strftime("%Y-%m-%d %H:%M:%S")
    project = ProjectModel(
        name=name,
        created_at=now,
        updated_at=now,
        root_dir=root_dir,
        task_type=body.task_type or "yolo_detect",
        pipeline_json=json.dumps(EMPTY_PIPELINE, ensure_ascii=False),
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
    if body.root_dir is not None and body.root_dir.strip():
        project.root_dir = ensure_project_dirs(body.root_dir.strip())
    if body.task_type is not None:
        project.task_type = body.task_type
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
        try:
            pipeline = pipeline_from_tools(body.tools)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        project.pipeline_json = json.dumps(pipeline, ensure_ascii=False)

    if body.pipeline is not None:
        try:
            pipeline = normalize_pipeline(body.pipeline)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        project.pipeline_json = json.dumps(pipeline, ensure_ascii=False)

    project.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    db.commit()
    db.refresh(project)
    return _project_to_response(project)


@router.get("/{project_id}/pipeline")
def get_pipeline(project_id: int, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    return _project_pipeline(project)


@router.put("/{project_id}/pipeline")
def update_pipeline(project_id: int, body: dict, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    try:
        pipeline = normalize_pipeline(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    project.pipeline_json = json.dumps(pipeline, ensure_ascii=False)
    project.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    db.commit()
    return pipeline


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


@router.post("/{project_id}/labels", status_code=201)
def add_label(project_id: int, body: LabelCreate, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="标签名不能为空")
    if any(lb.name == name for lb in project.labels):
        return {"name": name, "created": False}
    db.add(LabelModel(name=name, project_id=project.id))
    db.commit()
    return {"name": name, "created": True}


@router.delete("/{project_id}/labels/{name}", response_model=LabelDeleteResponse)
def delete_label(
    project_id: int,
    name: str,
    purge: bool = Query(True),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    db.query(LabelModel).filter(
        LabelModel.project_id == project_id,
        LabelModel.name == name,
    ).delete()

    removed = 0
    if purge:
        sample_ids = [s.id for s in project.samples]
        if sample_ids:
            removed = db.query(AnnotationModel).filter(
                AnnotationModel.sample_id.in_(sample_ids),
                AnnotationModel.label == name,
            ).delete(synchronize_session=False)
            for sample in project.samples:
                if sample.status == "labeled" and not any(
                    a.producer == "manual" for a in sample.annotations
                ):
                    sample.status = "pending"

    project.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    db.commit()
    return LabelDeleteResponse(
        message=f"标签「{name}」已删除",
        removed_annotations=removed,
    )
