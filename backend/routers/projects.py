"""项目管理 API 路由。"""
from __future__ import annotations

import json
import time
import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import (
    AnnotationModel,
    AnnotationSetModel,
    LabelModel,
    ProjectModel,
    SampleModel,
    ToolModel,
)
from backend.schemas import (
    AnnotationSetCreate,
    AnnotationSetResponse,
    AnnotationSetUpdate,
    LabelCreate,
    LabelDeleteResponse,
    MessageResponse,
    ProjectCreate,
    ProjectImportRequest,
    ProjectImportResponse,
    ProjectResponse,
    ProjectUpdate,
)
from backend.services.pipeline_service import (
    EMPTY_PIPELINE,
    normalize_pipeline,
    pipeline_annotation_sets,
    pipeline_from_tools,
    pipeline_tool_ids,
)
from backend.services.project_service import (
    default_project_root,
    ensure_project_dirs,
    safe_remove_project_dir,
)
from backend.services.templates import build_template_pipeline, get_template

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
            pipeline = pipeline_from_tools(legacy)
    try:
        return normalize_pipeline(pipeline)
    except ValueError:
        return pipeline


def _sync_annotation_sets(db: Session, project_id: int, pipeline: dict) -> None:
    """将流程节点绑定的标注集登记到 annotation_sets 元数据表。"""
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    for item in pipeline_annotation_sets(pipeline):
        sid = str(item.get("id") or "")
        if not sid:
            continue
        row = db.query(AnnotationSetModel).filter(
            AnnotationSetModel.id == sid,
            AnnotationSetModel.project_id == project_id,
        ).first()
        if row is None:
            db.add(AnnotationSetModel(
                id=sid,
                project_id=project_id,
                name=str(item.get("name") or sid),
                labels_json="[]",
                created_at=now,
                updated_at=now,
            ))
        elif not row.name:
            row.name = str(item.get("name") or sid)
            row.updated_at = now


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

    template = None
    if body.template:
        try:
            template = get_template(body.template)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    task_type = (template or {}).get("task_type") or body.task_type or "yolo_detect"
    pipeline = (
        build_template_pipeline(template) if template is not None else EMPTY_PIPELINE
    )
    labels = list(dict.fromkeys((template or {}).get("labels") or ["object"]))
    settings = {}
    if template is not None:
        settings = {"template": template["id"], "template_name": template["name"]}

    now = time.strftime("%Y-%m-%d %H:%M:%S")
    project = ProjectModel(
        name=name,
        created_at=now,
        updated_at=now,
        root_dir=root_dir,
        task_type=task_type,
        pipeline_json=json.dumps(pipeline, ensure_ascii=False),
        settings_json=json.dumps(settings, ensure_ascii=False),
    )
    db.add(project)
    db.flush()
    for lb in labels:
        db.add(LabelModel(name=lb, project_id=project.id))
    _sync_annotation_sets(db, project.id, pipeline)
    db.commit()
    db.refresh(project)
    return _project_to_response(project)


@router.post("/import", response_model=ProjectImportResponse, status_code=201)
def import_project(body: ProjectImportRequest, db: Session = Depends(get_db)):
    from backend.services.project_snapshot import import_project_from_path

    try:
        report = import_project_from_path(
            db,
            source_path=body.source_path,
            name=body.name,
            root_dir=body.root_dir,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    project = report.pop("project")
    return ProjectImportResponse(project=_project_to_response(project), **report)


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
        _sync_annotation_sets(db, project_id, pipeline)

    if body.pipeline is not None:
        try:
            pipeline = normalize_pipeline(body.pipeline)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        project.pipeline_json = json.dumps(pipeline, ensure_ascii=False)
        _sync_annotation_sets(db, project_id, pipeline)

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
    _sync_annotation_sets(db, project_id, pipeline)
    db.commit()
    return pipeline


@router.delete("/{project_id}", response_model=MessageResponse)
def delete_project(
    project_id: int,
    delete_files: bool = Query(False),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    name = project.name
    root_dir = project.root_dir or default_project_root(project.name)
    db.query(AnnotationSetModel).filter(
        AnnotationSetModel.project_id == project_id
    ).delete(synchronize_session=False)
    db.delete(project)
    db.commit()
    removed_dir = False
    if delete_files:
        removed_dir = safe_remove_project_dir(root_dir)
    if delete_files:
        tail = "，本地目录已删除" if removed_dir else "，本地目录未删除（不存在或受保护）"
    else:
        tail = "，本地目录已保留"
    return MessageResponse(message=f"项目「{name}」已删除{tail}", detail=root_dir)


@router.get("/{project_id}/labels", response_model=List[str])
def get_labels(
    project_id: int,
    annotation_set_id: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    collected = {lb.name for lb in project.labels if lb.name}
    rows_q = (
        db.query(AnnotationModel.label)
        .join(SampleModel, AnnotationModel.sample_id == SampleModel.id)
        .filter(
            SampleModel.project_id == project_id,
            AnnotationModel.label != "",
            AnnotationModel.type != "ocr_quad",
        )
    )
    raw = str(annotation_set_id).strip() if annotation_set_id is not None else ""
    if raw and raw not in ("*", "all"):
        rows_q = rows_q.filter(AnnotationModel.annotation_set_id == raw)
    rows = rows_q.distinct().all()
    collected.update(r[0] for r in rows if r[0])
    return sorted(collected)


@router.get("/{project_id}/label-stats")
def get_label_stats(
    project_id: int,
    annotation_set_id: Optional[str] = Query("default"),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    q = (
        db.query(AnnotationModel.label, func.count(AnnotationModel.id))
        .join(SampleModel, AnnotationModel.sample_id == SampleModel.id)
        .filter(
            SampleModel.project_id == project_id,
            AnnotationModel.type != "ocr_quad",
        )
    )
    raw = str(annotation_set_id).strip() if annotation_set_id is not None else "default"
    if raw not in ("*", "all"):
        q = q.filter(AnnotationModel.annotation_set_id == (raw or "default"))
    rows = q.group_by(AnnotationModel.label).all()
    return {str(lb): int(cnt) for lb, cnt in rows if lb}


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
    annotation_set_id: Optional[str] = Query(None),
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
        sample_ids = select(SampleModel.id).where(SampleModel.project_id == project_id)
        q = db.query(AnnotationModel).filter(
            AnnotationModel.sample_id.in_(sample_ids),
            AnnotationModel.label == name,
            AnnotationModel.type != "ocr_quad",
        )
        raw = str(annotation_set_id).strip() if annotation_set_id is not None else ""
        if raw and raw not in ("*", "all"):
            q = q.filter(AnnotationModel.annotation_set_id == raw)
        removed = q.delete(synchronize_session=False)
        manual_exists = select(AnnotationModel.id).where(
            AnnotationModel.sample_id == SampleModel.id,
            AnnotationModel.producer == "manual",
        ).exists()
        db.query(SampleModel).filter(
            SampleModel.project_id == project_id,
            SampleModel.status == "labeled",
            ~manual_exists,
        ).update({SampleModel.status: "pending"}, synchronize_session=False)

    project.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    db.commit()
    return LabelDeleteResponse(
        message=f"标签「{name}」已删除",
        removed_annotations=removed,
    )


# ---------------------------------------------------------------------- #
# 标注集元数据（轻量隔离单位）
# ---------------------------------------------------------------------- #
def _node_set_ids(pipeline: dict) -> dict:
    counts: dict = {}
    for node in (pipeline.get("nodes") or []) if isinstance(pipeline, dict) else []:
        if not isinstance(node, dict):
            continue
        sid = str((node.get("params") or {}).get("annotation_set_id") or "")
        if sid:
            counts[sid] = counts.get(sid, 0) + 1
    return counts


def _set_response(
    row: AnnotationSetModel, node_count: int, annotation_count: int
) -> AnnotationSetResponse:
    return AnnotationSetResponse(
        id=row.id,
        project_id=row.project_id,
        name=row.name or row.id,
        labels=_load_json(row.labels_json, []) or [],
        annotation_count=int(annotation_count or 0),
        node_count=int(node_count or 0),
        orphan=int(node_count or 0) == 0,
        created_at=row.created_at or "",
        updated_at=row.updated_at or "",
    )


@router.get("/{project_id}/annotation-sets", response_model=List[AnnotationSetResponse])
def list_annotation_sets(project_id: int, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    pipeline = _project_pipeline(project)
    _sync_annotation_sets(db, project_id, pipeline)
    db.commit()
    node_counts = _node_set_ids(pipeline)
    rows = db.query(AnnotationSetModel).filter(
        AnnotationSetModel.project_id == project_id
    ).order_by(AnnotationSetModel.created_at, AnnotationSetModel.id).all()
    out = []
    for row in rows:
        ann_cnt = (
            db.query(func.count(AnnotationModel.id))
            .join(SampleModel, AnnotationModel.sample_id == SampleModel.id)
            .filter(
                SampleModel.project_id == project_id,
                AnnotationModel.annotation_set_id == row.id,
            )
            .scalar()
            or 0
        )
        out.append(_set_response(row, node_counts.get(row.id, 0), int(ann_cnt)))
    return out


@router.post("/{project_id}/annotation-sets", response_model=AnnotationSetResponse, status_code=201)
def create_annotation_set(
    project_id: int, body: AnnotationSetCreate, db: Session = Depends(get_db)
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    sid = f"set_{uuid.uuid4().hex[:12]}"
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    labels = [str(lb).strip() for lb in (body.labels or []) if str(lb).strip()]
    row = AnnotationSetModel(
        id=sid,
        project_id=project_id,
        name=str(body.name or "").strip() or sid,
        labels_json=json.dumps(labels, ensure_ascii=False),
        created_at=now,
        updated_at=now,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return _set_response(row, 0, 0)


@router.put("/{project_id}/annotation-sets/{set_id}", response_model=AnnotationSetResponse)
def update_annotation_set(
    project_id: int,
    set_id: str,
    body: AnnotationSetUpdate,
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    row = db.query(AnnotationSetModel).filter(
        AnnotationSetModel.id == set_id,
        AnnotationSetModel.project_id == project_id,
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail="标注集不存在")
    if body.name is not None:
        row.name = body.name.strip() or set_id
    if body.labels is not None:
        labels = [str(lb).strip() for lb in body.labels if str(lb).strip()]
        row.labels_json = json.dumps(labels, ensure_ascii=False)
    row.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    db.commit()
    db.refresh(row)
    pipeline = _project_pipeline(project)
    node_count = _node_set_ids(pipeline).get(set_id, 0)
    ann_cnt = (
        db.query(func.count(AnnotationModel.id))
        .join(SampleModel, AnnotationModel.sample_id == SampleModel.id)
        .filter(
            SampleModel.project_id == project_id,
            AnnotationModel.annotation_set_id == set_id,
        )
        .scalar()
        or 0
    )
    return _set_response(row, node_count, int(ann_cnt))


@router.delete("/{project_id}/annotation-sets/{set_id}")
def delete_annotation_set(project_id: int, set_id: str, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    pipeline = _project_pipeline(project)
    if set_id in _node_set_ids(pipeline):
        raise HTTPException(status_code=400, detail="标注集仍被流程节点使用，无法删除")
    row = db.query(AnnotationSetModel).filter(
        AnnotationSetModel.id == set_id,
        AnnotationSetModel.project_id == project_id,
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail="标注集不存在")
    sample_ids = select(SampleModel.id).where(SampleModel.project_id == project_id)
    removed = (
        db.query(AnnotationModel)
        .filter(
            AnnotationModel.sample_id.in_(sample_ids),
            AnnotationModel.annotation_set_id == set_id,
        )
        .delete(synchronize_session=False)
    )
    db.delete(row)
    db.commit()
    return {
        "message": f"标注集「{set_id}」已删除",
        "removed_annotations": int(removed or 0),
    }
