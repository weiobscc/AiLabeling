"""项目管理 API 路由。"""
from __future__ import annotations

import json
import time
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import (
    AnnotationModel,
    LabelModel,
    ProjectModel,
    SampleModel,
    ToolModel,
    new_ann_id,
)
from backend.schemas import (
    BranchCopyAnnotationsRequest,
    BranchCreate,
    BranchUpdate,
    LabelCreate,
    LabelDeleteResponse,
    MessageResponse,
    ProjectCreate,
    ProjectResponse,
    ProjectUpdate,
)
from backend.services.pipeline_service import (
    DEFAULT_BRANCH_ID,
    EMPTY_PIPELINE,
    normalize_pipeline,
    pipeline_branches,
    pipeline_from_tools,
    pipeline_tool_ids,
    new_branch_id,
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
    branch_id: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    raw = str(branch_id).strip() if branch_id is not None else ""
    pipeline = _project_pipeline(project)
    target_branch = None
    if raw and raw not in ("*", "all"):
        target_branch = next(
            (b for b in pipeline_branches(pipeline) if b["id"] == raw), None
        )
    if target_branch is not None and target_branch.get("labels"):
        return sorted({str(lb) for lb in target_branch["labels"] if lb})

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
    if raw and raw not in ("*", "all"):
        rows_q = rows_q.filter(AnnotationModel.branch_id == (raw or DEFAULT_BRANCH_ID))
    rows = rows_q.distinct().all()
    collected.update(r[0] for r in rows if r[0])
    return sorted(collected)


@router.get("/{project_id}/label-stats")
def get_label_stats(
    project_id: int,
    branch_id: Optional[str] = Query("default"),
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
    raw = str(branch_id).strip() if branch_id is not None else "default"
    if raw not in ("*", "all"):
        q = q.filter(AnnotationModel.branch_id == (raw or DEFAULT_BRANCH_ID))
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
    branch_id: Optional[str] = Query(None),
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
        raw = str(branch_id).strip() if branch_id is not None else ""
        if raw and raw not in ("*", "all"):
            q = q.filter(AnnotationModel.branch_id == (raw or DEFAULT_BRANCH_ID))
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
# 多分支管理（共享样本池，分支独立预处理链 / 标注集 / 标签体系）
# ---------------------------------------------------------------------- #
def _save_pipeline(project: ProjectModel, pipeline: dict) -> None:
    project.pipeline_json = json.dumps(normalize_pipeline(pipeline), ensure_ascii=False)
    project.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")


@router.get("/{project_id}/branches")
def list_branches(project_id: int, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    pipeline = _project_pipeline(project)
    branches = pipeline_branches(pipeline)
    nodes = pipeline.get("nodes", []) if isinstance(pipeline, dict) else []
    out = []
    for branch in branches:
        bid = branch["id"]
        ann_cnt = (
            db.query(func.count(AnnotationModel.id))
            .join(SampleModel, AnnotationModel.sample_id == SampleModel.id)
            .filter(
                SampleModel.project_id == project_id,
                AnnotationModel.branch_id == bid,
            )
            .scalar()
            or 0
        )
        out.append({
            "id": bid,
            "name": branch["name"],
            "labels": list(branch.get("labels") or []),
            "node_count": sum(
                1 for n in nodes
                if isinstance(n, dict)
                and str(n.get("branch_id") or DEFAULT_BRANCH_ID) == bid
            ),
            "annotation_count": int(ann_cnt),
        })
    return {"branches": out}


@router.post("/{project_id}/branches", status_code=201)
def create_branch(
    project_id: int,
    body: BranchCreate,
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    pipeline = _project_pipeline(project)
    branches = list(pipeline.get("branches") or pipeline_branches(pipeline))
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="分支名称不能为空")
    bid = body.id.strip() if body.id else new_branch_id(branches, name)
    if any(b["id"] == bid for b in branches):
        raise HTTPException(status_code=400, detail=f"分支 id 已存在：{bid}")
    if any(b["name"] == name for b in branches):
        raise HTTPException(status_code=400, detail=f"分支名称已存在：{name}")
    labels = []
    for lb in body.labels or []:
        text = str(lb or "").strip()
        if text and text not in labels:
            labels.append(text)
    branches.append({"id": bid, "name": name, "labels": labels})
    pipeline["branches"] = branches
    _save_pipeline(project, pipeline)
    existing_labels = {lb.name for lb in project.labels}
    for lb in labels:
        if lb not in existing_labels:
            db.add(LabelModel(name=lb, project_id=project.id))
            existing_labels.add(lb)
    db.commit()
    return {"id": bid, "name": name, "labels": labels}


@router.put("/{project_id}/branches/{branch_id}")
def update_branch(
    project_id: int,
    branch_id: str,
    body: BranchUpdate,
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    pipeline = _project_pipeline(project)
    branches = pipeline_branches(pipeline)
    target = next((b for b in branches if b["id"] == branch_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="分支不存在")
    if body.name is not None:
        name = body.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="分支名称不能为空")
        if any(b["name"] == name and b["id"] != branch_id for b in branches):
            raise HTTPException(status_code=400, detail=f"分支名称已存在：{name}")
        target["name"] = name
    if body.labels is not None:
        labels = []
        for lb in body.labels:
            text = str(lb or "").strip()
            if text and text not in labels:
                labels.append(text)
        target["labels"] = labels
        existing_labels = {lb.name for lb in project.labels}
        for lb in labels:
            if lb not in existing_labels:
                db.add(LabelModel(name=lb, project_id=project.id))
                existing_labels.add(lb)
    pipeline["branches"] = branches
    _save_pipeline(project, pipeline)
    db.commit()
    return {"id": target["id"], "name": target["name"], "labels": target["labels"]}


@router.delete("/{project_id}/branches/{branch_id}")
def delete_branch(project_id: int, branch_id: str, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    if branch_id == DEFAULT_BRANCH_ID:
        raise HTTPException(status_code=400, detail="默认分支不可删除")
    pipeline = _project_pipeline(project)
    branches = [b for b in pipeline_branches(pipeline) if b["id"] != branch_id]
    if len(branches) == len(pipeline_branches(pipeline)):
        raise HTTPException(status_code=404, detail="分支不存在")
    nodes = pipeline.get("nodes", []) if isinstance(pipeline, dict) else []
    for node in nodes:
        if isinstance(node, dict) and str(node.get("branch_id") or DEFAULT_BRANCH_ID) == branch_id:
            node["branch_id"] = DEFAULT_BRANCH_ID
    sample_ids = select(SampleModel.id).where(SampleModel.project_id == project_id)
    removed = (
        db.query(AnnotationModel)
        .filter(
            AnnotationModel.sample_id.in_(sample_ids),
            AnnotationModel.branch_id == branch_id,
        )
        .delete(synchronize_session=False)
    )
    pipeline["branches"] = branches
    pipeline["nodes"] = nodes
    _save_pipeline(project, pipeline)
    db.commit()
    return {
        "message": f"分支「{branch_id}」已删除",
        "removed_annotations": int(removed or 0),
        "pipeline": normalize_pipeline(pipeline),
    }


@router.post("/{project_id}/branches/{branch_id}/copy-annotations")
def copy_branch_annotations(
    project_id: int,
    branch_id: str,
    body: BranchCopyAnnotationsRequest,
    db: Session = Depends(get_db),
):
    """把源分支标注复制到目标分支（复用标注；坐标仍为原图真值）。"""
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    pipeline = _project_pipeline(project)
    branches = {b["id"] for b in pipeline_branches(pipeline)}
    if branch_id not in branches:
        raise HTTPException(status_code=404, detail="目标分支不存在")
    source = str(body.source_branch_id or DEFAULT_BRANCH_ID)
    if source == branch_id:
        raise HTTPException(status_code=400, detail="源分支与目标分支不能相同")
    sample_ids = list(
        db.query(SampleModel.id).filter(SampleModel.project_id == project_id).all()
    )
    sample_ids = [row[0] for row in sample_ids]
    if body.overwrite:
        db.query(AnnotationModel).filter(
            AnnotationModel.sample_id.in_(sample_ids),
            AnnotationModel.branch_id == branch_id,
        ).delete(synchronize_session=False)
        db.flush()
    existing_target = {
        row[0]
        for row in db.query(AnnotationModel.sample_id)
        .filter(AnnotationModel.branch_id == branch_id)
        .distinct()
        .all()
    }
    copied = 0
    skipped_samples = 0
    source_rows = (
        db.query(AnnotationModel)
        .filter(AnnotationModel.sample_id.in_(sample_ids))
        .filter(AnnotationModel.branch_id == source)
        .order_by(AnnotationModel.id)
        .all()
    )
    if not body.include_auto:
        source_rows = [a for a in source_rows if a.producer == "manual"]
    for ann in source_rows:
        if ann.sample_id in existing_target:
            skipped_samples += 1
            continue
        meta = _load_json(ann.meta_json, {}) if ann.meta_json else {}
        if not isinstance(meta, dict):
            meta = {}
        meta["copied_from_branch"] = source
        db.add(AnnotationModel(
            ann_id=new_ann_id(),
            type=ann.type,
            label=ann.label,
            coords_json=ann.coords_json,
            text=ann.text,
            producer=ann.producer,
            confidence=ann.confidence,
            locked=ann.locked,
            meta_json=json.dumps(meta, ensure_ascii=False),
            branch_id=branch_id,
            annotation_set_id=branch_id,
            sample_id=ann.sample_id,
        ))
        copied += 1
        existing_target.add(ann.sample_id)
    if copied:
        manual_samples = {
            row[0]
            for row in db.query(AnnotationModel.sample_id)
            .filter(
                AnnotationModel.sample_id.in_(sample_ids),
                AnnotationModel.branch_id == branch_id,
                AnnotationModel.producer == "manual",
            )
            .distinct()
            .all()
        }
        if manual_samples:
            db.query(SampleModel).filter(
                SampleModel.id.in_(manual_samples),
                SampleModel.status == "pending",
            ).update({SampleModel.status: "labeled"}, synchronize_session=False)
    db.commit()
    return {
        "branch_id": branch_id,
        "source_branch_id": source,
        "copied": copied,
        "skipped_samples": skipped_samples,
        "message": f"已从分支「{source}」复制 {copied} 条标注到「{branch_id}」",
    }
