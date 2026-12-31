"""样本与标注管理 API 路由。"""
from __future__ import annotations

import json
import os
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.database import get_db
from backend.models import AnnotationModel, ProjectModel, SampleModel, new_ann_id
from backend.schemas import (
    AnnotationBatchSync,
    AnnotationCreate,
    AnnotationData,
    MessageResponse,
    SampleBatchCreate,
    SampleCreate,
    SampleDetailRequest,
    SampleListItem,
    SampleResponse,
    SampleUpdate,
)

router = APIRouter(prefix="/api", tags=["samples"])

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif")
_ALL_BRANCHES = ("", "*", "all")


def _norm_branch(value: Optional[str]) -> str:
    return str(value or "default").strip() or "default"


def _filter_branch(annotations: List[AnnotationModel], branch_id: Optional[str]) -> List[AnnotationModel]:
    raw = str(branch_id).strip() if branch_id is not None else ""
    if raw in ("*", "all"):
        return list(annotations)
    target = raw or "default"
    return [a for a in annotations if _norm_branch(a.branch_id) == target]


def _ann_to_data(a: AnnotationModel) -> AnnotationData:
    branch = _norm_branch(a.branch_id)
    return AnnotationData(
        ann_id=a.ann_id,
        type=a.type,
        label=a.label,
        coords=json.loads(a.coords_json) if a.coords_json else [],
        text=a.text or "",
        producer=a.producer,
        confidence=a.confidence,
        locked=bool(a.locked),
        meta=json.loads(a.meta_json) if a.meta_json else {},
        branch_id=branch,
        annotation_set_id=_norm_branch(a.annotation_set_id) if a.annotation_set_id else branch,
    )


def _sample_to_response(s: SampleModel, branch_id: Optional[str] = "default") -> SampleResponse:
    return SampleResponse(
        id=s.id,
        sample_id=s.sample_id,
        path=s.path,
        width=s.width,
        height=s.height,
        parent_id=s.parent_id,
        status=s.status,
        meta=json.loads(s.meta_json) if s.meta_json else {},
        project_id=s.project_id,
        annotations=[_ann_to_data(a) for a in _filter_branch(s.annotations, branch_id)],
    )


def _light_item(s: SampleModel, annotation_count: int = 0) -> SampleListItem:
    return SampleListItem(
        id=s.id,
        sample_id=s.sample_id,
        path=s.path,
        name=os.path.basename(s.path),
        width=int(s.width or 0),
        height=int(s.height or 0),
        status=s.status or "pending",
        annotation_count=int(annotation_count or 0),
    )


def _scan_folder(folder: str, recursive: bool = True) -> List[str]:
    found: List[str] = []
    if recursive:
        for root, _dirs, files in os.walk(folder):
            for fn in sorted(files):
                if fn.lower().endswith(IMAGE_EXTS):
                    found.append(os.path.join(root, fn))
    else:
        for fn in sorted(os.listdir(folder)):
            full = os.path.join(folder, fn)
            if os.path.isfile(full) and fn.lower().endswith(IMAGE_EXTS):
                found.append(full)
    return found


def _refresh_sample_status(sample: SampleModel) -> None:
    has_manual = any(a.producer == "manual" for a in sample.annotations)
    if has_manual:
        if sample.status == "pending":
            sample.status = "labeled"
    elif sample.status == "labeled":
        sample.status = "pending"


@router.get("/projects/{project_id}/samples", response_model=List[SampleListItem])
def list_samples(
    project_id: int,
    status: Optional[str] = Query(None),
    label: Optional[str] = Query(None),
    branch_id: Optional[str] = Query("default"),
    offset: int = Query(0, ge=0),
    limit: Optional[int] = Query(None, ge=1),
    db: Session = Depends(get_db),
):
    """轻量样本索引：只返回基础字段与标注数量，不携带标注正文。"""
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    raw_branch = str(branch_id).strip() if branch_id is not None else "default"
    all_branches = raw_branch in ("*", "all")
    branch = raw_branch if all_branches else (raw_branch or "default")

    count_q = db.query(
        AnnotationModel.sample_id.label("sample_id"),
        func.count(AnnotationModel.id).label("cnt"),
    )
    if not all_branches:
        count_q = count_q.filter(AnnotationModel.branch_id == branch)
    count_sub = count_q.group_by(AnnotationModel.sample_id).subquery()
    q = (
        db.query(SampleModel, func.coalesce(count_sub.c.cnt, 0).label("ann_cnt"))
        .outerjoin(count_sub, count_sub.c.sample_id == SampleModel.id)
        .filter(SampleModel.project_id == project_id)
    )
    if status:
        q = q.filter(SampleModel.status == status)
    if label:
        label_q = (
            select(AnnotationModel.sample_id)
            .join(SampleModel, AnnotationModel.sample_id == SampleModel.id)
            .where(
                SampleModel.project_id == project_id,
                AnnotationModel.label == label,
                AnnotationModel.type != "ocr_quad",
            )
        )
        if not all_branches:
            label_q = label_q.where(AnnotationModel.branch_id == branch)
        q = q.filter(SampleModel.id.in_(label_q))
    q = q.order_by(SampleModel.path)
    if offset:
        q = q.offset(offset)
    if limit is not None:
        q = q.limit(limit)
    return [_light_item(s, cnt) for s, cnt in q.all()]


@router.post("/samples/details", response_model=List[SampleResponse])
def get_samples_details(body: SampleDetailRequest, db: Session = Depends(get_db)):
    """按 ID 批量加载样本详情（含当前分支标注），供前端当前页详情缓存使用。"""
    if not body.ids:
        return []
    branch = body.branch_id if body.branch_id is not None else "default"
    rows = (
        db.query(SampleModel)
        .options(selectinload(SampleModel.annotations))
        .filter(SampleModel.id.in_(body.ids))
        .all()
    )
    by_id = {s.id: s for s in rows}
    return [_sample_to_response(by_id[i], branch) for i in body.ids if i in by_id]


@router.get("/samples/{sample_id}", response_model=SampleResponse)
def get_sample(
    sample_id: int,
    branch_id: Optional[str] = Query("default"),
    db: Session = Depends(get_db),
):
    sample = (
        db.query(SampleModel)
        .options(selectinload(SampleModel.annotations))
        .filter(SampleModel.id == sample_id)
        .first()
    )
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    return _sample_to_response(sample, branch_id if branch_id is not None else "default")


@router.put("/samples/{sample_id}", response_model=SampleResponse)
def update_sample(sample_id: int, body: SampleUpdate, db: Session = Depends(get_db)):
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    if body.width is not None:
        sample.width = body.width
    if body.height is not None:
        sample.height = body.height
    if body.status is not None:
        sample.status = body.status
    if body.parent_id is not None:
        sample.parent_id = body.parent_id
    if body.meta is not None:
        sample.meta_json = json.dumps(body.meta, ensure_ascii=False)
    db.commit()
    db.refresh(sample)
    return _sample_to_response(sample)


@router.delete("/samples/{sample_id}", response_model=MessageResponse)
def delete_sample(sample_id: int, db: Session = Depends(get_db)):
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    db.delete(sample)
    db.commit()
    return MessageResponse(message="样本已删除")


@router.post("/projects/{project_id}/samples/scan", response_model=List[SampleListItem])
def scan_folder_samples(
    project_id: int,
    folder: str = Query(...),
    recursive: bool = Query(True),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    if not os.path.isdir(folder):
        raise HTTPException(status_code=400, detail=f"文件夹不存在：{folder}")

    paths = _scan_folder(folder, recursive)
    existing = {
        p for (p,) in db.query(SampleModel.path)
        .filter(SampleModel.project_id == project.id)
        .all()
    }
    added: List[SampleModel] = []
    for path in paths:
        if path in existing:
            continue
        sample = SampleModel(sample_id=path, path=path, project_id=project.id)
        db.add(sample)
        added.append(sample)
        existing.add(path)

    project.source_folder = folder
    db.flush()
    result = [_light_item(s, 0) for s in added]
    db.commit()
    return result


@router.post("/projects/{project_id}/samples/batch", response_model=List[SampleListItem])
def create_samples_batch(
    project_id: int,
    body: SampleBatchCreate,
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")

    existing = {
        p for (p,) in db.query(SampleModel.path)
        .filter(SampleModel.project_id == project.id)
        .all()
    }
    added: List[SampleModel] = []
    for i, path in enumerate(body.paths):
        if path in existing:
            continue
        w = body.widths[i] if body.widths and i < len(body.widths) else 0
        h = body.heights[i] if body.heights and i < len(body.heights) else 0
        sample = SampleModel(
            sample_id=path,
            path=path,
            width=w,
            height=h,
            project_id=project.id,
        )
        db.add(sample)
        added.append(sample)
        existing.add(path)

    db.flush()
    result = [_light_item(s, 0) for s in added]
    db.commit()
    return result


@router.get("/samples/{sample_id}/annotations", response_model=List[AnnotationData])
def list_annotations(
    sample_id: int,
    producer: Optional[str] = Query(None),
    branch_id: Optional[str] = Query("default"),
    offset: int = Query(0, ge=0),
    limit: Optional[int] = Query(None, ge=1),
    db: Session = Depends(get_db),
):
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    q = db.query(AnnotationModel).filter(AnnotationModel.sample_id == sample_id)
    raw = str(branch_id).strip() if branch_id is not None else "default"
    if raw not in ("*", "all"):
        q = q.filter(AnnotationModel.branch_id == (raw or "default"))
    if producer:
        q = q.filter(
            (AnnotationModel.producer == producer)
            | AnnotationModel.producer.startswith(producer)
        )
    q = q.order_by(AnnotationModel.id)
    if offset:
        q = q.offset(offset)
    if limit is not None:
        q = q.limit(limit)
    return [_ann_to_data(a) for a in q.all()]


@router.post("/samples/{sample_id}/annotations", response_model=AnnotationData, status_code=201)
def create_annotation(
    sample_id: int,
    body: AnnotationCreate,
    db: Session = Depends(get_db),
):
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    branch = _norm_branch(body.branch_id)
    ann = AnnotationModel(
        ann_id=new_ann_id(),
        type=body.ann_type,
        label="text" if body.ann_type == "ocr_quad" else body.label,
        coords_json=json.dumps(body.coords, ensure_ascii=False),
        text=body.text or "",
        producer=body.producer,
        confidence=body.confidence,
        locked=body.locked,
        meta_json=json.dumps(body.meta, ensure_ascii=False),
        branch_id=branch,
        annotation_set_id=_norm_branch(body.annotation_set_id or branch),
        sample_id=sample.id,
    )
    db.add(ann)
    db.flush()
    db.refresh(sample)
    _refresh_sample_status(sample)
    db.commit()
    db.refresh(ann)
    return _ann_to_data(ann)


@router.post("/samples/{sample_id}/annotations/batch", response_model=List[AnnotationData])
def sync_annotations_batch(
    sample_id: int,
    body: AnnotationBatchSync,
    db: Session = Depends(get_db),
):
    """增量同步：删除指定 ann_id，upsert 新增/更新标注，返回样本当前分支最新标注。

    客户端可携带幂等 ann_id，重复提交同一批增量结果一致。
    """
    sample = (
        db.query(SampleModel)
        .options(selectinload(SampleModel.annotations))
        .filter(SampleModel.id == sample_id)
        .first()
    )
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    raw_branch = str(body.branch_id).strip() if body.branch_id is not None else "default"
    all_branches = raw_branch in ("*", "all")
    branch = raw_branch if all_branches else (raw_branch or "default")

    if body.delete:
        del_q = db.query(AnnotationModel).filter(
            AnnotationModel.sample_id == sample.id,
            AnnotationModel.ann_id.in_(body.delete),
        )
        if not all_branches:
            del_q = del_q.filter(AnnotationModel.branch_id == branch)
        del_q.delete(synchronize_session=False)
        db.flush()
        db.expire(sample, ["annotations"])
        db.refresh(sample)

    by_ann_id = {a.ann_id: a for a in sample.annotations}
    for item in body.upsert:
        ann = by_ann_id.get(item.ann_id) if item.ann_id else None
        item_branch = _norm_branch(item.branch_id or branch)
        if ann is None:
            new_id = item.ann_id
            if new_id:
                clash = db.query(AnnotationModel.id).filter(
                    AnnotationModel.ann_id == new_id
                ).first()
                if clash is not None:
                    new_id = None
            ann = AnnotationModel(
                ann_id=new_id or new_ann_id(),
                sample_id=sample.id,
            )
            db.add(ann)
            by_ann_id[ann.ann_id] = ann
        ann.type = item.type
        ann.label = "text" if item.type == "ocr_quad" else item.label
        ann.coords_json = json.dumps(item.coords, ensure_ascii=False)
        ann.text = item.text or ""
        ann.producer = item.producer
        ann.confidence = item.confidence
        ann.locked = item.locked
        ann.meta_json = json.dumps(item.meta, ensure_ascii=False)
        ann.branch_id = item_branch
        ann.annotation_set_id = _norm_branch(item.annotation_set_id or item_branch)

    db.flush()
    db.refresh(sample)
    _refresh_sample_status(sample)
    db.commit()
    db.refresh(sample)
    return [_ann_to_data(a) for a in _filter_branch(sample.annotations, branch)]


@router.delete("/annotations/{ann_id}", response_model=MessageResponse)
def delete_annotation(ann_id: str, db: Session = Depends(get_db)):
    ann = db.query(AnnotationModel).filter(AnnotationModel.ann_id == ann_id).first()
    if not ann:
        raise HTTPException(status_code=404, detail="标注不存在")
    sample_id = ann.sample_id
    db.delete(ann)
    db.flush()
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if sample is not None:
        db.refresh(sample)
        _refresh_sample_status(sample)
    db.commit()
    return MessageResponse(message="标注已删除")


@router.delete("/samples/{sample_id}/annotations/clear")
def clear_annotations(
    sample_id: int,
    producer: Optional[str] = Query(None),
    branch_id: Optional[str] = Query("default"),
    db: Session = Depends(get_db),
):
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    q = db.query(AnnotationModel).filter(AnnotationModel.sample_id == sample.id)
    raw = str(branch_id).strip() if branch_id is not None else "default"
    if raw not in ("*", "all"):
        q = q.filter(AnnotationModel.branch_id == (raw or "default"))
    if producer:
        q = q.filter(
            (AnnotationModel.producer == producer)
            | AnnotationModel.producer.startswith(producer)
        )
    count = q.delete(synchronize_session=False)
    db.flush()
    db.refresh(sample)
    _refresh_sample_status(sample)
    db.commit()
    return {"cleared": count}


@router.delete("/projects/{project_id}/annotations/clear")
def clear_project_annotations(
    project_id: int,
    producer: Optional[str] = Query(None),
    branch_id: Optional[str] = Query("default"),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    sample_ids = select(SampleModel.id).where(SampleModel.project_id == project_id)
    q = db.query(AnnotationModel).filter(AnnotationModel.sample_id.in_(sample_ids))
    raw = str(branch_id).strip() if branch_id is not None else "default"
    if raw not in ("*", "all"):
        q = q.filter(AnnotationModel.branch_id == (raw or "default"))
    if producer:
        q = q.filter(
            (AnnotationModel.producer == producer)
            | AnnotationModel.producer.startswith(producer)
        )
    count = q.delete(synchronize_session=False)
    db.flush()
    manual_exists = select(AnnotationModel.id).where(
        AnnotationModel.sample_id == SampleModel.id,
        AnnotationModel.producer == "manual",
    ).exists()
    db.query(SampleModel).filter(
        SampleModel.project_id == project_id,
        SampleModel.status == "labeled",
        ~manual_exists,
    ).update({SampleModel.status: "pending"}, synchronize_session=False)
    db.commit()
    return {"cleared": count}
