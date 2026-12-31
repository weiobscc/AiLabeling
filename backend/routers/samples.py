"""样本与标注管理 API 路由（标注按 annotation_set_id 隔离）。"""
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


def _norm_set(value: Optional[str]) -> str:
    return str(value or "default").strip() or "default"


def _is_all_sets(value: Optional[str]) -> bool:
    return str(value or "").strip() in ("*", "all")


def _filter_set(
    annotations: List[AnnotationModel], annotation_set_id: Optional[str]
) -> List[AnnotationModel]:
    raw = str(annotation_set_id).strip() if annotation_set_id is not None else ""
    if _is_all_sets(raw):
        return list(annotations)
    target = raw or "default"
    return [
        a for a in annotations
        if _norm_set(a.annotation_set_id) == target
    ]


def _ann_to_data(a: AnnotationModel) -> AnnotationData:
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
        annotation_set_id=_norm_set(a.annotation_set_id),
        source_node_id=a.source_node_id or "",
    )


def _status_for_sample(sample: SampleModel, annotation_set_id: Optional[str]) -> str:
    if sample.status == "skipped":
        return "skipped"
    anns = _filter_set(list(sample.annotations or []), annotation_set_id)
    return "labeled" if any(a.producer == "manual" for a in anns) else "pending"


def _sample_to_response(
    s: SampleModel, annotation_set_id: Optional[str] = "default"
) -> SampleResponse:
    anns = _filter_set(list(s.annotations or []), annotation_set_id)
    return SampleResponse(
        id=s.id,
        sample_id=s.sample_id,
        path=s.path,
        width=s.width,
        height=s.height,
        parent_id=s.parent_id,
        status=_status_for_sample(s, annotation_set_id),
        meta=json.loads(s.meta_json) if s.meta_json else {},
        project_id=s.project_id,
        annotations=[_ann_to_data(a) for a in anns],
    )


def _light_item(
    s: SampleModel, annotation_count: int = 0, status: str = ""
) -> SampleListItem:
    return SampleListItem(
        id=s.id,
        sample_id=s.sample_id,
        path=s.path,
        name=os.path.basename(s.path),
        width=int(s.width or 0),
        height=int(s.height or 0),
        status=status or s.status or "pending",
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
    """兼容旧字段：按全部标注刷新 samples.status（界面按集合实时计算）。"""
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
    annotation_set_id: Optional[str] = Query("default"),
    offset: int = Query(0, ge=0),
    limit: Optional[int] = Query(None, ge=1),
    db: Session = Depends(get_db),
):
    """轻量样本索引：状态/标注数按 annotation_set_id 计算。"""
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    raw_set = str(annotation_set_id).strip() if annotation_set_id is not None else "default"
    all_sets = _is_all_sets(raw_set)
    target_set = raw_set if all_sets else (raw_set or "default")

    count_q = db.query(
        AnnotationModel.sample_id.label("sample_id"),
        func.count(AnnotationModel.id).label("cnt"),
    )
    manual_q = db.query(
        AnnotationModel.sample_id.label("sample_id"),
        func.count(AnnotationModel.id).label("manual_cnt"),
    ).filter(AnnotationModel.producer == "manual")
    if not all_sets:
        count_q = count_q.filter(AnnotationModel.annotation_set_id == target_set)
        manual_q = manual_q.filter(AnnotationModel.annotation_set_id == target_set)
    count_sub = count_q.group_by(AnnotationModel.sample_id).subquery()
    manual_sub = manual_q.group_by(AnnotationModel.sample_id).subquery()
    q = (
        db.query(
            SampleModel,
            func.coalesce(count_sub.c.cnt, 0),
            func.coalesce(manual_sub.c.manual_cnt, 0),
        )
        .outerjoin(count_sub, count_sub.c.sample_id == SampleModel.id)
        .outerjoin(manual_sub, manual_sub.c.sample_id == SampleModel.id)
        .filter(SampleModel.project_id == project_id)
    )
    if status:
        if status == "skipped":
            q = q.filter(SampleModel.status == "skipped")
        elif status == "labeled":
            q = q.filter(
                SampleModel.status != "skipped",
                func.coalesce(manual_sub.c.manual_cnt, 0) > 0,
            )
        elif status == "pending":
            q = q.filter(
                SampleModel.status != "skipped",
                func.coalesce(manual_sub.c.manual_cnt, 0) == 0,
            )
        else:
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
        if not all_sets:
            label_q = label_q.where(AnnotationModel.annotation_set_id == target_set)
        q = q.filter(SampleModel.id.in_(label_q))
    q = q.order_by(SampleModel.path)
    if offset:
        q = q.offset(offset)
    if limit is not None:
        q = q.limit(limit)
    out = []
    for s, cnt, manual_cnt in q.all():
        if s.status == "skipped":
            st = "skipped"
        else:
            st = "labeled" if int(manual_cnt or 0) > 0 else "pending"
        out.append(_light_item(s, int(cnt or 0), st))
    return out


@router.post("/samples/details", response_model=List[SampleResponse])
def get_samples_details(body: SampleDetailRequest, db: Session = Depends(get_db)):
    """按 ID 批量加载样本详情（含指定标注集标注）。"""
    if not body.ids:
        return []
    set_id = body.annotation_set_id if body.annotation_set_id is not None else "default"
    rows = (
        db.query(SampleModel)
        .options(selectinload(SampleModel.annotations))
        .filter(SampleModel.id.in_(body.ids))
        .all()
    )
    by_id = {s.id: s for s in rows}
    return [_sample_to_response(by_id[i], set_id) for i in body.ids if i in by_id]


@router.get("/samples/{sample_id}", response_model=SampleResponse)
def get_sample(
    sample_id: int,
    annotation_set_id: Optional[str] = Query("default"),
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
    return _sample_to_response(
        sample,
        annotation_set_id if annotation_set_id is not None else "default",
    )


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
    result = [_light_item(s, 0, "pending") for s in added]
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
    result = [_light_item(s, 0, "pending") for s in added]
    db.commit()
    return result


@router.get("/samples/{sample_id}/annotations", response_model=List[AnnotationData])
def list_annotations(
    sample_id: int,
    producer: Optional[str] = Query(None),
    annotation_set_id: Optional[str] = Query("default"),
    offset: int = Query(0, ge=0),
    limit: Optional[int] = Query(None, ge=1),
    db: Session = Depends(get_db),
):
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    q = db.query(AnnotationModel).filter(AnnotationModel.sample_id == sample_id)
    raw = str(annotation_set_id).strip() if annotation_set_id is not None else "default"
    if not _is_all_sets(raw):
        q = q.filter(AnnotationModel.annotation_set_id == (raw or "default"))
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
        annotation_set_id=_norm_set(body.annotation_set_id),
        source_node_id=str(body.source_node_id or "").strip(),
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
    """增量同步：删除指定 ann_id，upsert 新增/更新标注，返回指定标注集最新标注。"""
    sample = (
        db.query(SampleModel)
        .options(selectinload(SampleModel.annotations))
        .filter(SampleModel.id == sample_id)
        .first()
    )
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    raw = str(body.annotation_set_id).strip() if body.annotation_set_id is not None else "default"
    all_sets = _is_all_sets(raw)
    target_set = raw if all_sets else (raw or "default")

    if body.delete:
        del_q = db.query(AnnotationModel).filter(
            AnnotationModel.sample_id == sample.id,
            AnnotationModel.ann_id.in_(body.delete),
        )
        if not all_sets:
            del_q = del_q.filter(AnnotationModel.annotation_set_id == target_set)
        del_q.delete(synchronize_session=False)
        db.flush()
        db.expire(sample, ["annotations"])
        db.refresh(sample)

    by_ann_id = {a.ann_id: a for a in sample.annotations}
    for item in body.upsert:
        ann = by_ann_id.get(item.ann_id) if item.ann_id else None
        item_set = _norm_set(item.annotation_set_id or target_set)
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
        ann.annotation_set_id = item_set
        ann.source_node_id = str(item.source_node_id or "").strip()

    db.flush()
    db.refresh(sample)
    _refresh_sample_status(sample)
    db.commit()
    db.refresh(sample)
    return [_ann_to_data(a) for a in _filter_set(list(sample.annotations), raw)]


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
    annotation_set_id: Optional[str] = Query("default"),
    db: Session = Depends(get_db),
):
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    q = db.query(AnnotationModel).filter(AnnotationModel.sample_id == sample.id)
    raw = str(annotation_set_id).strip() if annotation_set_id is not None else "default"
    if not _is_all_sets(raw):
        q = q.filter(AnnotationModel.annotation_set_id == (raw or "default"))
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
    annotation_set_id: Optional[str] = Query("default"),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    sample_ids = select(SampleModel.id).where(SampleModel.project_id == project_id)
    q = db.query(AnnotationModel).filter(AnnotationModel.sample_id.in_(sample_ids))
    raw = str(annotation_set_id).strip() if annotation_set_id is not None else "default"
    if not _is_all_sets(raw):
        q = q.filter(AnnotationModel.annotation_set_id == (raw or "default"))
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
