"""样本与标注管理 API 路由。"""
from __future__ import annotations

import json
import os
import time
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import AnnotationModel, ProjectModel, SampleModel
from backend.schemas import (
    AnnotationBatchSync,
    AnnotationCreate,
    AnnotationData,
    MessageResponse,
    SampleBatchCreate,
    SampleCreate,
    SampleResponse,
    SampleUpdate,
)

router = APIRouter(prefix="/api", tags=["samples"])

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif")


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
    )


def _sample_to_response(s: SampleModel) -> SampleResponse:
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
        annotations=[_ann_to_data(a) for a in s.annotations],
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


@router.get("/projects/{project_id}/samples", response_model=List[SampleResponse])
def list_samples(
    project_id: int,
    status: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    q = db.query(SampleModel).filter(SampleModel.project_id == project_id)
    if status:
        q = q.filter(SampleModel.status == status)
    return [_sample_to_response(s) for s in q.order_by(SampleModel.path).all()]


@router.get("/samples/{sample_id}", response_model=SampleResponse)
def get_sample(sample_id: int, db: Session = Depends(get_db)):
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    return _sample_to_response(sample)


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


@router.post("/projects/{project_id}/samples/scan", response_model=List[SampleResponse])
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
    existing = {s.path for s in project.samples}
    results = []
    for path in paths:
        if path in existing:
            continue
        sample = SampleModel(
            sample_id=path,
            path=path,
            project_id=project.id,
        )
        db.add(sample)
        db.flush()
        results.append(sample)

    project.source_folder = folder
    db.commit()
    for s in results:
        db.refresh(s)
    return [_sample_to_response(s) for s in results]


@router.post("/projects/{project_id}/samples/batch", response_model=List[SampleResponse])
def create_samples_batch(
    project_id: int,
    body: SampleBatchCreate,
    db: Session = Depends(get_db),
):
    project = db.query(ProjectModel).filter(ProjectModel.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")

    existing = {s.path for s in project.samples}
    results = []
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
        db.flush()
        results.append(sample)
        existing.add(path)

    db.commit()
    for s in results:
        db.refresh(s)
    return [_sample_to_response(s) for s in results]


@router.get("/samples/{sample_id}/annotations", response_model=List[AnnotationData])
def list_annotations(
    sample_id: int,
    producer: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    anns = sample.annotations
    if producer:
        anns = [
            a for a in anns
            if a.producer == producer or a.producer.startswith(producer)
        ]
    return [_ann_to_data(a) for a in anns]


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
        ann_id=f"{time.time_ns():x}",
        type=body.ann_type,
        label=body.label,
        coords_json=json.dumps(body.coords, ensure_ascii=False),
        text=body.text or "",
        producer=body.producer,
        confidence=body.confidence,
        locked=body.locked,
        meta_json=json.dumps(body.meta, ensure_ascii=False),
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
    """增量同步：删除指定 ann_id，upsert 新增/更新标注，返回样本最新标注。"""
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")

    for ann_id in body.delete:
        for ann in list(sample.annotations):
            if ann.ann_id == ann_id:
                db.delete(ann)
                break
    db.flush()

    by_ann_id = {a.ann_id: a for a in sample.annotations}
    for item in body.upsert:
        ann = by_ann_id.get(item.ann_id) if item.ann_id else None
        if ann is None:
            ann = AnnotationModel(
                ann_id=item.ann_id or f"{time.time_ns():x}",
                sample_id=sample.id,
            )
            db.add(ann)
            by_ann_id[ann.ann_id] = ann
        ann.type = item.type
        ann.label = item.label
        ann.coords_json = json.dumps(item.coords, ensure_ascii=False)
        ann.text = item.text or ""
        ann.producer = item.producer
        ann.confidence = item.confidence
        ann.locked = item.locked
        ann.meta_json = json.dumps(item.meta, ensure_ascii=False)

    db.flush()
    db.refresh(sample)
    _refresh_sample_status(sample)
    db.commit()
    db.refresh(sample)
    return [_ann_to_data(a) for a in sample.annotations]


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
    db: Session = Depends(get_db),
):
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    q = db.query(AnnotationModel).filter(AnnotationModel.sample_id == sample.id)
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
