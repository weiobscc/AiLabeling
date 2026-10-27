"""样本管理 API 路由。"""
from __future__ import annotations

import json
import os
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import AnnotationModel, ProjectModel, SampleModel
from backend.schemas import (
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
        annotations=[
            AnnotationData(
                ann_id=a.ann_id,
                type=a.type,
                label=a.label,
                coords=json.loads(a.coords_json) if a.coords_json else [],
                producer=a.producer,
                confidence=a.confidence,
                locked=bool(a.locked),
                meta=json.loads(a.meta_json) if a.meta_json else {},
            )
            for a in s.annotations
        ],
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
def list_annotations(sample_id: int, db: Session = Depends(get_db)):
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    return [
        AnnotationData(
            ann_id=a.ann_id,
            type=a.type,
            label=a.label,
            coords=json.loads(a.coords_json) if a.coords_json else [],
            producer=a.producer,
            confidence=a.confidence,
            locked=bool(a.locked),
            meta=json.loads(a.meta_json) if a.meta_json else {},
        )
        for a in sample.annotations
    ]


@router.post("/samples/{sample_id}/annotations", response_model=AnnotationData, status_code=201)
def create_annotation(
    sample_id: int,
    body: AnnotationCreate,
    db: Session = Depends(get_db),
):
    sample = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")

    import time as _time
    ann = AnnotationModel(
        ann_id=f"{_time.time_ns():x}",
        type=body.ann_type,
        label=body.label,
        coords_json=json.dumps([float(v) for v in body.coords]),
        producer=body.producer,
        confidence=body.confidence,
        locked=body.locked,
        meta_json=json.dumps(body.meta, ensure_ascii=False),
        sample_id=sample.id,
    )
    db.add(ann)
    if body.producer == "manual" and sample.status == "pending":
        sample.status = "labeled"
    db.commit()
    db.refresh(ann)
    return AnnotationData(
        ann_id=ann.ann_id,
        type=ann.type,
        label=ann.label,
        coords=json.loads(ann.coords_json),
        producer=ann.producer,
        confidence=ann.confidence,
        locked=bool(ann.locked),
        meta=json.loads(ann.meta_json) if ann.meta_json else {},
    )


@router.delete("/annotations/{ann_id}", response_model=MessageResponse)
def delete_annotation(ann_id: str, db: Session = Depends(get_db)):
    ann = db.query(AnnotationModel).filter(AnnotationModel.ann_id == ann_id).first()
    if not ann:
        raise HTTPException(status_code=404, detail="标注不存在")
    db.delete(ann)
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
    count = q.delete()
    if sample.status == "labeled" and not any(
        a.producer == "manual" for a in sample.annotations
    ):
        sample.status = "pending"
    db.commit()
    return {"cleared": count}