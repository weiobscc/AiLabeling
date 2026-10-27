"""检测推理 API 路由。"""
from __future__ import annotations

import json
import random
import time
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import AnnotationModel, SampleModel
from backend.schemas import DetectionRequest, DetectionResponse, DetectionResult

router = APIRouter(prefix="/api/detection", tags=["detection"])

_MOCK_LABELS = ["person", "dog", "cat", "car", "truck", "bicycle", "bird", "chair"]


def _mock_detect(width: int, height: int, seed_text: str, conf_threshold: float) -> List[DetectionResult]:
    if width <= 0 or height <= 0:
        return []
    rnd = random.Random(seed_text or "mock")
    count = rnd.randint(2, 4)
    results = []
    for _ in range(count):
        label = rnd.choice(_MOCK_LABELS)
        box_w = max(24.0, width * rnd.uniform(0.06, 0.38))
        box_h = max(24.0, height * rnd.uniform(0.06, 0.38))
        x1 = rnd.uniform(0, max(1.0, width - box_w))
        y1 = rnd.uniform(0, max(1.0, height - box_h))
        conf = rnd.uniform(0.42, 0.96)
        if conf < conf_threshold:
            continue
        results.append(DetectionResult(
            label=label,
            bbox=[x1, y1, x1 + box_w, y1 + box_h],
            confidence=round(conf, 4),
        ))
    return results


@router.post("/run", response_model=List[DetectionResponse])
def run_detection(body: DetectionRequest, db: Session = Depends(get_db)):
    sample_ids = body.sample_ids
    if not sample_ids:
        raise HTTPException(status_code=400, detail="请指定需要检测的样本 ID")

    engine_id = f"{body.tool_id}:mock"
    auto_prefix = f"auto:{engine_id}"
    results: List[DetectionResponse] = []

    for sid in sample_ids:
        s = db.query(SampleModel).filter(SampleModel.id == sid).first()
        if not s or s.width <= 0 or s.height <= 0:
            continue

        db.query(AnnotationModel).filter(
            AnnotationModel.sample_id == s.id,
            (AnnotationModel.producer == auto_prefix)
            | AnnotationModel.producer.startswith(auto_prefix),
        ).delete()

        dets = _mock_detect(
            s.width, s.height,
            seed_text=f"{s.path}:{body.model}",
            conf_threshold=body.conf,
        )

        for d in dets:
            ann = AnnotationModel(
                ann_id=f"{time.time_ns():x}",
                type="rect",
                label=d.label,
                coords_json=json.dumps(d.bbox),
                producer=auto_prefix,
                confidence=d.confidence,
                locked=True,
                meta_json=json.dumps({}),
                sample_id=s.id,
            )
            db.add(ann)

        results.append(DetectionResponse(
            sample_id=sid,
            results=dets,
            count=len(dets),
        ))

    db.commit()
    return results


@router.post("/clear")
def clear_detection(
    sample_id: int,
    producer: str = "auto:yolo_detect",
    db: Session = Depends(get_db),
):
    s = db.query(SampleModel).filter(SampleModel.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="样本不存在")
    cleared = db.query(AnnotationModel).filter(
        AnnotationModel.sample_id == s.id,
        (AnnotationModel.producer == producer)
        | AnnotationModel.producer.startswith(producer),
    ).delete()
    db.commit()
    return {"cleared": cleared}