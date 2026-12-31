"""SAM 交互式辅助标注 API 路由。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import SampleModel
from backend.schemas import SamSegmentRequest, SamSegmentResponse
from backend.services.model_store import ensure_model_dirs
from backend.services.sam_service import list_sam_models, segment

router = APIRouter(prefix="/api/sam", tags=["sam"])


@router.get("/models")
def get_sam_models():
    return {
        "model_root": str(ensure_model_dirs()),
        "models": list_sam_models(),
    }


@router.post("/segment", response_model=SamSegmentResponse)
def sam_segment(body: SamSegmentRequest, db: Session = Depends(get_db)):
    sample = db.query(SampleModel).filter(SampleModel.id == body.sample_id).first()
    if not sample:
        raise HTTPException(status_code=404, detail="样本不存在")
    width, height = int(sample.width or 0), int(sample.height or 0)
    if (width <= 0 or height <= 0) and sample.path:
        try:
            from PIL import Image
            with Image.open(sample.path) as im:
                width, height = im.size
            sample.width, sample.height = width, height
            db.commit()
        except Exception:  # noqa: BLE001
            pass
    try:
        result = segment(
            sample_path=sample.path,
            width=width,
            height=height,
            model_id=body.model,
            points=body.points,
            box=body.box,
            engine=body.engine,
        )
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return SamSegmentResponse(**result)
