"""传统预处理 API 路由。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.schemas import PreprocessRequest, PreprocessResponse, PreprocessResult
from backend.services.preprocess_service import run_preprocess

router = APIRouter(prefix="/api/preprocess", tags=["preprocess"])


@router.post("/run", response_model=PreprocessResponse)
def preprocess_run(body: PreprocessRequest, db: Session = Depends(get_db)):
    try:
        results = run_preprocess(
            db,
            project_id=body.project_id,
            tool_id=body.tool_id,
            params=body.params,
            sample_ids=body.sample_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PreprocessResponse(
        results=[PreprocessResult(**r) for r in results],
        tool_id=body.tool_id,
        params=body.params,
    )
