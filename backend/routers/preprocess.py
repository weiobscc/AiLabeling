"""传统预处理 API 路由。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.schemas import (
    BranchPreprocessRequest,
    BranchPreprocessResponse,
    BranchPreprocessResult,
    PreprocessRequest,
    PreprocessResponse,
    PreprocessResult,
)
from backend.services.preprocess_service import run_branch_preprocess, run_preprocess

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


@router.post("/branch", response_model=BranchPreprocessResponse)
def preprocess_branch(body: BranchPreprocessRequest, db: Session = Depends(get_db)):
    """按分支完整预处理链生成/复用派生图（按样本+链哈希缓存）。"""
    try:
        report = run_branch_preprocess(
            db,
            project_id=body.project_id,
            branch_id=body.branch_id,
            sample_ids=body.sample_ids,
            use_cache=body.use_cache,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return BranchPreprocessResponse(
        branch_id=report["branch_id"],
        chain_hash=report["chain_hash"],
        ops=report["ops"],
        results=[BranchPreprocessResult(**r) for r in report["results"]],
    )
