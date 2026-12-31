"""标准标注数据导入 API 路由。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import ProjectModel
from backend.schemas import DatasetImportRequest, DatasetImportResponse
from backend.services.dataset_import import import_dataset

router = APIRouter(prefix="/api/import", tags=["import"])


@router.post("/dataset", response_model=DatasetImportResponse)
def import_dataset_route(body: DatasetImportRequest, db: Session = Depends(get_db)):
    project = db.query(ProjectModel).filter(ProjectModel.id == body.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="项目不存在")
    try:
        result = import_dataset(
            db,
            project,
            source_path=body.source_path,
            fmt=body.format,
            label_map=body.label_map,
            replace_existing=body.replace_existing,
            producer=body.producer or "manual",
            annotation_set_id=body.annotation_set_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DatasetImportResponse(**result)
