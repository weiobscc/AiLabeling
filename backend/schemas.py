"""Pydantic 请求/响应模型。"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------- #
# 项目
# ---------------------------------------------------------------------- #
class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    root_dir: str = ""
    task_type: str = "yolo_detect"
    template: str = ""


class ProjectUpdate(BaseModel):
    name: Optional[str] = None
    source_folder: Optional[str] = None
    root_dir: Optional[str] = None
    task_type: Optional[str] = None
    labels: Optional[List[str]] = None
    tools: Optional[List[str]] = None
    pipeline: Optional[Dict[str, Any]] = None
    settings: Optional[Dict[str, Any]] = None


class ProjectResponse(BaseModel):
    id: int
    name: str
    created_at: str
    updated_at: str
    source_folder: str
    root_dir: str = ""
    task_type: str = "yolo_detect"
    labels: List[str] = []
    tool_ids: List[str] = []
    pipeline: Dict[str, Any] = {"schema_version": 3, "nodes": [], "links": []}
    settings: Dict[str, Any] = {}
    sample_count: int = 0

    model_config = {"from_attributes": True}


class ProjectImportRequest(BaseModel):
    source_path: str = Field(..., min_length=1)
    name: str = ""
    root_dir: str = ""


class ProjectImportResponse(BaseModel):
    project: ProjectResponse
    samples_imported: int = 0
    annotations_imported: int = 0
    labels_created: int = 0
    annotation_sets_created: int = 0
    warnings: List[str] = []
    summary: str = ""


class LabelCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)


class LabelDeleteResponse(BaseModel):
    message: str
    removed_annotations: int = 0


class AnnotationSetCreate(BaseModel):
    name: str = ""
    labels: List[str] = []


class AnnotationSetUpdate(BaseModel):
    name: Optional[str] = None
    labels: Optional[List[str]] = None


class AnnotationSetResponse(BaseModel):
    id: str
    project_id: int
    name: str = ""
    labels: List[str] = []
    annotation_count: int = 0
    node_count: int = 0
    orphan: bool = False
    created_at: str = ""
    updated_at: str = ""


# ---------------------------------------------------------------------- #
# 样本
# ---------------------------------------------------------------------- #
class SampleCreate(BaseModel):
    path: str
    width: int = 0
    height: int = 0
    parent_id: str = ""
    status: str = "pending"
    meta: Dict[str, Any] = {}


class SampleUpdate(BaseModel):
    width: Optional[int] = None
    height: Optional[int] = None
    status: Optional[str] = None
    parent_id: Optional[str] = None
    meta: Optional[Dict[str, Any]] = None


class AnnotationData(BaseModel):
    ann_id: str
    type: str = "rect"
    label: str = "object"
    coords: List[Any] = []
    text: str = ""
    producer: str = "manual"
    confidence: Optional[float] = None
    locked: bool = False
    meta: Dict[str, Any] = {}
    annotation_set_id: str = "default"
    source_node_id: str = ""


class SampleResponse(BaseModel):
    id: int
    sample_id: str
    path: str
    width: int
    height: int
    parent_id: str
    status: str
    meta: Dict[str, Any] = {}
    project_id: int
    annotations: List[AnnotationData] = []

    model_config = {"from_attributes": True}


class SampleListItem(BaseModel):
    """样本轻量列表项（不含标注正文，用于大数据集首屏索引）。"""

    id: int
    sample_id: str
    path: str
    name: str
    width: int = 0
    height: int = 0
    status: str = "pending"
    annotation_count: int = 0


class SampleDetailRequest(BaseModel):
    ids: List[int] = []
    annotation_set_id: Optional[str] = None


class SampleBatchCreate(BaseModel):
    paths: List[str]
    widths: Optional[List[int]] = None
    heights: Optional[List[int]] = None


# ---------------------------------------------------------------------- #
# 标注
# ---------------------------------------------------------------------- #
class AnnotationCreate(BaseModel):
    label: str = "object"
    coords: List[Any] = []
    ann_type: str = "rect"
    text: str = ""
    producer: str = "manual"
    confidence: Optional[float] = None
    locked: bool = False
    meta: Dict[str, Any] = {}
    annotation_set_id: str = "default"
    source_node_id: str = ""


class AnnotationBatchCreate(BaseModel):
    annotations: List[AnnotationCreate]


class AnnotationUpsert(BaseModel):
    ann_id: Optional[str] = None
    type: str = "rect"
    label: str = "object"
    coords: List[Any] = []
    text: str = ""
    producer: str = "manual"
    confidence: Optional[float] = None
    locked: bool = False
    meta: Dict[str, Any] = {}
    annotation_set_id: str = ""
    source_node_id: str = ""


class AnnotationBatchSync(BaseModel):
    upsert: List[AnnotationUpsert] = []
    delete: List[str] = []
    annotation_set_id: str = "default"


# ---------------------------------------------------------------------- #
# 预处理
# ---------------------------------------------------------------------- #
class PreprocessRequest(BaseModel):
    project_id: int
    tool_id: str
    params: Dict[str, Any] = {}
    sample_ids: Optional[List[int]] = None
    node_id: str = ""


class ChainPreprocessRequest(BaseModel):
    project_id: int
    node_id: str = ""
    sample_ids: Optional[List[int]] = None
    use_cache: bool = True
    mock_interval: float = 0.0


class ChainPreprocessResult(BaseModel):
    sample_id: int
    source_path: str
    derived_path: str
    width: int = 0
    height: int = 0
    chain_hash: str = ""
    cached: bool = False
    affine: List[float] = []
    steps: List[Dict[str, Any]] = []
    ops: List[str] = []


class ChainPreprocessResponse(BaseModel):
    node_id: str = ""
    chain_hash: str = ""
    ops: List[str] = []
    results: List[ChainPreprocessResult] = []


class PreprocessPreviewRequest(BaseModel):
    project_id: int
    node_id: str = ""
    sample_id: int = 0
    include_self: bool = True
    max_size: int = 1600


class PreprocessPreviewResponse(BaseModel):
    node_id: str = ""
    sample_id: int = 0
    source_path: str = ""
    chain_hash: str = ""
    ops: List[str] = []
    width: int = 0
    height: int = 0
    affine: List[float] = []
    steps: List[Dict[str, Any]] = []
    image_base64: str = ""


class PreprocessResult(BaseModel):
    sample_id: int
    source_path: str
    derived_path: str
    width: int = 0
    height: int = 0
    transform: Dict[str, Any] = {}


class PreprocessResponse(BaseModel):
    results: List[PreprocessResult] = []
    tool_id: str = ""
    params: Dict[str, Any] = {}


# ---------------------------------------------------------------------- #
# 检测
# ---------------------------------------------------------------------- #
class DetectionRequest(BaseModel):
    project_id: int = 0
    tool_id: str = "model_infer"
    node_id: str = ""
    task: str = "detect"
    model: str = ""
    conf: float = 0.45
    iou: float = 0.5
    sample_ids: Optional[List[int]] = None
    annotation_set_id: str = "default"
    image_source: str = "original"
    name: str = ""
    mock_interval: float = 0.0
    # 推理引擎：mock（默认兼容） / auto（真实引擎优先，缺失回退 Mock） / yolo / paddleocr
    engine: str = "mock"


class DetectionResult(BaseModel):
    label: str
    bbox: List[float] = []
    confidence: float
    coords: Optional[List[Any]] = None
    ann_type: str = "rect"
    text: str = ""
    meta: Dict[str, Any] = {}


class DetectionResponse(BaseModel):
    sample_id: int
    results: List[DetectionResult] = []
    count: int = 0
    engine: str = "mock"
    fallback_reason: str = ""


# ---------------------------------------------------------------------- #
# SAM 交互式辅助标注
# ---------------------------------------------------------------------- #
class SamSegmentRequest(BaseModel):
    sample_id: int
    model: str = "sam2_tiny"
    # 每个点为 [x, y, label]，label=1 正点 / 0 负点
    points: List[List[float]] = []
    # 可选框提示 [x1, y1, x2, y2]
    box: Optional[List[float]] = None
    # auto：真实 SAM 权重/环境可用时使用真实引擎，否则回退 Mock；mock：强制 Mock
    engine: str = "auto"


class SamSegmentResponse(BaseModel):
    polygon: List[List[float]] = []
    bbox: List[float] = []
    confidence: float = 0.0
    model: str = ""
    engine: str = "mock"
    fallback_reason: str = ""


# ---------------------------------------------------------------------- #
# 统一模型下载中心
# ---------------------------------------------------------------------- #
class ModelDownloadRequest(BaseModel):
    model_id: str = ""
    source: str = "modelscope"  # modelscope / huggingface / hf_mirror / url
    repo: str = ""
    file: str = ""
    url: str = ""
    category: str = "sam"
    filename: str = ""
    overwrite: bool = False
    token: str = ""
    endpoint: str = ""


# ---------------------------------------------------------------------- #
# 导出
# ---------------------------------------------------------------------- #
class ExportRequest(BaseModel):
    project_id: int
    output_dir: str = ""
    include_auto: bool = False
    copy_images: bool = True
    # yolo_det / yolo_seg / yolo_obb / yolo_pose / yolo_cls / coco_det / coco_seg
    format: str = "yolo_det"
    # original / preprocessed（按项目流程中的预处理节点链生成图片并映射坐标）
    image_source: str = "original"
    val_ratio: float = 0.2
    test_ratio: float = 0.0
    seed: int = 42
    # COCO 导出时额外生成训练框架配置/说明
    generate_configs: bool = False
    node_id: str = ""
    source_set_ids: List[str] = []
    merge_sources: bool = False
    mock_interval: float = 0.0


class ExportPaddleOCRRequest(BaseModel):
    project_id: int
    output_dir: str = ""
    mode: str = "det"
    include_auto: bool = False
    copy_images: bool = True
    node_id: str = ""
    source_set_ids: List[str] = []
    merge_sources: bool = False
    image_source: str = "original"
    mock_interval: float = 0.0


class ExportStats(BaseModel):
    images: int = 0
    boxes: int = 0
    classes: int = 0
    no_size: int = 0
    empty: int = 0
    texts: int = 0
    requested_image_source: str = "original"
    image_source: str = "original"
    source_set_ids: List[str] = []
    merge_sources: bool = False
    sources: List[Dict[str, Any]] = []
    preprocess_chain: List[str] = []
    fallback_note: str = ""
    cached_derived: int = 0


class ExportResponse(BaseModel):
    output_dir: str
    task_type: str = ""
    format: str = ""
    image_source: str = ""
    classes: List[str] = []
    exported_images: int = 0
    total_boxes: int = 0
    copied_images: int = 0
    skipped_empty: int = 0
    skipped_no_size: int = 0
    splits: Dict[str, int] = {}
    validation: Dict[str, Any] = {}
    summary: str = ""
    source_set_ids: List[str] = []
    merge_sources: bool = False
    sources: List[Dict[str, Any]] = []
    exports: List[Dict[str, Any]] = []


# ---------------------------------------------------------------------- #
# 数据集与任务（训练池）
# ---------------------------------------------------------------------- #
class MergeRequest(BaseModel):
    project_id: int
    dataset_paths: List[str] = []
    output_dir: str = ""
    copy_images: bool = True
    class_strategy: str = "union"
    conflict_policy: str = "rename"
    split_policy: str = "keep"
    val_ratio: float = 0.2
    test_ratio: float = 0.0
    seed: int = 42
    mock_interval: float = 0.0


class DatasetImportRequest(BaseModel):
    project_id: int
    source_path: str
    format: str = "auto"  # auto / yolo / coco / voc / paddleocr / 具体格式
    label_map: Dict[str, str] = {}
    replace_existing: bool = False
    producer: str = "manual"
    annotation_set_id: str = "default"


class DatasetImportResponse(BaseModel):
    format: str = ""
    samples_created: int = 0
    samples_matched: int = 0
    annotations_imported: int = 0
    annotations_skipped: int = 0
    labels_created: int = 0
    warnings: List[str] = []
    summary: str = ""


class DatasetInfo(BaseModel):
    name: str
    path: str
    task_type: str = ""
    classes: List[str] = []
    images: int = 0
    boxes: int = 0
    created_at: str = ""
    manifest: Dict[str, Any] = {}


class JobCreate(BaseModel):
    name: str = ""
    job_type: str = "train_yolo"
    dataset_path: str = ""
    params: Dict[str, Any] = {}


class JobResponse(BaseModel):
    id: int
    project_id: int
    name: str
    job_type: str
    dataset_path: str
    params: Dict[str, Any]
    status: str
    progress: float
    message: str
    output_dir: str
    created_at: str
    updated_at: str
    logs: List[str] = []
    mock: bool = False
    cancel_requested: bool = False
    result: Dict[str, Any] = {}


# ---------------------------------------------------------------------- #
# 通用
# ---------------------------------------------------------------------- #
class MessageResponse(BaseModel):
    message: str
    detail: Optional[str] = None
