"""前端工具注册表 —— 本地缓存（离线 fallback），启动时从后端同步。"""
from __future__ import annotations

from typing import Any, Dict, List

from frontend.api_client import get_api_client

TOOL_GROUPS: List[Dict[str, Any]] = []
TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {}

KIND_SOURCE = "source"
KIND_PROCESS = "process"
KIND_PREPROCESS = "preprocess"
KIND_ANNOTATE = "annotate"
KIND_INFER = "infer"
KIND_EXPORT = "export"
KIND_TRAIN = "train"

_inited = False

# 统一「模型推理」任务目录（与后端 backend/tools_registry.py 保持一致，离线 fallback 用）
_INFERENCE_TASKS: Dict[str, Dict[str, Any]] = {
    "detect": {
        "label": "目标检测",
        "ann_type": "rect",
        "models": ["yolov8n", "yolov8s", "yolov8m", "yolov8l"],
    },
    "segment": {
        "label": "实例分割",
        "ann_type": "poly",
        "models": ["yolov8n-seg", "yolov8s-seg", "yolov8m-seg", "yolov8l-seg"],
    },
    "obb": {
        "label": "旋转框（OBB）",
        "ann_type": "obb",
        "models": ["yolov8n-obb", "yolov8s-obb", "yolov8m-obb", "yolov8l-obb"],
    },
    "pose": {
        "label": "姿态关键点",
        "ann_type": "keypoint",
        "models": ["yolov8n-pose", "yolov8s-pose", "yolov8m-pose", "yolov8l-pose"],
    },
    "classify": {
        "label": "图像分类",
        "ann_type": "cls",
        "models": ["yolov8n-cls", "yolov8s-cls", "yolov8m-cls", "yolov8l-cls"],
    },
    "ocr": {
        "label": "OCR文本识别",
        "ann_type": "ocr_quad",
        "models": ["PP-OCRv4", "PP-OCRv5"],
    },
}
_INFERENCE_MODEL_OPTIONS: List[str] = [
    model for _spec in _INFERENCE_TASKS.values() for model in _spec["models"]
]


def init_from_api() -> None:
    global _inited, TOOL_GROUPS, TOOL_REGISTRY
    if _inited:
        return
    try:
        api = get_api_client()
        TOOL_GROUPS = api.list_tool_groups()
        TOOL_REGISTRY = api.list_tool_registry()
        if TOOL_GROUPS and TOOL_REGISTRY:
            _inited = True
        else:
            _load_defaults()
    except Exception:
        _load_defaults()


def _load_defaults() -> None:
    global TOOL_GROUPS, TOOL_REGISTRY
    TOOL_GROUPS = [
        {"name": "通用工具", "icon": "🛠", "description": "与算法框架无关的基础标注工具"},
        {"name": "预处理工具", "icon": "🧰", "description": "传统图像预处理"},
        {"name": "YOLO工具", "icon": "🎯", "description": "基于 YOLO 系列算法的标注/推理/训练工具"},
        {"name": "Paddle工具", "icon": "🐳", "description": "基于 PaddlePaddle 生态的 OCR 标注/推理/训练工具"},
    ]
    TOOL_REGISTRY = {
        "image_loader": {
            "id": "image_loader", "name": "加载图片", "group": "通用工具",
            "category": "数据源", "kind": KIND_SOURCE, "page": "source", "env": "common",
            "description": "选择文件夹作为数据源",
            "params": [
                {"key": "folder", "label": "图片文件夹", "type": "path", "default": ""},
                {"key": "recursive", "label": "递归子目录", "type": "bool", "default": True},
            ],
        },
        "manual_label": {
            "id": "manual_label", "name": "人工标注", "group": "通用工具",
            "category": "基础标注", "kind": KIND_ANNOTATE, "page": "annotate_rect", "env": "common",
            "description": "统一人工标注：矩形、多边形、画笔/橡皮擦、OBB、关键点与图像分类",
            "params": [
                {"key": "label", "label": "默认标签", "type": "str", "default": "object"},
            ],
        },
        "ocr_label": {
            "id": "ocr_label", "name": "OCR文本标注", "group": "Paddle工具",
            "category": "OCR", "kind": KIND_ANNOTATE, "page": "ocr_label", "env": "others/paddleocr",
            "description": "四点框选文本区域并录入识别文本",
            "params": [],
        },
        "preprocess_resize": {
            "id": "preprocess_resize", "name": "图像缩放", "group": "预处理工具",
            "category": "几何变换", "kind": KIND_PREPROCESS, "page": "preprocess", "env": "common",
            "description": "按目标宽高缩放图像",
            "params": [
                {"key": "width", "label": "目标宽度", "type": "int", "default": 640, "min": 1, "max": 8192},
                {"key": "height", "label": "目标高度", "type": "int", "default": 640, "min": 1, "max": 8192},
                {"key": "keep_ratio", "label": "保持比例", "type": "bool", "default": True},
            ],
        },
        "preprocess_rotate": {
            "id": "preprocess_rotate", "name": "图像旋转", "group": "预处理工具",
            "category": "几何变换", "kind": KIND_PREPROCESS, "page": "preprocess", "env": "common",
            "description": "按角度旋转图像",
            "params": [
                {"key": "angle", "label": "旋转角度", "type": "float", "default": 0.0, "min": -180.0, "max": 180.0},
                {"key": "expand", "label": "扩展画布", "type": "bool", "default": True},
            ],
        },
        "preprocess_gray": {
            "id": "preprocess_gray", "name": "灰度化", "group": "预处理工具",
            "category": "颜色变换", "kind": KIND_PREPROCESS, "page": "preprocess", "env": "common",
            "description": "转换为灰度图", "params": [],
        },
        "preprocess_denoise": {
            "id": "preprocess_denoise", "name": "中值去噪", "group": "预处理工具",
            "category": "滤波", "kind": KIND_PREPROCESS, "page": "preprocess", "env": "common",
            "description": "中值滤波去噪",
            "params": [{"key": "size", "label": "滤波核(奇数)", "type": "int", "default": 3, "min": 3, "max": 9}],
        },
        "preprocess_brightness": {
            "id": "preprocess_brightness", "name": "亮度调整", "group": "预处理工具",
            "category": "颜色变换", "kind": KIND_PREPROCESS, "page": "preprocess", "env": "common",
            "description": "调整图像亮度",
            "params": [{"key": "factor", "label": "亮度系数", "type": "float", "default": 1.2, "min": 0.1, "max": 3.0}],
        },
        "export_yolo": {
            "id": "export_yolo", "name": "生成数据集", "group": "通用工具",
            "category": "导出", "kind": KIND_EXPORT, "page": "export", "env": "common",
            "description": "导出为 YOLO / COCO 数据集（检测/分割/OBB/姿态/分类，含训练验证划分）",
            "params": [
                {"key": "format", "label": "导出格式", "type": "combo", "default": "yolo_det",
                 "options": ["yolo_det", "yolo_seg", "yolo_obb", "yolo_pose", "yolo_cls",
                             "coco_det", "coco_seg"]},
                {"key": "image_source", "label": "图片来源", "type": "combo", "default": "original",
                 "options": ["original", "preprocessed"]},
                {"key": "val_ratio", "label": "验证集比例", "type": "float", "default": 0.2, "min": 0.0, "max": 0.9},
                {"key": "test_ratio", "label": "测试集比例", "type": "float", "default": 0.0, "min": 0.0, "max": 0.9},
                {"key": "seed", "label": "划分随机种子", "type": "int", "default": 42, "min": 0, "max": 999999},
                {"key": "output_dir", "label": "输出目录", "type": "str", "default": ""},
                {"key": "include_auto", "label": "包含AI预标注", "type": "bool", "default": False},
                {"key": "copy_images", "label": "复制图片", "type": "bool", "default": True},
                {"key": "generate_configs", "label": "生成训练框架配置(COCO)", "type": "bool", "default": False},
            ],
        },
        "export_paddleocr": {
            "id": "export_paddleocr", "name": "导出OCR数据集", "group": "Paddle工具",
            "category": "导出", "kind": KIND_EXPORT, "page": "export", "env": "common",
            "description": "导出为 PaddleOCR 检测/识别格式数据集",
            "params": [
                {"key": "mode", "label": "导出模式", "type": "combo", "default": "det", "options": ["det", "rec"]},
                {"key": "output_dir", "label": "输出目录", "type": "str", "default": ""},
                {"key": "include_auto", "label": "包含AI预标注", "type": "bool", "default": False},
                {"key": "copy_images", "label": "复制图片", "type": "bool", "default": True},
            ],
        },
        "model_infer": {
            "id": "model_infer", "name": "模型推理", "group": "通用工具",
            "category": "推理", "kind": KIND_INFER, "page": "detect", "env": "common",
            "description": "统一模型推理预标注：选择任务与模型（目标检测/实例分割/旋转框/姿态/分类/OCR），未安装引擎时使用 Mock 演示",
            "model_catalog": _INFERENCE_TASKS,
            "params": [
                {"key": "task", "label": "任务类型", "type": "combo", "default": "detect",
                 "options": [{"label": s["label"], "value": k}
                             for k, s in _INFERENCE_TASKS.items()]},
                {"key": "model", "label": "模型", "type": "combo", "default": "yolov8n",
                 "options": _INFERENCE_MODEL_OPTIONS},
                {"key": "conf", "label": "置信度阈值", "type": "float", "default": 0.45, "min": 0.0, "max": 1.0},
                {"key": "iou", "label": "IoU 阈值", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0},
            ],
        },
        "train_yolo": {
            "id": "train_yolo", "name": "YOLO训练", "group": "YOLO工具",
            "category": "训练", "kind": KIND_TRAIN, "page": "train", "env": "others/yolo",
            "description": "选择标注数据集并加入训练池",
            "params": [
                {"key": "model", "label": "基础模型", "type": "combo", "default": "yolov8n",
                 "options": ["yolov8n", "yolov8s", "yolov8m", "yolov8l"]},
                {"key": "epochs", "label": "训练轮数", "type": "int", "default": 100, "min": 1, "max": 1000},
                {"key": "imgsz", "label": "输入尺寸", "type": "int", "default": 640, "min": 32, "max": 2048},
                {"key": "batch", "label": "批次大小", "type": "int", "default": 16, "min": 1, "max": 256},
            ],
        },
        "train_paddleocr": {
            "id": "train_paddleocr", "name": "PaddleOCR训练", "group": "Paddle工具",
            "category": "训练", "kind": KIND_TRAIN, "page": "train", "env": "others/paddleocr",
            "description": "选择 OCR 数据集并加入训练池",
            "params": [
                {"key": "model", "label": "基础模型", "type": "combo", "default": "PP-OCRv5",
                 "options": ["PP-OCRv4", "PP-OCRv5"]},
                {"key": "epochs", "label": "训练轮数", "type": "int", "default": 100, "min": 1, "max": 1000},
                {"key": "batch", "label": "批次大小", "type": "int", "default": 8, "min": 1, "max": 256},
            ],
        },
        "tool_base": {
            "id": "tool_base", "name": "工具基类", "group": "系统",
            "category": "基座", "kind": KIND_PROCESS, "env": "common",
            "description": "标注工具基座框架", "params": [],
        },
        "yolo_engine": {
            "id": "yolo_engine", "name": "YOLO 引擎", "group": "系统",
            "category": "引擎", "kind": KIND_PROCESS, "env": "others/yolo",
            "description": "YOLO 推理引擎", "params": [],
        },
    }


def get_tool(tool_id: str) -> Dict[str, Any]:
    return TOOL_REGISTRY[tool_id]


def inference_catalog() -> Dict[str, Dict[str, Any]]:
    return _INFERENCE_TASKS


SYSTEM_TOOL_IDS = {"tool_base", "yolo_engine"}
SYSTEM_GROUP_NAME = "系统"


def is_system_tool(meta: Dict[str, Any]) -> bool:
    """系统基座/引擎条目默认不在工具选择面板展示。"""
    if not isinstance(meta, dict):
        return False
    if str(meta.get("group") or "") == SYSTEM_GROUP_NAME:
        return True
    if str(meta.get("kind") or "") == "system":
        return True
    return str(meta.get("id") or "") in SYSTEM_TOOL_IDS


def get_tools_by_group(group_name: str) -> List[Dict[str, Any]]:
    return [t for t in TOOL_REGISTRY.values() if t.get("group") == group_name]


def default_params(tool_id: str) -> Dict[str, Any]:
    try:
        meta = get_tool(tool_id)
    except KeyError:
        return {}
    return {p["key"]: p.get("default") for p in meta.get("params", [])}


def kind_of(meta: Dict[str, Any]) -> str:
    kind = meta.get("kind")
    if kind:
        return kind
    if meta.get("group") == "系统":
        return KIND_PROCESS
    if meta.get("group") in ("YOLO工具", "Paddle工具") and meta.get(
        "category"
    ) in ("检测", "分割", "分类", "关键点", "OCR"):
        return KIND_INFER
    return KIND_ANNOTATE
