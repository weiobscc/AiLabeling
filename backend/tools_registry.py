"""工具/节点注册表 —— 单一数据源。

每个节点描述符包含：
    id/name/group/category/kind/description/dependencies
    params: 右侧参数面板 schema（{key,label,type,default,...}）
    env: 依赖环境分组（common / others/yolo / others/paddleocr / cuda）
    page: 前端工作区页面标识
"""
from __future__ import annotations

from typing import Any, Dict, List

TOOL_GROUPS: List[Dict[str, Any]] = [
    {
        "name": "通用工具",
        "icon": "🛠",
        "description": "与算法框架无关的基础标注工具",
    },
    {
        "name": "预处理工具",
        "icon": "🧰",
        "description": "传统图像预处理：缩放、旋转、灰度、去噪、亮度",
    },
    {
        "name": "YOLO工具",
        "icon": "🎯",
        "description": "基于 YOLO 系列算法的标注/推理/训练工具",
    },
    {
        "name": "Paddle工具",
        "icon": "🐳",
        "description": "基于 PaddlePaddle 生态的 OCR 标注/推理/训练工具",
    },
]

KIND_SOURCE = "source"
KIND_PROCESS = "process"
KIND_PREPROCESS = "preprocess"
KIND_ANNOTATE = "annotate"
KIND_INFER = "infer"
KIND_EXPORT = "export"
KIND_TRAIN = "train"

TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "image_loader": {
        "id": "image_loader",
        "name": "加载图片",
        "group": "通用工具",
        "category": "数据源",
        "kind": KIND_SOURCE,
        "page": "source",
        "env": "common",
        "description": "选择文件夹作为数据源，扫描其中的图片供流程内所有标注 / 推理工具共享。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "folder", "label": "图片文件夹", "type": "path", "default": ""},
            {"key": "recursive", "label": "递归子目录", "type": "bool", "default": True},
        ],
    },
    "rect_label": {
        "id": "rect_label",
        "name": "矩形框标注",
        "group": "通用工具",
        "category": "基础标注",
        "kind": KIND_ANNOTATE,
        "page": "annotate_rect",
        "env": "common",
        "produces": ["rect"],
        "interactive": True,
        "description": "通过拖拽绘制矩形标注框。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "label", "label": "默认标签", "type": "str", "default": "object"},
            {"key": "line_width", "label": "线宽", "type": "int", "default": 2, "min": 1, "max": 10},
        ],
    },
    "polygon_label": {
        "id": "polygon_label",
        "name": "多边形标注",
        "group": "通用工具",
        "category": "基础标注",
        "kind": KIND_ANNOTATE,
        "page": "annotate_rect",
        "env": "common",
        "produces": ["poly"],
        "interactive": True,
        "description": "逐点绘制多边形轮廓，适用于实例分割标注。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "label", "label": "默认标签", "type": "str", "default": "object"},
        ],
    },
    "ocr_label": {
        "id": "ocr_label",
        "name": "OCR文本标注",
        "group": "Paddle工具",
        "category": "OCR",
        "kind": KIND_ANNOTATE,
        "page": "ocr_label",
        "env": "others/paddleocr",
        "produces": ["ocr_quad"],
        "interactive": True,
        "description": "四点框选文本区域并录入识别文本（文本即标注内容）。",
        "dependencies": ["tool_base"],
        "params": [],
    },
    "preprocess_resize": {
        "id": "preprocess_resize",
        "name": "图像缩放",
        "group": "预处理工具",
        "category": "几何变换",
        "kind": KIND_PREPROCESS,
        "page": "preprocess",
        "env": "common",
        "description": "按目标宽高缩放图像（可选保持比例），生成派生图。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "width", "label": "目标宽度", "type": "int", "default": 640, "min": 1, "max": 8192},
            {"key": "height", "label": "目标高度", "type": "int", "default": 640, "min": 1, "max": 8192},
            {"key": "keep_ratio", "label": "保持比例", "type": "bool", "default": True},
        ],
    },
    "preprocess_rotate": {
        "id": "preprocess_rotate",
        "name": "图像旋转",
        "group": "预处理工具",
        "category": "几何变换",
        "kind": KIND_PREPROCESS,
        "page": "preprocess",
        "env": "common",
        "description": "按角度旋转图像（可用于 OCR 倾斜矫正），生成派生图。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "angle", "label": "旋转角度", "type": "float", "default": 0.0, "min": -180.0, "max": 180.0},
            {"key": "expand", "label": "扩展画布", "type": "bool", "default": True},
        ],
    },
    "preprocess_gray": {
        "id": "preprocess_gray",
        "name": "灰度化",
        "group": "预处理工具",
        "category": "颜色变换",
        "kind": KIND_PREPROCESS,
        "page": "preprocess",
        "env": "common",
        "description": "将图像转换为灰度图，生成派生图。",
        "dependencies": ["tool_base"],
        "params": [],
    },
    "preprocess_denoise": {
        "id": "preprocess_denoise",
        "name": "中值去噪",
        "group": "预处理工具",
        "category": "滤波",
        "kind": KIND_PREPROCESS,
        "page": "preprocess",
        "env": "common",
        "description": "使用中值滤波去除噪点，生成派生图。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "size", "label": "滤波核(奇数)", "type": "int", "default": 3, "min": 3, "max": 9},
        ],
    },
    "preprocess_brightness": {
        "id": "preprocess_brightness",
        "name": "亮度调整",
        "group": "预处理工具",
        "category": "颜色变换",
        "kind": KIND_PREPROCESS,
        "page": "preprocess",
        "env": "common",
        "description": "调整图像亮度，生成派生图。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "factor", "label": "亮度系数", "type": "float", "default": 1.2, "min": 0.1, "max": 3.0},
        ],
    },
    "export_yolo": {
        "id": "export_yolo",
        "name": "生成数据集",
        "group": "通用工具",
        "category": "导出",
        "kind": KIND_EXPORT,
        "page": "export",
        "env": "common",
        "consumes": ["rect", "poly", "ocr_quad", "obb", "keypoint", "cls"],
        "description": "把已标注样本导出为标准数据集（YOLO / COCO：检测、分割、OBB、姿态、分类、训练/验证划分和预处理图导出）。",
        "dependencies": ["tool_base"],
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
        "id": "export_paddleocr",
        "name": "导出OCR数据集",
        "group": "Paddle工具",
        "category": "导出",
        "kind": KIND_EXPORT,
        "page": "export",
        "env": "common",
        "consumes": ["ocr_quad"],
        "description": "把 OCR 标注导出为 PaddleOCR 检测/识别格式数据集。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "mode", "label": "导出模式", "type": "combo", "default": "det",
             "options": ["det", "rec"]},
            {"key": "output_dir", "label": "输出目录", "type": "str", "default": ""},
            {"key": "include_auto", "label": "包含AI预标注", "type": "bool", "default": False},
            {"key": "copy_images", "label": "复制图片", "type": "bool", "default": True},
        ],
    },
    "yolo_detect": {
        "id": "yolo_detect",
        "name": "目标检测",
        "group": "YOLO工具",
        "category": "检测",
        "kind": KIND_INFER,
        "page": "detect",
        "env": "others/yolo",
        "produces": ["rect"],
        "description": "使用 YOLO 模型自动检测图像中的目标（未安装 YOLO 环境时使用 Mock 引擎演示）。",
        "dependencies": ["tool_base", "yolo_engine"],
        "params": [
            {"key": "model", "label": "模型", "type": "combo",
             "default": "yolov8n", "options": ["yolov8n", "yolov8s", "yolov8m", "yolov8l"]},
            {"key": "conf", "label": "置信度阈值", "type": "float", "default": 0.45, "min": 0.0, "max": 1.0},
            {"key": "iou", "label": "IoU 阈值", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0},
        ],
    },
    "paddleocr_detect": {
        "id": "paddleocr_detect",
        "name": "OCR识别",
        "group": "Paddle工具",
        "category": "OCR",
        "kind": KIND_INFER,
        "page": "detect",
        "env": "others/paddleocr",
        "produces": ["ocr_quad"],
        "description": "使用 PaddleOCR 自动识别文本区域（未安装环境时使用 Mock 引擎演示）。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "model", "label": "模型", "type": "combo",
             "default": "PP-OCRv5", "options": ["PP-OCRv4", "PP-OCRv5"]},
            {"key": "conf", "label": "置信度阈值", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0},
        ],
    },
    "yolo_segment": {
        "id": "yolo_segment",
        "name": "实例分割",
        "group": "YOLO工具",
        "category": "分割",
        "kind": KIND_INFER,
        "env": "others/yolo",
        "dependencies": ["tool_base", "yolo_engine"],
        "params": [],
    },
    "yolo_classify": {
        "id": "yolo_classify",
        "name": "图像分类",
        "group": "YOLO工具",
        "category": "分类",
        "kind": KIND_INFER,
        "env": "others/yolo",
        "dependencies": ["tool_base", "yolo_engine"],
        "params": [],
    },
    "yolo_pose": {
        "id": "yolo_pose",
        "name": "姿态估计",
        "group": "YOLO工具",
        "category": "关键点",
        "kind": KIND_INFER,
        "env": "others/yolo",
        "dependencies": ["tool_base", "yolo_engine"],
        "params": [],
    },
    "yolo_obb": {
        "id": "yolo_obb",
        "name": "旋转框检测",
        "group": "YOLO工具",
        "category": "检测",
        "kind": KIND_INFER,
        "env": "others/yolo",
        "dependencies": ["tool_base", "yolo_engine"],
        "params": [],
    },
    "train_yolo": {
        "id": "train_yolo",
        "name": "YOLO训练",
        "group": "YOLO工具",
        "category": "训练",
        "kind": KIND_TRAIN,
        "page": "train",
        "env": "others/yolo",
        "description": "选择标注数据集并加入训练池，由训练队列执行。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "model", "label": "基础模型", "type": "combo",
             "default": "yolov8n", "options": ["yolov8n", "yolov8s", "yolov8m", "yolov8l"]},
            {"key": "epochs", "label": "训练轮数", "type": "int", "default": 100, "min": 1, "max": 1000},
            {"key": "imgsz", "label": "输入尺寸", "type": "int", "default": 640, "min": 32, "max": 2048},
            {"key": "batch", "label": "批次大小", "type": "int", "default": 16, "min": 1, "max": 256},
        ],
    },
    "train_paddleocr": {
        "id": "train_paddleocr",
        "name": "PaddleOCR训练",
        "group": "Paddle工具",
        "category": "训练",
        "kind": KIND_TRAIN,
        "page": "train",
        "env": "others/paddleocr",
        "description": "选择 OCR 数据集并加入训练池，由训练队列执行。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "model", "label": "基础模型", "type": "combo",
             "default": "PP-OCRv5", "options": ["PP-OCRv4", "PP-OCRv5"]},
            {"key": "epochs", "label": "训练轮数", "type": "int", "default": 100, "min": 1, "max": 1000},
            {"key": "batch", "label": "批次大小", "type": "int", "default": 8, "min": 1, "max": 256},
        ],
    },
    "tool_base": {
        "id": "tool_base",
        "name": "工具基类",
        "group": "系统",
        "category": "基座",
        "env": "common",
        "description": "标注工具基座框架",
        "dependencies": [],
        "params": [],
    },
    "yolo_engine": {
        "id": "yolo_engine",
        "name": "YOLO 引擎",
        "group": "系统",
        "category": "引擎",
        "env": "others/yolo",
        "description": "YOLO 推理引擎",
        "dependencies": ["tool_base"],
        "params": [],
    },
}


def get_tool(tool_id: str) -> Dict[str, Any]:
    return TOOL_REGISTRY[tool_id]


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


def default_params(tool_id: str) -> Dict[str, Any]:
    """返回工具参数的默认值字典。"""
    meta = TOOL_REGISTRY.get(tool_id)
    if not meta:
        return {}
    return {p["key"]: p.get("default") for p in meta.get("params", [])}
