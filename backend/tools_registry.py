"""工具注册表 —— 从 alg/tools_registry.py 迁移至后端。"""
from __future__ import annotations

from typing import Any, Dict, List

TOOL_GROUPS: List[Dict[str, Any]] = [
    {
        "name": "通用工具",
        "icon": "🛠",
        "description": "与算法框架无关的基础标注工具",
    },
    {
        "name": "YOLO工具",
        "icon": "🎯",
        "description": "基于 YOLO 系列算法的标注/推理工具",
    },
    {
        "name": "Paddle工具",
        "icon": "🐳",
        "description": "基于 PaddlePaddle 生态的标注/推理工具",
    },
]

KIND_SOURCE = "source"
KIND_PROCESS = "process"
KIND_ANNOTATE = "annotate"
KIND_INFER = "infer"
KIND_EXPORT = "export"

TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "image_loader": {
        "id": "image_loader",
        "name": "加载图片",
        "group": "通用工具",
        "category": "数据源",
        "kind": KIND_SOURCE,
        "description": "选择文件夹作为数据源，扫描其中的图片供流程内所有标注 / 推理工具共享。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "folder", "label": "图片文件夹", "type": "str", "default": ""},
            {"key": "recursive", "label": "递归子目录", "type": "bool", "default": True},
        ],
    },
    "rect_label": {
        "id": "rect_label",
        "name": "矩形框标注",
        "group": "通用工具",
        "category": "基础标注",
        "kind": KIND_ANNOTATE,
        "produces": ["rect"],
        "interactive": True,
        "description": "通过拖拽绘制矩形标注框。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "label", "label": "默认标签", "type": "str", "default": "object"},
            {"key": "line_width", "label": "线宽", "type": "int", "default": 2},
        ],
    },
    "polygon_label": {
        "id": "polygon_label",
        "name": "多边形标注",
        "group": "通用工具",
        "category": "基础标注",
        "kind": KIND_ANNOTATE,
        "dependencies": ["tool_base"],
        "params": [],
    },
    "export_yolo": {
        "id": "export_yolo",
        "name": "生成数据集",
        "group": "通用工具",
        "category": "导出",
        "kind": KIND_EXPORT,
        "consumes": ["rect"],
        "description": "把已标注样本导出为 YOLO 检测格式数据集。",
        "dependencies": ["tool_base"],
        "params": [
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
        "produces": ["rect"],
        "description": "使用 YOLO 模型自动检测图像中的目标。",
        "dependencies": ["tool_base", "yolo_engine"],
        "params": [
            {"key": "model", "label": "模型", "type": "combo",
             "default": "yolov8n", "options": ["yolov8n", "yolov8s", "yolov8m", "yolov8l"]},
            {"key": "conf", "label": "置信度阈值", "type": "float", "default": 0.45},
            {"key": "iou", "label": "IoU 阈值", "type": "float", "default": 0.5},
        ],
    },
    "yolo_segment": {
        "id": "yolo_segment",
        "name": "实例分割",
        "group": "YOLO工具",
        "category": "分割",
        "kind": KIND_INFER,
        "dependencies": ["tool_base", "yolo_engine"],
        "params": [],
    },
    "yolo_classify": {
        "id": "yolo_classify",
        "name": "图像分类",
        "group": "YOLO工具",
        "category": "分类",
        "kind": KIND_INFER,
        "dependencies": ["tool_base", "yolo_engine"],
        "params": [],
    },
    "yolo_pose": {
        "id": "yolo_pose",
        "name": "姿态估计",
        "group": "YOLO工具",
        "category": "关键点",
        "kind": KIND_INFER,
        "dependencies": ["tool_base", "yolo_engine"],
        "params": [],
    },
    "yolo_obb": {
        "id": "yolo_obb",
        "name": "旋转框检测",
        "group": "YOLO工具",
        "category": "检测",
        "kind": KIND_INFER,
        "dependencies": ["tool_base", "yolo_engine"],
        "params": [],
    },
    "tool_base": {
        "id": "tool_base",
        "name": "工具基类",
        "group": "系统",
        "category": "基座",
        "dependencies": [],
        "params": [],
    },
    "yolo_engine": {
        "id": "yolo_engine",
        "name": "YOLO 引擎",
        "group": "系统",
        "category": "引擎",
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