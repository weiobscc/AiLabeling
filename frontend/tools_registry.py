"""前端工具注册表 —— 本地缓存，启动时从后端同步。"""
from __future__ import annotations

from typing import Any, Dict, List

from frontend.api_client import get_api_client

TOOL_GROUPS: List[Dict[str, Any]] = []
TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {}

KIND_SOURCE = "source"
KIND_PROCESS = "process"
KIND_ANNOTATE = "annotate"
KIND_INFER = "infer"
KIND_EXPORT = "export"

_inited = False


def init_from_api() -> None:
    global _inited, TOOL_GROUPS, TOOL_REGISTRY
    if _inited:
        return
    try:
        api = get_api_client()
        TOOL_GROUPS = api.list_tool_groups()
        TOOL_REGISTRY = api.list_tool_registry()
        _inited = True
    except Exception:
        _load_defaults()


def _load_defaults() -> None:
    global TOOL_GROUPS, TOOL_REGISTRY
    TOOL_GROUPS = [
        {"name": "通用工具", "icon": "🛠", "description": "与算法框架无关的基础标注工具"},
        {"name": "YOLO工具", "icon": "🎯", "description": "基于 YOLO 系列算法的标注/推理工具"},
        {"name": "Paddle工具", "icon": "🐳", "description": "基于 PaddlePaddle 生态的标注/推理工具"},
    ]
    TOOL_REGISTRY = {
        "image_loader": {
            "id": "image_loader", "name": "加载图片", "group": "通用工具",
            "category": "数据源", "kind": KIND_SOURCE,
            "description": "选择文件夹作为数据源",
        },
        "rect_label": {
            "id": "rect_label", "name": "矩形框标注", "group": "通用工具",
            "category": "基础标注", "kind": KIND_ANNOTATE,
            "description": "拖拽绘制矩形标注框",
        },
        "polygon_label": {
            "id": "polygon_label", "name": "多边形标注", "group": "通用工具",
            "category": "基础标注", "kind": KIND_ANNOTATE,
            "description": "逐点绘制多边形标注",
        },
        "export_yolo": {
            "id": "export_yolo", "name": "生成数据集", "group": "通用工具",
            "category": "导出", "kind": KIND_EXPORT,
            "description": "导出为 YOLO 检测格式数据集",
        },
        "yolo_detect": {
            "id": "yolo_detect", "name": "目标检测", "group": "YOLO工具",
            "category": "检测", "kind": KIND_INFER,
            "description": "使用 YOLO 模型自动检测目标",
        },
        "yolo_segment": {
            "id": "yolo_segment", "name": "实例分割", "group": "YOLO工具",
            "category": "分割", "kind": KIND_INFER,
            "description": "YOLO 实例分割",
        },
        "yolo_classify": {
            "id": "yolo_classify", "name": "图像分类", "group": "YOLO工具",
            "category": "分类", "kind": KIND_INFER,
            "description": "YOLO 图像分类",
        },
        "tool_base": {
            "id": "tool_base", "name": "工具基类", "group": "系统",
            "category": "基座", "kind": KIND_PROCESS,
            "description": "标注工具基座框架",
        },
        "yolo_engine": {
            "id": "yolo_engine", "name": "YOLO 引擎", "group": "系统",
            "category": "引擎", "kind": KIND_PROCESS,
            "description": "YOLO 推理引擎",
        },
    }


def get_tool(tool_id: str) -> Dict[str, Any]:
    return TOOL_REGISTRY[tool_id]


def get_tools_by_group(group_name: str) -> List[Dict[str, Any]]:
    return [t for t in TOOL_REGISTRY.values() if t.get("group") == group_name]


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