"""项目与流程模板：新建项目时一键带出任务类型、标签与典型流程节点。"""
from __future__ import annotations

from typing import Any, Dict, List

from backend.services.pipeline_service import normalize_pipeline

PROJECT_TEMPLATES: List[Dict[str, Any]] = [
    {
        "id": "blank",
        "name": "空白项目",
        "description": "仅创建项目目录与默认标签，流程自行搭建。",
        "task_type": "yolo_detect",
        "labels": ["object"],
        "tools": [],
        "params": {},
    },
    {
        "id": "yolo_detect",
        "name": "YOLO 目标检测",
        "description": "加载图片 → 人工标注 → 导出 YOLO 检测数据集",
        "task_type": "yolo_detect",
        "labels": ["object"],
        "tools": ["image_loader", "manual_label", "export_dataset"],
        "params": {"export_dataset": {"format": "yolo_det"}},
    },
    {
        "id": "yolo_seg",
        "name": "YOLO 实例分割",
        "description": "加载图片 → 人工标注（多边形/画笔） → 导出 YOLO 分割数据集",
        "task_type": "yolo_seg",
        "labels": ["object"],
        "tools": ["image_loader", "manual_label", "export_dataset"],
        "params": {"export_dataset": {"format": "yolo_seg"}},
    },
    {
        "id": "yolo_obb",
        "name": "YOLO 旋转框（OBB）",
        "description": "加载图片 → 人工标注（OBB 旋转框） → 导出 YOLO OBB 数据集",
        "task_type": "yolo_obb",
        "labels": ["object"],
        "tools": ["image_loader", "manual_label", "export_dataset"],
        "params": {"export_dataset": {"format": "yolo_obb"}},
    },
    {
        "id": "yolo_pose",
        "name": "YOLO 姿态关键点",
        "description": "加载图片 → 人工标注（关键点） → 导出 YOLO Pose 数据集",
        "task_type": "yolo_pose",
        "labels": ["person"],
        "tools": ["image_loader", "manual_label", "export_dataset"],
        "params": {"export_dataset": {"format": "yolo_pose"}},
    },
    {
        "id": "yolo_cls",
        "name": "YOLO 图像分类",
        "description": "加载图片 → 人工标注（图像分类） → 导出 YOLO Classify 数据集",
        "task_type": "yolo_cls",
        "labels": ["class_a", "class_b"],
        "tools": ["image_loader", "manual_label", "export_dataset"],
        "params": {"export_dataset": {"format": "yolo_cls"}},
    },
    {
        "id": "ocr",
        "name": "OCR 文本标注（PaddleOCR）",
        "description": "加载图片 → OCR 四点文本标注 → 导出 PaddleOCR 数据集",
        "task_type": "paddleocr_det",
        "labels": ["object"],
        "tools": ["image_loader", "ocr_label", "export_dataset"],
        "params": {"export_dataset": {"format": "paddleocr_det"}},
    },
]

_TEMPLATE_MAP: Dict[str, Dict[str, Any]] = {t["id"]: t for t in PROJECT_TEMPLATES}


def list_templates() -> List[Dict[str, Any]]:
    return [
        {
            "id": t["id"],
            "name": t["name"],
            "description": t["description"],
            "task_type": t["task_type"],
            "labels": list(t.get("labels") or []),
            "tools": list(t.get("tools") or []),
        }
        for t in PROJECT_TEMPLATES
    ]


def get_template(template_id: str) -> Dict[str, Any]:
    key = str(template_id or "").strip()
    if key not in _TEMPLATE_MAP:
        raise KeyError(f"未知项目模板：{template_id}")
    return _TEMPLATE_MAP[key]


def build_template_pipeline(template: Dict[str, Any]) -> Dict[str, Any]:
    nodes = []
    params_all = template.get("params") or {}
    for idx, tool_id in enumerate(template.get("tools") or []):
        nodes.append({
            "id": f"n{idx + 1}",
            "tool_id": tool_id,
            "params": dict(params_all.get(tool_id) or {}),
            "level": idx,
            "order": 0,
        })
    links = [
        {"from": f"n{idx + 1}", "to": f"n{idx + 2}"}
        for idx in range(len(nodes) - 1)
    ]
    return normalize_pipeline({
        "schema_version": 3,
        "nodes": nodes,
        "links": links,
    })
