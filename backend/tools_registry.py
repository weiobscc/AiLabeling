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
KIND_MERGE = "merge"
KIND_TRAIN = "train"

# 统一「模型推理」节点的任务目录：任务 → 显示名 / Mock 输出标注类型 / 模型列表
INFERENCE_TASKS: Dict[str, Dict[str, Any]] = {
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
    model for _spec in INFERENCE_TASKS.values() for model in _spec["models"]
]


def inference_task_options() -> List[Dict[str, str]]:
    return [
        {"label": spec["label"], "value": task}
        for task, spec in INFERENCE_TASKS.items()
    ]


def inference_spec(task: str) -> Dict[str, Any]:
    if task not in INFERENCE_TASKS:
        raise KeyError(f"未知推理任务：{task}")
    return INFERENCE_TASKS[task]


def inference_default_model(task: str) -> str:
    return str(inference_spec(task)["models"][0])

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
    "manual_label": {
        "id": "manual_label",
        "name": "人工标注",
        "group": "通用工具",
        "category": "基础标注",
        "kind": KIND_ANNOTATE,
        "page": "annotate_rect",
        "env": "common",
        "produces": ["rect", "poly", "obb", "keypoint", "cls"],
        "interactive": True,
        "description": "统一人工标注工作台：画布工具条支持矩形、多边形、画笔/橡皮擦、OBB、关键点与图像分类。",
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
    "export_dataset": {
        "id": "export_dataset",
        "name": "导出数据集",
        "group": "通用工具",
        "category": "导出",
        "kind": KIND_EXPORT,
        "page": "export",
        "env": "common",
        "consumes": ["rect", "poly", "ocr_quad", "obb", "keypoint", "cls"],
        "description": "把已标注样本导出为标准数据集：YOLO / COCO（检测、分割、OBB、姿态、分类）与 PaddleOCR（det/rec），支持训练/验证划分、上游标注来源合并与预处理图导出。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "format", "label": "导出格式", "type": "combo", "default": "yolo_det",
             "options": ["yolo_det", "yolo_seg", "yolo_obb", "yolo_pose", "yolo_cls",
                         "coco_det", "coco_seg", "paddleocr_det", "paddleocr_rec"]},
            {"key": "merge_sources", "label": "合并上游来源为单个数据集", "type": "bool", "default": False},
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
    "merge_dataset": {
        "id": "merge_dataset",
        "name": "数据集合并",
        "group": "通用工具",
        "category": "数据集",
        "kind": KIND_MERGE,
        "page": "merge",
        "env": "common",
        "description": "把多份同类型的已导出数据集（YOLO/COCO/PaddleOCR）合并为一个标准数据集，输出可直接用于模型训练。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "dataset_paths", "label": "输入数据集目录", "type": "list_paths", "default": []},
            {"key": "output_dir", "label": "输出目录", "type": "str", "default": ""},
            {"key": "copy_images", "label": "复制图片", "type": "bool", "default": True},
            {"key": "class_strategy", "label": "类别合并策略", "type": "combo", "default": "union",
             "options": [
                 {"label": "按类别名合并并重映射", "value": "union"},
                 {"label": "类别必须完全一致", "value": "strict"},
             ]},
            {"key": "conflict_policy", "label": "重名文件处理", "type": "combo", "default": "rename",
             "options": [
                 {"label": "自动重命名", "value": "rename"},
                 {"label": "跳过", "value": "skip"},
                 {"label": "覆盖", "value": "overwrite"},
             ]},
            {"key": "split_policy", "label": "划分策略", "type": "combo", "default": "keep",
             "options": [
                 {"label": "保留源划分", "value": "keep"},
                 {"label": "合并后重新划分", "value": "resplit"},
             ]},
            {"key": "val_ratio", "label": "验证集比例", "type": "float", "default": 0.2, "min": 0.0, "max": 0.9},
            {"key": "test_ratio", "label": "测试集比例", "type": "float", "default": 0.0, "min": 0.0, "max": 0.9},
            {"key": "seed", "label": "划分随机种子", "type": "int", "default": 42, "min": 0, "max": 999999},
        ],
    },
    "model_infer": {
        "id": "model_infer",
        "name": "模型推理",
        "group": "通用工具",
        "category": "推理",
        "kind": KIND_INFER,
        "page": "detect",
        "env": "common",
        "produces": ["rect", "poly", "obb", "keypoint", "cls", "ocr_quad"],
        "interactive": True,
        "description": "统一模型推理预标注：选择任务与模型（目标检测/实例分割/旋转框/姿态/分类/OCR），未安装引擎时使用 Mock 演示，按任务输出对应类型标注。",
        "dependencies": ["tool_base"],
        "model_catalog": INFERENCE_TASKS,
        "params": [
            {"key": "task", "label": "任务类型", "type": "combo", "default": "detect",
             "options": inference_task_options()},
            {"key": "model", "label": "模型", "type": "combo",
             "default": "yolov8n", "options": _INFERENCE_MODEL_OPTIONS},
            {"key": "engine", "label": "推理引擎", "type": "combo", "default": "auto",
             "options": [
                 {"label": "自动（真实优先，缺失回退 Mock）", "value": "auto"},
                 {"label": "Mock（演示）", "value": "mock"},
             ]},
            {"key": "conf", "label": "置信度阈值", "type": "float", "default": 0.45, "min": 0.0, "max": 1.0},
            {"key": "iou", "label": "IoU 阈值", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0},
        ],
    },
    "model_train": {
        "id": "model_train",
        "name": "模型训练",
        "group": "通用工具",
        "category": "训练",
        "kind": KIND_TRAIN,
        "page": "train",
        "env": "common",
        "description": "选择训练框架（YOLO / PaddleOCR）、数据集与超参数，将训练任务加入训练池统一排队执行。",
        "dependencies": ["tool_base"],
        "params": [
            {"key": "framework", "label": "训练框架", "type": "combo", "default": "yolo",
             "options": [
                 {"label": "YOLO（Ultralytics）", "value": "yolo"},
                 {"label": "PaddleOCR", "value": "paddleocr"},
             ]},
            {"key": "model", "label": "基础模型", "type": "combo", "default": "yolov8n",
             "options": ["yolov8n", "yolov8s", "yolov8m", "yolov8l",
                         "PP-OCRv4", "PP-OCRv5"]},
            {"key": "epochs", "label": "训练轮数", "type": "int", "default": 100, "min": 1, "max": 1000},
            {"key": "imgsz", "label": "输入尺寸（YOLO）", "type": "int", "default": 640, "min": 32, "max": 2048},
            {"key": "batch", "label": "批次大小", "type": "int", "default": 16, "min": 1, "max": 256},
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


_TOOL_PORT_SPECS: Dict[str, tuple] = {
    "image_loader": ((), ("samples",)),
    "manual_label": (("samples",), ("annotations",)),
    "ocr_label": (("samples",), ("annotations",)),
    "model_infer": (("samples", "model"), ("annotations",)),
    "export_dataset": (("annotations",), ("dataset",)),
    "merge_dataset": (("dataset",), ("dataset",)),
    "model_train": (("dataset",), ("model",)),
}

for _tid, _meta in TOOL_REGISTRY.items():
    if _tid.startswith("preprocess_"):
        _inputs, _outputs = ("samples",), ("samples",)
    else:
        _inputs, _outputs = _TOOL_PORT_SPECS.get(_tid, ((), ()))
    _meta["inputs"] = list(_inputs)
    _meta["outputs"] = list(_outputs)


def tool_ports(tool_id: str) -> tuple:
    meta = TOOL_REGISTRY.get(str(tool_id or ""))
    if not meta:
        return (), ()
    return tuple(meta.get("inputs") or ()), tuple(meta.get("outputs") or ())


def annotation_output_tool(tool_id: str) -> bool:
    _inputs, outputs = tool_ports(tool_id)
    return "annotations" in outputs


def ports_compatible(src_tool_id: str, dst_tool_id: str) -> bool:
    _si, src_outputs = tool_ports(src_tool_id)
    dst_inputs, _do = tool_ports(dst_tool_id)
    return bool(set(src_outputs) & set(dst_inputs))
