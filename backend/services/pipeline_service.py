"""流程节点（pipeline_json）校验与规范化。

流程为单流程结构（schema_version = 3）：
    {"schema_version": 3,
     "nodes": [{"id": "n1", "tool_id": "...", "params": {...},
                "level": 0, "order": 0}],
     "links": [{"from": "n1", "to": "n2"}]}

节点之间通过显式 links 表达数据流；人工/OCR/推理节点在 params 中绑定
annotation_set_id 作为独立标注集合。流程结构不再包含项目级分支。
"""
from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.tools_registry import (
    TOOL_REGISTRY,
    annotation_output_tool,
    default_params,
    ports_compatible,
)


def new_annotation_set_id() -> str:
    return f"set_{uuid.uuid4().hex[:12]}"


EMPTY_PIPELINE: Dict[str, Any] = {
    "schema_version": 3,
    "nodes": [],
    "links": [],
}

# 旧版分散工具节点 → 合并后的统一工具节点（保持工具 id 兼容）
LEGACY_TOOL_IDS: Dict[str, str] = {
    "export_yolo": "export_dataset",
    "export_paddleocr": "export_dataset",
    "train_yolo": "model_train",
    "train_paddleocr": "model_train",
}


def migrate_legacy_node(tool_id: str, params: Any) -> tuple[str, Dict[str, Any]]:
    """旧工具节点 id/参数迁移到统一工具。"""
    data = dict(params) if isinstance(params, dict) else {}
    tid = str(tool_id or "")
    mapped = LEGACY_TOOL_IDS.get(tid, tid)
    if tid == "export_paddleocr":
        mode = str(data.pop("mode", "det") or "det").strip().lower()
        if mode not in ("det", "rec"):
            mode = "det"
        fmt = str(data.get("format") or "").strip()
        if not fmt.startswith("paddleocr"):
            data["format"] = f"paddleocr_{mode}"
    elif tid == "export_yolo" and not str(data.get("format") or "").strip():
        data["format"] = "yolo_det"
    elif tid == "train_yolo":
        data.setdefault("framework", "yolo")
    elif tid == "train_paddleocr":
        data.setdefault("framework", "paddleocr")
        data.pop("imgsz", None)
    return mapped, data


def normalize_pipeline(pipeline: Any) -> Dict[str, Any]:
    """校验并补齐节点默认参数、标注集绑定与显式关系连线。"""
    if not pipeline:
        return {"schema_version": 3, "nodes": [], "links": []}
    if not isinstance(pipeline, dict):
        raise ValueError("pipeline 必须是对象")
    raw_nodes = pipeline.get("nodes", [])
    if not isinstance(raw_nodes, list):
        raise ValueError("pipeline.nodes 必须是数组")

    nodes: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    node_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, raw in enumerate(raw_nodes):
        if not isinstance(raw, dict):
            raise ValueError(f"pipeline.nodes[{idx}] 必须是对象")
        raw_tool_id = str(raw.get("tool_id", "") or "")
        tool_id, migrated = migrate_legacy_node(raw_tool_id, raw.get("params"))
        if tool_id not in TOOL_REGISTRY:
            raise ValueError(f"未知工具节点: {raw_tool_id}")
        node_id = str(raw.get("id") or f"n{idx + 1}")
        if node_id in seen_ids:
            raise ValueError(f"节点 id 重复: {node_id}")
        seen_ids.add(node_id)

        params = dict(default_params(tool_id))
        params.update(migrated)
        if annotation_output_tool(tool_id):
            sid = str(
                raw.get("annotation_set_id")
                or params.get("annotation_set_id")
                or ""
            ).strip()
            params["annotation_set_id"] = sid or new_annotation_set_id()
        else:
            params.pop("annotation_set_id", None)
        node = {
            "id": node_id,
            "tool_id": tool_id,
            "params": params,
            "level": int(raw.get("level", idx)),
            "order": int(raw.get("order", 0)),
        }
        nodes.append(node)
        node_by_id[node_id] = node

    links: List[Dict[str, str]] = []
    raw_links = pipeline.get("links")
    if isinstance(raw_links, list):
        seen_links: Set[Tuple[str, str]] = set()
        for raw in raw_links:
            if isinstance(raw, dict):
                src = raw.get("from", raw.get("src", ""))
                dst = raw.get("to", raw.get("dst", ""))
            elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
                src, dst = raw[0], raw[1]
            else:
                continue
            src = str(src or "").strip()
            dst = str(dst or "").strip()
            if not src or not dst or src == dst:
                continue
            if src not in node_by_id or dst not in node_by_id:
                raise ValueError(f"关系连线节点不存在：{src} -> {dst}")
            if not ports_compatible(
                node_by_id[src]["tool_id"], node_by_id[dst]["tool_id"]
            ):
                raise ValueError(
                    f"关系连线类型不兼容：{src}({node_by_id[src]['tool_id']})"
                    f" -> {dst}({node_by_id[dst]['tool_id']})"
                )
            if (src, dst) in seen_links:
                continue
            seen_links.add((src, dst))
            links.append({"from": src, "to": dst})

    return {
        "schema_version": 3,
        "nodes": nodes,
        "links": links,
    }


def pipeline_from_tools(tool_ids: List[str]) -> Dict[str, Any]:
    """按工具顺序创建单流程节点（并串联兼容的连接）。"""
    nodes = []
    for idx, raw_tid in enumerate(tool_ids or []):
        tool_id, migrated = migrate_legacy_node(str(raw_tid or ""), {})
        if tool_id not in TOOL_REGISTRY:
            continue
        params = dict(default_params(tool_id))
        params.update(migrated)
        nodes.append({
            "id": f"n{idx + 1}",
            "tool_id": tool_id,
            "params": params,
            "level": idx,
            "order": 0,
        })
    links = []
    for i in range(len(nodes) - 1):
        a, b = nodes[i], nodes[i + 1]
        if ports_compatible(a["tool_id"], b["tool_id"]):
            links.append({"from": a["id"], "to": b["id"]})
    return normalize_pipeline({
        "schema_version": 3,
        "nodes": nodes,
        "links": links,
    })


def node_order_key(node: Dict[str, Any]) -> Tuple[int, int, int, str]:
    return (
        int(node.get("level", 0) or 0),
        int(node.get("order", 0) or 0),
        int(node.get("created_seq", 0) or 0),
        str(node.get("id") or ""),
    )


def pipeline_tool_ids(pipeline: Dict[str, Any]) -> List[str]:
    nodes = pipeline.get("nodes", []) if isinstance(pipeline, dict) else []
    ordered = sorted(
        nodes,
        key=lambda n: (
            int(n.get("level", 0) or 0),
            int(n.get("order", 0) or 0),
            str(n.get("id") or ""),
        ),
    )
    return [n.get("tool_id", "") for n in ordered if n.get("tool_id")]


def _node_map(pipeline: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not isinstance(pipeline, dict):
        return out
    for node in pipeline.get("nodes") or []:
        if isinstance(node, dict) and node.get("id"):
            out[str(node["id"])] = node
    return out


def _reverse_adjacency(pipeline: Dict[str, Any]) -> Dict[str, List[str]]:
    rev: Dict[str, List[str]] = {}
    if not isinstance(pipeline, dict):
        return rev
    for link in pipeline.get("links") or []:
        if not isinstance(link, dict):
            continue
        src = str(link.get("from") or "")
        dst = str(link.get("to") or "")
        if src and dst:
            rev.setdefault(dst, []).append(src)
    return rev


def upstream_node_ids(
    pipeline: Dict[str, Any], node_id: str, include_self: bool = False
) -> List[str]:
    """沿 links 向上游遍历返回祖先节点 id（去重，按流程顺序排列）。"""
    nodes = _node_map(pipeline)
    target = str(node_id or "")
    if target not in nodes:
        return []
    rev = _reverse_adjacency(pipeline)
    found: Set[str] = set()
    stack = list(rev.get(target, []))
    while stack:
        cur = stack.pop()
        if cur in found or cur == target or cur not in nodes:
            continue
        found.add(cur)
        stack.extend(rev.get(cur, []))
    if include_self:
        found.add(target)
    return sorted(
        found,
        key=lambda nid: (
            int(nodes[nid].get("level", 0) or 0),
            int(nodes[nid].get("order", 0) or 0),
            nid,
        ),
    )


def upstream_preprocess_ops(
    pipeline: Dict[str, Any], node_id: str, include_self: bool = False
) -> List[Tuple[str, Dict[str, Any]]]:
    """返回节点上游预处理链（按流程顺序），用于派生图计算。"""
    nodes = _node_map(pipeline)
    ids = upstream_node_ids(pipeline, node_id, include_self=include_self)
    ops: List[Tuple[str, Dict[str, Any]]] = []
    for nid in ids:
        node = nodes.get(nid)
        if not node:
            continue
        tool_id = str(node.get("tool_id") or "")
        if tool_id.startswith("preprocess_"):
            ops.append((tool_id, dict(node.get("params") or {})))
    return ops


def upstream_annotation_sources(
    pipeline: Dict[str, Any], export_node_id: str
) -> List[Dict[str, Any]]:
    """沿 links 收集导出节点可达的上游标注来源（标注集 + 对应预处理链）。"""
    nodes = _node_map(pipeline)
    ids = upstream_node_ids(pipeline, export_node_id)
    sources: List[Dict[str, Any]] = []
    seen_sets: Set[str] = set()
    for nid in ids:
        node = nodes.get(nid)
        if not node:
            continue
        tool_id = str(node.get("tool_id") or "")
        if not annotation_output_tool(tool_id):
            continue
        params = dict(node.get("params") or {})
        sid = str(params.get("annotation_set_id") or "").strip() or "default"
        if sid in seen_sets:
            continue
        seen_sets.add(sid)
        sources.append({
            "node_id": nid,
            "tool_id": tool_id,
            "name": str(params.get("name") or tool_id),
            "annotation_set_id": sid,
            "preprocess_ops": upstream_preprocess_ops(pipeline, nid),
        })
    return sources


def pipeline_annotation_sets(pipeline: Dict[str, Any]) -> List[Dict[str, Any]]:
    """返回流程节点绑定的全部标注集（用于同步 annotation_sets 元数据）。"""
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for node in (pipeline.get("nodes") or []) if isinstance(pipeline, dict) else []:
        if not isinstance(node, dict):
            continue
        tool_id = str(node.get("tool_id") or "")
        if not annotation_output_tool(tool_id):
            continue
        params = dict(node.get("params") or {})
        sid = str(params.get("annotation_set_id") or "").strip()
        if not sid or sid in seen:
            continue
        seen.add(sid)
        try:
            name = str(TOOL_REGISTRY[tool_id].get("name") or tool_id)
        except KeyError:
            name = tool_id
        out.append({"id": sid, "name": name})
    return out


def safe_set_folder(set_id: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(set_id or "default")).strip("_")
    return safe or "default"


def resolve_export_sources(
    pipeline: Dict[str, Any],
    node_id: str = "",
    source_set_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """解析导出使用的上游标注来源（标注集 + 该来源的预处理链）。

    优先显式 source_set_ids；其次沿 node_id 的 links 向上游遍历；否则回退流程中全部标注集。
    """
    nodes = _node_map(pipeline)
    requested = [str(s).strip() for s in (source_set_ids or []) if str(s).strip()]
    out: List[Dict[str, Any]] = []
    if requested:
        seen = set()
        for sid in requested:
            if sid in seen:
                continue
            seen.add(sid)
            matched = None
            for nid, node in nodes.items():
                if not annotation_output_tool(str(node.get("tool_id") or "")):
                    continue
                p_sid = str((node.get("params") or {}).get("annotation_set_id") or "").strip()
                if p_sid == sid:
                    matched = node
                    break
            out.append({
                "node_id": str(matched.get("id")) if matched else "",
                "tool_id": str(matched.get("tool_id")) if matched else "",
                "annotation_set_id": sid,
                "name": sid,
                "preprocess_ops": (
                    upstream_preprocess_ops(pipeline, str(matched.get("id")))
                    if matched else []
                ),
            })
        return out
    if node_id:
        direct = upstream_annotation_sources(pipeline, node_id)
        if direct:
            return direct
        return [{
            "node_id": "", "tool_id": "", "annotation_set_id": "default",
            "name": "default", "preprocess_ops": [],
        }]
    # 未指定来源且未指定节点：按默认标注集导出（API 兼容/直接调用）
    return [{
        "node_id": "", "tool_id": "", "annotation_set_id": "default",
        "name": "default", "preprocess_ops": [],
    }]
    seen = set()
    for nid in sorted(
        nodes,
        key=lambda n: (
            int(nodes[n].get("level", 0) or 0),
            int(nodes[n].get("order", 0) or 0),
            n,
        ),
    ):
        node = nodes[nid]
        tool_id = str(node.get("tool_id") or "")
        if not annotation_output_tool(tool_id):
            continue
        sid = str((node.get("params") or {}).get("annotation_set_id") or "").strip() or "default"
        if sid in seen:
            continue
        seen.add(sid)
        try:
            name = str(TOOL_REGISTRY[tool_id].get("name") or tool_id)
        except KeyError:
            name = tool_id
        out.append({
            "node_id": nid,
            "tool_id": tool_id,
            "annotation_set_id": sid,
            "name": name,
            "preprocess_ops": upstream_preprocess_ops(pipeline, nid),
        })
    return out or [{
        "node_id": "", "tool_id": "", "annotation_set_id": "default",
        "name": "default", "preprocess_ops": [],
    }]
