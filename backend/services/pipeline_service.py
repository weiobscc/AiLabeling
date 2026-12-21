"""流程节点（pipeline_json）校验与规范化。"""
from __future__ import annotations

from typing import Any, Dict, List

from backend.tools_registry import TOOL_REGISTRY, default_params

EMPTY_PIPELINE: Dict[str, Any] = {"schema_version": 1, "nodes": []}


def normalize_pipeline(pipeline: Any) -> Dict[str, Any]:
    """校验并补齐节点默认参数，返回标准结构。

    结构：{"schema_version": 1, "nodes": [
        {"id": "n1", "tool_id": "...", "params": {...}, "level": 0, "order": 0}
    ]}
    """
    if not pipeline:
        return {"schema_version": 1, "nodes": []}
    if not isinstance(pipeline, dict):
        raise ValueError("pipeline 必须是对象")
    raw_nodes = pipeline.get("nodes", [])
    if not isinstance(raw_nodes, list):
        raise ValueError("pipeline.nodes 必须是数组")

    nodes: List[Dict[str, Any]] = []
    seen_ids = set()
    for idx, raw in enumerate(raw_nodes):
        if not isinstance(raw, dict):
            raise ValueError(f"pipeline.nodes[{idx}] 必须是对象")
        tool_id = str(raw.get("tool_id", "") or "")
        if tool_id not in TOOL_REGISTRY:
            raise ValueError(f"未知工具节点: {tool_id}")
        node_id = str(raw.get("id") or f"n{idx + 1}")
        if node_id in seen_ids:
            raise ValueError(f"节点 id 重复: {node_id}")
        seen_ids.add(node_id)

        params = dict(default_params(tool_id))
        incoming = raw.get("params")
        if isinstance(incoming, dict):
            params.update(incoming)
        nodes.append({
            "id": node_id,
            "tool_id": tool_id,
            "params": params,
            "level": int(raw.get("level", idx)),
            "order": int(raw.get("order", 0)),
        })

    return {
        "schema_version": int(pipeline.get("schema_version", 1) or 1),
        "nodes": nodes,
    }


def pipeline_from_tools(tool_ids: List[str]) -> Dict[str, Any]:
    """兼容旧版 tool_ids 列表，转换为节点流程。"""
    nodes = []
    for idx, tool_id in enumerate(tool_ids or []):
        if tool_id not in TOOL_REGISTRY:
            continue
        nodes.append({
            "id": f"n{idx + 1}",
            "tool_id": tool_id,
            "params": default_params(tool_id),
            "level": idx,
            "order": 0,
        })
    return {"schema_version": 1, "nodes": nodes}


def pipeline_tool_ids(pipeline: Dict[str, Any]) -> List[str]:
    nodes = pipeline.get("nodes", []) if isinstance(pipeline, dict) else []
    ordered = sorted(nodes, key=lambda n: (int(n.get("level", 0)), int(n.get("order", 0))))
    return [n.get("tool_id", "") for n in ordered if n.get("tool_id")]
