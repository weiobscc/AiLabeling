"""流程节点（pipeline_json）校验与规范化。

流程支持多条独立分支：
    {"schema_version": 2,
     "branches": [{"id": "default", "name": "默认分支", "labels": []}],
     "nodes": [{"id": "n1", "tool_id": "...", "params": {...},
                "level": 0, "order": 0, "branch_id": "default"}]}
分支拥有各自独立的预处理链、标注集（annotations.branch_id）与导出配置；
旧版流程（无 branches / branch_id）自动归入默认分支 default。
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from backend.tools_registry import TOOL_REGISTRY, default_params

DEFAULT_BRANCH_ID = "default"
DEFAULT_BRANCH_NAME = "默认分支"
EMPTY_PIPELINE: Dict[str, Any] = {
    "schema_version": 2,
    "branches": [{"id": DEFAULT_BRANCH_ID, "name": DEFAULT_BRANCH_NAME, "labels": []}],
    "nodes": [],
}


def _clean_branch(raw: Any, fallback_id: str = "") -> Dict[str, Any]:
    data = raw if isinstance(raw, dict) else {}
    branch_id = str(data.get("id") or fallback_id or "").strip() or DEFAULT_BRANCH_ID
    name = str(data.get("name") or "").strip() or (
        DEFAULT_BRANCH_NAME if branch_id == DEFAULT_BRANCH_ID else branch_id
    )
    raw_labels = data.get("labels")
    labels: List[str] = []
    if isinstance(raw_labels, list):
        for lb in raw_labels:
            text = str(lb or "").strip()
            if text and text not in labels:
                labels.append(text)
    return {"id": branch_id, "name": name, "labels": labels}


def new_branch_id(existing: List[Dict[str, Any]], name: str = "") -> str:
    """生成不与现有分支冲突的稳定分支 id（如 branch_2 / b2）。"""
    used = {str(b.get("id") or "") for b in existing or []}
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(name or "").strip()).strip("-").lower()
    if slug and slug not in used and slug != DEFAULT_BRANCH_ID:
        return slug
    idx = len(used)
    while True:
        candidate = f"branch_{idx}"
        if candidate not in used:
            return candidate
        idx += 1


def _normalize_branches(raw_branches: Any) -> List[Dict[str, Any]]:
    branches: List[Dict[str, Any]] = [
        {"id": DEFAULT_BRANCH_ID, "name": DEFAULT_BRANCH_NAME, "labels": []}
    ]
    seen = {DEFAULT_BRANCH_ID}
    if isinstance(raw_branches, list):
        for raw in raw_branches:
            branch = _clean_branch(raw)
            if branch["id"] in seen:
                continue
            seen.add(branch["id"])
            branches.append(branch)
    return branches


def normalize_pipeline(pipeline: Any) -> Dict[str, Any]:
    """校验并补齐节点默认参数与分支信息，返回标准结构。"""
    if not pipeline:
        return {
            "schema_version": 2,
            "branches": _normalize_branches([]),
            "nodes": [],
        }
    if not isinstance(pipeline, dict):
        raise ValueError("pipeline 必须是对象")
    raw_nodes = pipeline.get("nodes", [])
    if not isinstance(raw_nodes, list):
        raise ValueError("pipeline.nodes 必须是数组")

    branches = _normalize_branches(pipeline.get("branches"))
    branch_ids = {b["id"] for b in branches}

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

        branch_id = str(raw.get("branch_id") or "").strip() or DEFAULT_BRANCH_ID
        if branch_id not in branch_ids:
            branches.append(_clean_branch({}, branch_id))
            branch_ids.add(branch_id)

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
            "branch_id": branch_id,
        })

    return {
        "schema_version": 2,
        "branches": branches,
        "nodes": nodes,
    }


def pipeline_from_tools(tool_ids: List[str]) -> Dict[str, Any]:
    """兼容旧版 tool_ids 列表，转换为默认分支的节点流程。"""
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
            "branch_id": DEFAULT_BRANCH_ID,
        })
    return normalize_pipeline({"schema_version": 2, "nodes": nodes})


def pipeline_tool_ids(pipeline: Dict[str, Any]) -> List[str]:
    nodes = pipeline.get("nodes", []) if isinstance(pipeline, dict) else []
    ordered = sorted(nodes, key=lambda n: (int(n.get("level", 0)), int(n.get("order", 0))))
    return [n.get("tool_id", "") for n in ordered if n.get("tool_id")]


def pipeline_branches(pipeline: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(pipeline, dict):
        return _normalize_branches(None)
    return _normalize_branches(pipeline.get("branches"))


def branch_config(pipeline: Dict[str, Any], branch_id: str) -> Dict[str, Any]:
    target = str(branch_id or DEFAULT_BRANCH_ID)
    for branch in pipeline_branches(pipeline):
        if branch["id"] == target:
            return branch
    return _clean_branch({}, target)


def branch_of_node(pipeline: Dict[str, Any], node_id: str) -> str:
    nodes = pipeline.get("nodes", []) if isinstance(pipeline, dict) else []
    for node in nodes:
        if isinstance(node, dict) and str(node.get("id") or "") == node_id:
            return str(node.get("branch_id") or DEFAULT_BRANCH_ID)
    return DEFAULT_BRANCH_ID


def branch_ids(pipeline: Dict[str, Any]) -> List[str]:
    return [b["id"] for b in pipeline_branches(pipeline)]
