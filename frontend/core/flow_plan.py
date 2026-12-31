"""流程执行计划辅助（纯函数，便于测试与前后端语义一致）。

执行语义：**串行**——按 (level, order) 排序依次执行；
同层节点仅表示并列展示，仍按从左到右顺序串行执行。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

DEFAULT_BRANCH = "default"


def node_order_key(node: Dict[str, Any]) -> tuple:
    return (
        int(node.get("level", 0) or 0),
        int(node.get("order", 0) or 0),
        str(node.get("id") or ""),
    )


def sort_nodes(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按串行执行顺序排序：层级从上到下，同层从左到右。"""
    return sorted(
        [n for n in (nodes or []) if isinstance(n, dict)],
        key=node_order_key,
    )


def select_execution_nodes(
    nodes: List[Dict[str, Any]],
    mode: str = "all",
    target_node_id: str = "",
) -> List[Dict[str, Any]]:
    """按执行模式选择要串行执行的节点。

    - all：执行全部节点；
    - single：仅执行目标节点；
    - to_node：按串行顺序执行到目标节点（包含目标节点）。
    """
    ordered = sort_nodes(nodes)
    mode = str(mode or "all")
    target = str(target_node_id or "")
    if mode == "single":
        return [n for n in ordered if str(n.get("id") or "") == target][:1]
    if mode == "to_node":
        for idx, node in enumerate(ordered):
            if str(node.get("id") or "") == target:
                return ordered[: idx + 1]
        return []
    return ordered


def branch_of(node: Dict[str, Any]) -> str:
    return str(node.get("branch_id") or DEFAULT_BRANCH)


def branch_node_ids(nodes: List[Dict[str, Any]], branch_id: str) -> List[str]:
    target = str(branch_id or DEFAULT_BRANCH)
    return [
        str(n.get("id") or "")
        for n in sort_nodes(nodes)
        if str(n.get("id") or "") and branch_of(n) == target
    ]


def downstream_node_ids(
    nodes: List[Dict[str, Any]], changed_node_id: str
) -> List[str]:
    """返回同一分支中位于该节点之后（层级/顺序更大）的下游节点 id。"""
    ordered = sort_nodes(nodes)
    changed_id = str(changed_node_id or "")
    target = next(
        (n for n in ordered if str(n.get("id") or "") == changed_id), None
    )
    if target is None:
        return []
    target_branch = branch_of(target)
    target_pos = node_order_key(target)
    return [
        str(n.get("id") or "")
        for n in ordered
        if branch_of(n) == target_branch
        and node_order_key(n) > target_pos
        and str(n.get("id") or "")
    ]


def preprocess_nodes_of_branches(
    nodes: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """按分支归组预处理节点（保持串行顺序）。"""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for node in sort_nodes(nodes):
        tool_id = str(node.get("tool_id") or "")
        if not tool_id.startswith("preprocess_"):
            continue
        out.setdefault(branch_of(node), []).append(node)
    return out
