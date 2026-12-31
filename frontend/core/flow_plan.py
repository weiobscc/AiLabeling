"""流程执行计划辅助（单流程，执行语义为按 (level, order) 串行）。"""
from __future__ import annotations

from typing import Any, Dict, List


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


def downstream_node_ids(
    nodes: List[Dict[str, Any]], changed_node_id: str
) -> List[str]:
    """返回串行顺序中位于该节点之后的节点 id。"""
    ordered = sort_nodes(nodes)
    changed_id = str(changed_node_id or "")
    target = next(
        (n for n in ordered if str(n.get("id") or "") == changed_id), None
    )
    if target is None:
        return []
    target_pos = node_order_key(target)
    return [
        str(n.get("id") or "")
        for n in ordered
        if node_order_key(n) > target_pos and str(n.get("id") or "")
    ]
