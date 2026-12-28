"""工具注册表 API 路由。"""
from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter

from backend.tools_registry import TOOL_GROUPS, TOOL_REGISTRY, get_tool, kind_of
from backend.services.templates import list_templates

router = APIRouter(prefix="/api/tools", tags=["tools"])


@router.get("/groups")
def list_groups() -> List[Dict[str, Any]]:
    return TOOL_GROUPS


@router.get("/registry")
def list_registry() -> Dict[str, Dict[str, Any]]:
    return TOOL_REGISTRY


@router.get("/templates")
def list_project_templates() -> List[Dict[str, Any]]:
    return list_templates()


@router.get("/{tool_id}")
def get_tool_info(tool_id: str) -> Dict[str, Any]:
    return get_tool(tool_id)


@router.get("/{tool_id}/kind")
def get_tool_kind(tool_id: str) -> Dict[str, str]:
    meta = get_tool(tool_id)
    return {"kind": kind_of(meta)}