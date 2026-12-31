"""前端项目管理 —— 通过 API 代理后端操作。"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from frontend.api_client import get_api_client

INVALID_CHARS = ('\\', '/', ':', '*', '?', '"', '<', '>', '|')


def is_valid_name(name: str) -> bool:
    name = (name or "").strip()
    if not name or name in (".", ".."):
        return False
    return not any(ch in name for ch in INVALID_CHARS)


class ProjectManager:
    """通过后端 API 管理项目。"""

    def __init__(self) -> None:
        self.api = get_api_client()

    def list_projects(self) -> list:
        return self.api.list_projects()

    def exists(self, name: str) -> bool:
        projects = self.list_projects()
        return any(p["name"] == name for p in projects)

    def has_any(self) -> bool:
        return len(self.list_projects()) > 0

    def create_project(self, name: str, template: str = "", root_dir: str = "") -> dict:
        return self.api.create_project(name, template=template, root_dir=root_dir)

    def import_project(self, source_path: str, name: str = "", root_dir: str = "") -> dict:
        return self.api.import_project(source_path, name=name, root_dir=root_dir)

    def get_project(self, project_id: int) -> dict:
        return self.api.get_project(project_id)

    def update_project(self, project_id: int, **fields) -> dict:
        return self.api.update_project(project_id, **fields)

    def delete_project(self, project_id: int, delete_files: bool = False) -> dict:
        return self.api.delete_project(project_id, delete_files=delete_files)