"""项目目录与元数据辅助。"""
from __future__ import annotations

import os

from backend.models import ProjectModel

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE_PROJECT_ROOT = os.path.abspath(os.path.join(BACKEND_DIR, "..", "project"))

PROJECT_SUBDIRS = ("images", "derived", "annotations", "datasets", "runs", "models")


def ensure_project_dirs(root_dir: str) -> str:
    root_dir = os.path.abspath(root_dir)
    os.makedirs(root_dir, exist_ok=True)
    for name in PROJECT_SUBDIRS:
        os.makedirs(os.path.join(root_dir, name), exist_ok=True)
    return root_dir


def default_project_root(name: str) -> str:
    safe_name = (name or "project").strip().replace("/", "_").replace("\\", "_")
    return os.path.join(WORKSPACE_PROJECT_ROOT, safe_name)


def resolve_project_root(project: ProjectModel, create: bool = True) -> str:
    root_dir = project.root_dir or default_project_root(project.name)
    if create:
        ensure_project_dirs(root_dir)
    if not project.root_dir:
        project.root_dir = root_dir
    return os.path.abspath(root_dir)
