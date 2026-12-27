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


def safe_remove_project_dir(path: str) -> bool:
    """删除项目本地目录（拒绝删除磁盘根目录、仓库目录及其祖先目录）。"""
    import shutil

    if not path:
        return False
    target = os.path.abspath(path)
    if not os.path.isdir(target):
        return False
    parent = os.path.dirname(target)
    if not parent or parent == target:
        return False
    protected = {
        os.path.abspath(os.sep),
        os.path.abspath(os.path.expanduser("~")),
        WORKSPACE_PROJECT_ROOT,
        os.path.dirname(WORKSPACE_PROJECT_ROOT),
    }
    if target in protected:
        return False
    # 目标目录若包含仓库/后端/当前工作目录，禁止删除
    for guard in (BACKEND_DIR, os.path.dirname(BACKEND_DIR), os.getcwd()):
        guard_abs = os.path.abspath(guard)
        if guard_abs == target or guard_abs.startswith(target + os.sep):
            return False
    shutil.rmtree(target, ignore_errors=True)
    return not os.path.exists(target)
