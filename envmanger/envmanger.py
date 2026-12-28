"""AiLabeling 依赖环境管理器。

目录约定（每个环境子文件夹内各自维护 site-packages，互相隔离）：
    envmanger/
    ├── envmanger.py          本模块，统一入口
    ├── common/               公共环境（后端基础依赖）
    │   └── site-packages/    独立安装目录
    ├── ui/                   界面环境（PyQt6 桌面界面依赖）
    │   └── site-packages/
    ├── cuda/                 CUDA 环境（GPU 运行时）
    │   └── site-packages/
    └── others/<工具名>/      其他工具环境（yolo / paddleocr ...，仅放除公共依赖外的部分）
        └── site-packages/

用法：
    from envmanger.envmanger import ensure_environment

    ensure_environment("common")             # 后端启动前
    ensure_environment(["common", "ui"])     # 前端启动前

命令行：
    python -m envmanger list
    python -m envmanger check common ui
    python -m envmanger install others/yolo
"""
from __future__ import annotations

import importlib
import importlib.metadata
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

ENV_ROOT = Path(__file__).resolve().parent

ENV_GROUPS: Dict[str, Dict[str, str]] = {
    "common": {"path": "common", "label": "公共环境", "description": "后端基础依赖与公共运行时"},
    "ui": {"path": "ui", "label": "界面环境", "description": "PyQt6 桌面界面依赖"},
    "cuda": {"path": "cuda", "label": "CUDA环境", "description": "GPU 推理所需 CUDA 运行时"},
}

_ALIASES: Dict[str, str] = {
    "common": "common",
    "公共": "common",
    "公共环境": "common",
    "backend": "common",
    "ui": "ui",
    "界面": "ui",
    "界面环境": "ui",
    "ui环境": "ui",
    "frontend": "ui",
    "cuda": "cuda",
    "cuda环境": "cuda",
    "gpu": "cuda",
    "yolo": "others/yolo",
    "paddleocr": "others/paddleocr",
    "paddle": "others/paddleocr",
}

_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _available_groups() -> Dict[str, Path]:
    groups: Dict[str, Path] = {
        name: ENV_ROOT / meta["path"] for name, meta in ENV_GROUPS.items()
    }
    others = ENV_ROOT / "others"
    if others.is_dir():
        for sub in sorted(others.iterdir()):
            if sub.is_dir():
                groups[f"others/{sub.name}"] = sub
    return groups


def resolve_env(name: str) -> str:
    """把环境名 / 别名解析为规范名称，如 '界面' -> 'ui'，'yolo' -> 'others/yolo'。"""
    raw = str(name).strip().strip("/\\").replace("\\", "/")
    if raw in _ALIASES:
        return _ALIASES[raw]
    low = raw.lower()
    if low in _ALIASES:
        return _ALIASES[low]
    groups = _available_groups()
    if raw in groups:
        return raw
    if low in groups:
        return low
    if low.startswith("others/") and f"others/{low.split('/', 1)[1]}" in groups:
        return f"others/{low.split('/', 1)[1]}"
    if f"others/{raw}" in groups:
        return f"others/{raw}"
    for gname, meta in ENV_GROUPS.items():
        if meta["label"] == raw:
            return gname
    raise KeyError(
        f"未知环境: {name}（可用: {', '.join(groups)}）"
    )


def _as_names(names: Union[str, Iterable[str]]) -> List[str]:
    if isinstance(names, str):
        names = [names]
    return [resolve_env(n) for n in names]


def site_packages_dir(name: str) -> Path:
    """返回某个环境独立的 site-packages 目录（不要求已存在）。"""
    canonical = resolve_env(name)
    return _available_groups()[canonical] / "site-packages"


def list_environments() -> List[Dict[str, Any]]:
    """列出所有环境及其依赖文件、独立安装目录。"""
    result: List[Dict[str, Any]] = []
    for name, path in _available_groups().items():
        if name.startswith("others/"):
            label = f"其他环境/{name.split('/', 1)[1]}"
            desc = "除公共依赖外的工具专属依赖"
        else:
            meta = ENV_GROUPS[name]
            label = meta["label"]
            desc = meta["description"]
        req = path / "requirements.txt"
        result.append({
            "name": name,
            "label": label,
            "description": desc,
            "path": path,
            "requirements": req if req.is_file() else None,
            "site_packages": path / "site-packages",
        })
    return result


def requirements_path(name: str) -> Path:
    """返回某个环境的 requirements.txt 绝对路径。"""
    canonical = resolve_env(name)
    base = _available_groups()[canonical]
    path = base / "requirements.txt"
    if not path.is_file():
        raise FileNotFoundError(f"环境 {canonical} 缺少 requirements.txt: {path}")
    return path


def get_requirements(name: str) -> List[str]:
    """读取某个环境的依赖条目（已去除空行与注释）。"""
    lines: List[str] = []
    for raw in requirements_path(name).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    return lines


def collect_requirements(names: Union[str, Iterable[str]]) -> List[str]:
    """合并多个环境的依赖条目并按原顺序去重。"""
    merged: List[str] = []
    seen = set()
    for env_name in _as_names(names):
        for line in get_requirements(env_name):
            if line not in seen:
                seen.add(line)
                merged.append(line)
    return merged


def _distribution_name(line: str) -> Optional[str]:
    if line.startswith("-"):
        return None
    if "://" in line or " @ " in line:
        return None
    match = _REQ_NAME_RE.match(line)
    return match.group(1) if match else None


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _installed_distributions(path: Path) -> Dict[str, str]:
    if not path.is_dir():
        return {}
    installed: Dict[str, str] = {}
    for dist in importlib.metadata.distributions(path=[str(path)]):
        meta = dist.metadata
        dist_name = meta.get("Name") if meta else None
        if dist_name:
            installed[_normalize_name(dist_name)] = dist.version
    return installed


def missing_requirements(names: Union[str, Iterable[str]]) -> List[str]:
    """返回在各自环境独立目录中尚未安装的依赖条目。"""
    missing: List[str] = []
    seen = set()
    for env_name in _as_names(names):
        installed = _installed_distributions(site_packages_dir(env_name))
        for req in get_requirements(env_name):
            dist = _distribution_name(req)
            if not dist:
                continue
            if _normalize_name(dist) not in installed and req not in seen:
                seen.add(req)
                missing.append(req)
    return missing


def check_environment(names: Union[str, Iterable[str]]) -> Dict[str, Any]:
    """检查各环境独立目录中的依赖是否齐全，不自动安装。"""
    env_names = _as_names(names)
    missing = missing_requirements(env_names)
    return {"ok": not missing, "environments": env_names, "missing": missing}


def environment_report(
    names: Optional[Union[str, Iterable[str]]] = None,
) -> List[Dict[str, Any]]:
    """返回每个环境的依赖就绪情况、缺失列表与安装目录（用于环境检查 UI / 脚本）。"""
    env_names = list(_available_groups().keys()) if names is None else _as_names(names)
    meta_all = list_environments()
    report: List[Dict[str, Any]] = []
    for env_name in env_names:
        info = next((e for e in meta_all if e["name"] == env_name), None)
        if info is None:
            continue
        req_file = info.get("requirements")
        reqs = get_requirements(env_name) if req_file else []
        installed = _installed_distributions(info["site_packages"])
        req_dists = [
            _normalize_name(dist)
            for req in reqs
            if (dist := _distribution_name(req))
        ]
        missing: List[str] = []
        for req in reqs:
            dist = _distribution_name(req)
            if dist is None:
                continue
            if _normalize_name(dist) not in installed and req not in missing:
                missing.append(req)
        report.append({
            "name": env_name,
            "label": info["label"],
            "description": info["description"],
            "requirements_path": str(req_file) if req_file else "",
            "site_packages": str(info["site_packages"]),
            "requirements_count": len(req_dists),
            "installed_count": sum(
                1 for d in set(req_dists) if d in installed
            ),
            "missing": missing,
            "ok": not missing,
        })
    return report


def install_requirements(
    names: Union[str, Iterable[str]],
    python: Optional[str] = None,
    quiet: bool = False,
) -> None:
    """按环境分别安装依赖到各自的 site-packages 目录，避免互相覆盖。"""
    env_names = _as_names(names)
    for env_name in env_names:
        sp = site_packages_dir(env_name)
        installed = _installed_distributions(sp)
        missing: List[str] = []
        for req in get_requirements(env_name):
            dist = _distribution_name(req)
            if dist and _normalize_name(dist) not in installed and req not in missing:
                missing.append(req)
        if not missing:
            continue
        sp.mkdir(parents=True, exist_ok=True)
        cmd = [
            python or sys.executable, "-m", "pip", "install",
            "--upgrade", "--target", str(sp),
            "-r", str(requirements_path(env_name)),
        ]
        if not quiet:
            print(f"[envmanger] 安装环境 {env_name} 依赖到 {sp}: {', '.join(missing)}")
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            raise RuntimeError(
                f"[envmanger] 环境 {env_name} 依赖安装失败（退出码 {proc.returncode}）"
            )
        importlib.invalidate_caches()


def activate_environment(names: Union[str, Iterable[str]]) -> List[str]:
    """把各环境的 site-packages 按顺序加入 sys.path，返回实际添加的目录。"""
    env_names = _as_names(names)
    added: List[str] = []
    for env_name in reversed(env_names):
        sp = site_packages_dir(env_name)
        if not sp.is_dir():
            continue
        path = str(sp)
        if path not in sys.path:
            sys.path.insert(0, path)
            added.append(path)
    if added:
        importlib.invalidate_caches()
    return added


def ensure_environment(
    names: Union[str, Iterable[str]],
    auto_install: Optional[bool] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """确保指定环境依赖可用（安装到各自环境目录）并加入 sys.path。

    自动安装可通过参数 auto_install 或环境变量 ENVMANGER_AUTO_INSTALL=0 关闭。
    """
    env_names = _as_names(names)
    missing = missing_requirements(env_names)
    installed = False
    if missing:
        if auto_install is None:
            auto_install = os.environ.get("ENVMANGER_AUTO_INSTALL", "1").lower() not in (
                "0", "false", "no", "off",
            )
        if auto_install:
            if not quiet:
                print(f"[envmanger] 环境 {', '.join(env_names)} 缺少依赖，自动安装: {', '.join(missing)}")
            install_requirements(env_names, quiet=quiet)
            importlib.invalidate_caches()
            missing = missing_requirements(env_names)
            installed = not missing
        if missing:
            raise RuntimeError(
                f"[envmanger] 环境 {', '.join(env_names)} 缺少依赖: {', '.join(missing)}；"
                f"请运行 python -m envmanger install {' '.join(env_names)}"
            )
    activate_environment(env_names)
    return {"ok": True, "environments": env_names, "installed": installed, "missing": []}


def _cli(argv: List[str]) -> int:
    usage = (
        "用法:\n"
        "  python -m envmanger list\n"
        "  python -m envmanger status [环境...]\n"
        "  python -m envmanger check <环境...>\n"
        "  python -m envmanger install <环境...>|all\n"
        "  python -m envmanger requirements <环境...>"
    )
    if not argv or argv[0] in ("-h", "--help"):
        print(usage)
        return 0

    cmd, args = argv[0], argv[1:]
    if cmd == "list":
        for env in list_environments():
            print(f"{env['name']}\t{env['label']}\t{env['description']}")
        return 0
    if cmd == "status":
        report = environment_report(args or None)
        for item in report:
            if item["ok"]:
                state = "OK"
            else:
                state = f"MISSING: {', '.join(item['missing'])}"
            print(f"{item['name']}\t{item['label']}\t{state}")
        return 0 if all(i["ok"] for i in report) else 1
    if not args:
        print(usage)
        return 2
    try:
        if cmd == "check":
            report = check_environment(args)
            print("OK" if report["ok"] else f"MISSING: {', '.join(report['missing'])}")
            return 0 if report["ok"] else 1
        if cmd == "install":
            targets = args
            if len(args) == 1 and args[0].lower() == "all":
                targets = [n for n in _available_groups() if n != "cuda"]
            install_requirements(targets)
            return 0
        if cmd == "requirements":
            for line in collect_requirements(args):
                print(line)
            return 0
    except (KeyError, FileNotFoundError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(usage)
    return 2


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
