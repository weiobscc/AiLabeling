"""AiLabeling 依赖环境管理器。

目录约定（每个环境子文件夹内各自维护 site-packages，互相隔离）：
    envmanger/
    ├── envmanger.py          本模块，统一入口
    ├── common/               公共环境（后端基础依赖）
    ├── ui/                   界面环境（PyQt6 桌面界面依赖）
    ├── cuda/                 共享 Torch 运行时（自动检测 NVIDIA 显卡：有卡装 GPU 版，否则 CPU 版）
    └── others/<工具名>/      其他工具环境（yolo / paddleocr / models ...）
        └── site-packages/

共享运行时：requirements.txt 首行声明 `# envmanger: shared-runtime` 的工具环境
（如 others/yolo）安装时复用 cuda 共享环境：先以 `--no-deps` 安装工具包，再补齐
非共享传递依赖，跳过 torch/torchvision/torchaudio；激活时自动把 cuda 环境放到工具
环境之前。cuda 环境安装时自动检测 NVIDIA 显卡选择 GPU 或 CPU 版 PyTorch。

用法：
    from envmanger.envmanger import ensure_environment

    ensure_environment("common")             # 后端启动前
    ensure_environment(["common", "ui"])     # 前端启动前
    ensure_environment(["others/yolo"])      # 自动确保并先激活共享 cuda(torch) 环境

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
import shlex
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Union

ENV_ROOT = Path(__file__).resolve().parent

ENV_GROUPS: Dict[str, Dict[str, str]] = {
    "common": {"path": "common", "label": "公共环境", "description": "后端基础依赖与公共运行时"},
    "ui": {"path": "ui", "label": "界面环境", "description": "PyQt6 桌面界面依赖"},
    "cuda": {
        "path": "cuda",
        "label": "共享 Torch (CUDA/CPU)",
        "description": "共享 PyTorch 运行时：检测到 NVIDIA 显卡安装 GPU 版（CUDA 12.8，支持 RTX 50 系列/Blackwell），否则 CPU 版；各工具环境复用",
    },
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
    "torch": "cuda",
    "pytorch": "cuda",
    "共享torch": "cuda",
    "torch环境": "cuda",
    "cuda": "cuda",
    "cuda环境": "cuda",
    "gpu": "cuda",
    "yolo": "others/yolo",
    "paddleocr": "others/paddleocr",
    "paddle": "others/paddleocr",
    "models": "others/models",
    "model": "others/models",
    "模型": "others/models",
    "模型下载": "others/models",
}

_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_SHARED_DIRECTIVE_RE = re.compile(r"^\s*#\s*envmanger:\s*shared-runtime\b", re.I)

# 共享运行时包：统一安装到 cuda 环境（自动选择 GPU/CPU torch），工具环境不重复安装
SHARED_PACKAGE_NAMES: Set[str] = {"torch", "torchvision", "torchaudio"}
SHARED_PROVIDER_ENV = "cuda"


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
            sub = name.split("/", 1)[1]
            if sub == "models":
                label = "模型下载环境"
                desc = "魔搭 ModelScope / HuggingFace 模型下载依赖"
            else:
                label = f"其他环境/{sub}"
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


def detect_nvidia_gpu() -> bool:
    """检测本机是否存在 NVIDIA 显卡（优先 nvidia-smi，其次平台设备信息）。"""
    candidates = [
        shutil.which("nvidia-smi"),
        r"C:\Windows\System32\nvidia-smi.exe",
        "/usr/bin/nvidia-smi",
        "/usr/local/nvidia/bin/nvidia-smi",
    ]
    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen or not os.path.isfile(candidate):
            continue
        seen.add(candidate)
        try:
            proc = subprocess.run(
                [candidate, "-L"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            if proc.returncode == 0 and (proc.stdout or b"").strip():
                return True
        except Exception:  # noqa: BLE001
            continue
    if sys.platform.startswith("win"):
        try:
            proc = subprocess.run(
                ["wmic", "path", "win32_VideoController", "get", "name"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            out = (proc.stdout or b"").decode("utf-8", "ignore").lower()
            if proc.returncode == 0 and "nvidia" in out:
                return True
        except Exception:  # noqa: BLE001
            pass
    elif Path("/proc/driver/nvidia/version").exists() or Path("/dev/nvidia0").exists():
        return True
    return False


def cuda_torch_variant() -> str:
    """返回 cuda 环境将安装的 PyTorch 版本：gpu（检测到 N 卡）或 cpu。"""
    return "gpu" if detect_nvidia_gpu() else "cpu"


def requirements_path(name: str) -> Path:
    """返回某个环境的 requirements.txt 绝对路径。

    cuda 环境根据本机 NVIDIA 显卡检测结果选择 GPU 或 CPU 版依赖文件。
    """
    canonical = resolve_env(name)
    base = _available_groups()[canonical]
    if canonical == "cuda":
        cpu_path = base / "requirements-cpu.txt"
        gpu_path = base / "requirements.txt"
        if cuda_torch_variant() == "cpu" and cpu_path.is_file():
            return cpu_path
        if gpu_path.is_file():
            return gpu_path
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
        if env_name == "cuda":
            try:
                req_file = requirements_path("cuda")
            except (KeyError, FileNotFoundError):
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
            "variant": cuda_torch_variant() if env_name == "cuda" else "",
            "requirements_count": len(req_dists),
            "installed_count": sum(
                1 for d in set(req_dists) if d in installed
            ),
            "missing": missing,
            "ok": not missing,
        })
    return report


def _pip_install(python: Optional[str], sp: Path, args: List[str]) -> int:
    """执行一次 pip install --upgrade --target <sp> ...，返回退出码。"""
    cmd = [
        python or sys.executable, "-m", "pip", "install",
        "--upgrade", "--target", str(sp), *args,
    ]
    return subprocess.run(cmd).returncode


def _uses_shared_runtime(env_name: str) -> bool:
    """requirements.txt 声明 `# envmanger: shared-runtime` 的环境复用共享 torch。"""
    try:
        text = requirements_path(env_name).read_text(encoding="utf-8")
    except (KeyError, FileNotFoundError):
        return False
    return any(_SHARED_DIRECTIVE_RE.match(line) for line in text.splitlines())


def _provider_ready(provider: str) -> bool:
    try:
        installed = _installed_distributions(site_packages_dir(provider))
        reqs = [
            _normalize_name(dist)
            for req in get_requirements(provider)
            if (dist := _distribution_name(req))
        ]
        return bool(reqs) and all(name in installed for name in reqs)
    except (KeyError, FileNotFoundError):
        return False


def shared_provider_env() -> str:
    """共享 torch 提供环境：统一为 cuda 环境（内部按显卡检测选择 GPU/CPU 版）。"""
    return SHARED_PROVIDER_ENV


def _shared_available_names(provider: str) -> Set[str]:
    installed = _installed_distributions(site_packages_dir(provider))
    return {name for name in SHARED_PACKAGE_NAMES if name in installed}


def _expand_shared_envs(env_names: List[str]) -> List[str]:
    """在声明 shared-runtime 的环境前自动插入共享 torch 提供环境。"""
    expanded: List[str] = []
    for env_name in env_names:
        if _uses_shared_runtime(env_name):
            provider = shared_provider_env()
            if provider != env_name and provider not in expanded:
                expanded.append(provider)
        if env_name not in expanded:
            expanded.append(env_name)
    return expanded


def _requirement_classes():
    try:
        from pip._vendor.packaging.requirements import Requirement
        from pip._vendor.packaging.markers import default_environment
        return Requirement, default_environment
    except Exception:  # noqa: BLE001
        try:
            from packaging.requirements import Requirement
            from packaging.markers import default_environment
            return Requirement, default_environment
        except Exception:  # noqa: BLE001
            return None, None


def _marker_active(marker, extras: Set[str], default_environment) -> bool:
    if marker is None:
        return True
    for extra in (sorted(extras) or [""]):
        env = default_environment()
        env["extra"] = extra or ""
        try:
            if marker.evaluate(env):
                return True
        except Exception:  # noqa: BLE001
            return True
    return False


def _install_shared_aware(
    env_name: str,
    python: Optional[str] = None,
    quiet: bool = False,
) -> None:
    """共享 torch 环境的安装：工具包用 --no-deps 安装，再补齐非共享传递依赖。"""
    provider = shared_provider_env()
    if not _provider_ready(provider):
        install_requirements([provider], python=python, quiet=quiet)
    shared_available = _shared_available_names(provider)

    req_file = requirements_path(env_name)
    sp = site_packages_dir(env_name)
    options: List[str] = []
    req_lines: List[str] = []
    for raw in req_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-"):
            try:
                options.extend(shlex.split(line))
            except ValueError:
                options.append(line)
        else:
            req_lines.append(line)

    installed = _installed_distributions(sp)
    missing_direct: List[str] = []
    for line in req_lines:
        dist = _distribution_name(line)
        if dist is None:
            continue
        if _normalize_name(dist) not in installed and line not in missing_direct:
            missing_direct.append(line)
    if not missing_direct:
        return

    sp.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(
            f"[envmanger] 安装环境 {env_name} 依赖到 {sp}（复用共享 {provider} 环境："
            f"{', '.join(sorted(shared_available)) or '无'}）: {', '.join(missing_direct)}"
        )
    rc = _pip_install(python, sp, options + ["--no-deps"] + missing_direct)
    if rc != 0:
        raise RuntimeError(
            f"[envmanger] 环境 {env_name} 依赖安装失败（退出码 {rc}）"
        )
    Requirement, default_environment = _requirement_classes()
    if Requirement is None:
        importlib.invalidate_caches()
        return

    def _find_dist(dist_map: Dict[str, Any], name: str):
        return dist_map.get(_normalize_name(name))

    def _dist_map() -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for dist in importlib.metadata.distributions(path=[str(sp)]):
            meta = dist.metadata
            dist_name = meta.get("Name") if meta else None
            if dist_name:
                result[_normalize_name(dist_name)] = dist
        return result

    requested_extras: Dict[str, Set[str]] = {}
    processed: Dict[str, Set[str]] = {}
    queue: deque = deque()

    def _seed(raw: str) -> None:
        try:
            req = Requirement(raw)
        except Exception:  # noqa: BLE001
            return
        name = _normalize_name(req.name)
        requested_extras.setdefault(name, set()).update(req.extras or set())
        queue.append(name)

    for line in req_lines:
        _seed(line)

    for _round in range(30):
        dist_map = _dist_map()
        installed = set(dist_map)
        provided = installed | shared_available
        pending: Dict[str, str] = {}
        progressed = False

        while queue:
            name = queue.popleft()
            extras = requested_extras.get(name) or {""}
            done = processed.setdefault(name, set())
            new_extras = extras - done
            if not new_extras:
                continue
            done.update(new_extras)
            progressed = True
            dist = _find_dist(dist_map, name)
            if dist is None:
                continue
            for raw in (dist.requires or []):
                try:
                    req = Requirement(raw)
                except Exception:  # noqa: BLE001
                    continue
                if not _marker_active(req.marker, new_extras, default_environment):
                    continue
                target = _normalize_name(req.name)
                target_extras = set(req.extras or set())
                if target_extras:
                    requested_extras.setdefault(target, set()).update(target_extras)
                else:
                    requested_extras.setdefault(target, set())
                if target in shared_available:
                    continue
                text = str(req).split(";", 1)[0].strip()
                if target in provided:
                    queue.append(target)
                else:
                    pending.setdefault(target, text)

        if pending:
            if not quiet:
                print(
                    f"[envmanger] 补齐环境 {env_name} 传递依赖（跳过共享包）: "
                    f"{', '.join(sorted(pending))}"
                )
            rc = _pip_install(
                python, sp, options + ["--no-deps"] + list(pending.values())
            )
            if rc != 0:
                raise RuntimeError(
                    f"[envmanger] 环境 {env_name} 传递依赖安装失败（退出码 {rc}）"
                )
            for name in pending:
                queue.append(name)
            progressed = True
        elif not progressed:
            break

    importlib.invalidate_caches()


def install_requirements(
    names: Union[str, Iterable[str]],
    python: Optional[str] = None,
    quiet: bool = False,
) -> None:
    """按环境分别安装依赖到各自的 site-packages 目录，避免互相覆盖。

    声明 `# envmanger: shared-runtime` 的环境（如 others/yolo）复用共享 torch 环境，
    不会把 torch/torchvision 重复装进自己的 site-packages。
    """
    env_names = _as_names(names)
    for env_name in env_names:
        if _uses_shared_runtime(env_name):
            _install_shared_aware(env_name, python=python, quiet=quiet)
            continue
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
        if not quiet:
            print(f"[envmanger] 安装环境 {env_name} 依赖到 {sp}: {', '.join(missing)}")
        rc = _pip_install(
            python, sp, ["-r", str(requirements_path(env_name))]
        )
        if rc != 0:
            raise RuntimeError(
                f"[envmanger] 环境 {env_name} 依赖安装失败（退出码 {rc}）"
            )
        importlib.invalidate_caches()


def activate_environment(names: Union[str, Iterable[str]]) -> List[str]:
    """把各环境的 site-packages 按顺序加入 sys.path，返回实际添加的目录。

    shared-runtime 环境会自动把共享 torch 提供环境插到它前面。
    """
    env_names = _expand_shared_envs(_as_names(names))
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
    声明 shared-runtime 的环境会自动确保共享 torch 环境就绪并优先激活。
    """
    env_names = _as_names(names)
    effective_names = _expand_shared_envs(env_names)
    missing = missing_requirements(effective_names)
    installed = False
    if missing:
        if auto_install is None:
            auto_install = os.environ.get("ENVMANGER_AUTO_INSTALL", "1").lower() not in (
                "0", "false", "no", "off",
            )
        if auto_install:
            if not quiet:
                print(f"[envmanger] 环境 {', '.join(effective_names)} 缺少依赖，自动安装: {', '.join(missing)}")
            install_requirements(effective_names, quiet=quiet)
            importlib.invalidate_caches()
            missing = missing_requirements(effective_names)
            installed = not missing
        if missing:
            raise RuntimeError(
                f"[envmanger] 环境 {', '.join(effective_names)} 缺少依赖: {', '.join(missing)}；"
                f"请运行 python -m envmanger install {' '.join(effective_names)}"
            )
    activate_environment(effective_names)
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
                targets = list(_available_groups().keys())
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
