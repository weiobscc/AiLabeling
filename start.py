"""AiLabeling 统一启动脚本：检查/安装环境、启动后端并打开桌面前端。

用法（项目根目录）：
    python start.py                      # 启动后端(8100) + 桌面前端
    python start.py --port 8120          # 指定后端端口
    python start.py --check-env          # 只检查全部环境依赖
    python start.py --install-env        # 一键安装缺失依赖（cuda 自动按显卡检测安装 GPU/CPU torch）
    python start.py --install-env common ui others/yolo
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envmanger.envmanger import (
    environment_report,
    install_requirements,
)


def _print_env_report(report: List[dict]) -> bool:
    all_ok = True
    for item in report:
        if item["ok"]:
            print(f"[OK]      {item['name']:<20} {item['label']}")
        else:
            all_ok = False
            print(
                f"[MISSING] {item['name']:<20} {item['label']} -> "
                + ", ".join(item["missing"])
            )
    return all_ok


def _cmd_check_env() -> int:
    report = environment_report()
    ok = _print_env_report(report)
    print("全部环境已就绪。" if ok else "存在缺失依赖，可运行：python start.py --install-env")
    return 0 if ok else 1


def _cmd_install_env(names: Optional[List[str]]) -> int:
    if names:
        targets = list(names)
    else:
        targets = [
            item["name"] for item in environment_report() if not item["ok"]
        ]
    if not targets:
        print("没有需要安装的环境。")
        _print_env_report(environment_report())
        return 0
    print("准备安装环境：" + ", ".join(targets))
    try:
        install_requirements(targets)
    except Exception as exc:  # noqa: BLE001
        print(f"安装失败：{exc}", file=sys.stderr)
        return 1
    ok = _print_env_report(environment_report())
    print("安装完成。" if ok else "安装结束，但仍有环境缺少依赖。")
    return 0


def _wait_backend(url: str, proc: subprocess.Popen, timeout: float = 60.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            print("后端进程提前退出，无法启动。", file=sys.stderr)
            return False
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.3)
    print(f"等待后端就绪超时：{url}", file=sys.stderr)
    return False


def _run_app(host: str, port: int) -> int:
    from envmanger.envmanger import ensure_environment

    ensure_environment(["common", "ui"])

    backend_url = f"http://{host}:{port}"
    client_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    api_url = f"http://{client_host}:{port}"

    print(f"[start] 启动后端：{backend_url}")
    backend = subprocess.Popen(
        [sys.executable, "-m", "backend.main", "--host", host, "--port", str(port)],
        cwd=str(ROOT),
    )
    frontend: Optional[subprocess.Popen] = None
    try:
        if not _wait_backend(backend_url, backend):
            return 1
        env = os.environ.copy()
        env["AILABELING_API_URL"] = api_url
        print(f"[start] 后端就绪，启动桌面前端（API: {api_url}）")
        frontend = subprocess.Popen(
            [sys.executable, "-m", "frontend.main"], cwd=str(ROOT), env=env
        )
        return frontend.wait()
    except KeyboardInterrupt:
        print("\n[start] 收到中断，正在退出…")
        return 0
    finally:
        for proc in (frontend, backend):
            if proc is None or proc.poll() is not None:
                continue
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AiLabeling 统一启动脚本")
    parser.add_argument("--host", default="127.0.0.1", help="后端监听地址")
    parser.add_argument("--port", type=int, default=8100, help="后端端口")
    parser.add_argument("--check-env", action="store_true", help="只检查环境依赖")
    parser.add_argument(
        "--install-env", nargs="*", metavar="ENV",
        help="安装缺失依赖（不指定环境时安装所有缺失环境，cuda 自动按显卡检测选择 GPU/CPU torch）",
    )
    args = parser.parse_args(argv)

    if args.check_env:
        return _cmd_check_env()
    if args.install_env is not None:
        return _cmd_install_env(args.install_env)
    return _run_app(args.host, args.port)


if __name__ == "__main__":
    sys.exit(main())
