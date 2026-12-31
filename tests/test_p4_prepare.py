"""P4 环境准备测试：envmanger 环境报告、项目/流程模板 API、启动首页环境面板。

运行方式（项目根目录）：
    python tests\\test_p4_prepare.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from envmanger.envmanger import ensure_environment, environment_report

ensure_environment(["common", "ui"])

import httpx
from PyQt6.QtWidgets import QApplication

PASS = 0
FAIL = 0
HOST = "127.0.0.1"
PORT = 8200
BASE = f"http://{HOST}:{PORT}"


def check(name: str, ok: bool, extra: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  — {extra}" if extra else ""))


def test_shared_torch_runtime() -> None:
    """验证 cuda 共享运行时：按显卡检测选择 GPU/CPU，工具环境不重复装 torch。"""
    import re
    from pathlib import Path
    import envmanger.envmanger as ev

    root_dir = Path(__file__).resolve().parent.parent
    real_gpu_req = (root_dir / "envmanger" / "cuda" / "requirements.txt").read_text(
        encoding="utf-8"
    )
    real_cpu_req = (root_dir / "envmanger" / "cuda" / "requirements-cpu.txt").read_text(
        encoding="utf-8"
    )
    check("CUDA 目标版本为 cu128 且 PyTorch>=2.7（支持 RTX 50 系列）",
          "https://download.pytorch.org/whl/cu128" in real_gpu_req
          and "torch>=2.7.0" in real_gpu_req
          and "torchvision>=0.22.0" in real_gpu_req
          and "cu121" not in real_gpu_req,
          real_gpu_req)
    check("CPU torch 版本与 GPU 侧保持同一代",
          "torch>=2.7.0" in real_cpu_req
          and "torchvision>=0.22.0" in real_cpu_req,
          real_cpu_req)

    tmp = tempfile.mkdtemp(prefix="ailabeling_shared_")
    old_root = ev.ENV_ROOT
    old_pip = ev._pip_install
    old_detect = ev.detect_nvidia_gpu
    old_path = list(sys.path)
    calls: list = []
    meta_map = {
        "torch": {"Name": "torch", "Version": "2.7.0", "Requires-Dist": ["sympy>=1.0"]},
        "torchvision": {"Name": "torchvision", "Version": "0.22.0",
                        "Requires-Dist": ["torch>=2.7", "pillow>=9"]},
        "demo-tool": {"Name": "demo-tool", "Version": "1.0.0",
                      "Requires-Dist": ["torch>=2.0", "helper-lib>=1.0"]},
        "helper-lib": {"Name": "helper-lib", "Version": "1.0.0",
                       "Requires-Dist": ["other-lib>=1.0; python_version >= '3.0'"]},
        "other-lib": {"Name": "other-lib", "Version": "1.0.0", "Requires-Dist": []},
        "pillow": {"Name": "pillow", "Version": "10.0.0", "Requires-Dist": []},
        "sympy": {"Name": "sympy", "Version": "1.0.0", "Requires-Dist": []},
    }

    def _write_dist(sp, name: str) -> None:
        spec = meta_map[name]
        safe = spec["Name"].replace("-", "_")
        dist_dir = Path(sp) / f"{safe}-{spec['Version']}.dist-info"
        dist_dir.mkdir(parents=True, exist_ok=True)
        lines = [
            "Metadata-Version: 2.1",
            f"Name: {spec['Name']}",
            f"Version: {spec['Version']}",
        ]
        for req in spec["Requires-Dist"]:
            lines.append(f"Requires-Dist: {req}")
        (dist_dir / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def fake_pip(_python, sp, args) -> int:
        calls.append(list(args))
        files = [str(a) for a in args]
        req_args: list = []
        i = 0
        while i < len(files):
            arg = files[i]
            if arg in ("-r", "--requirement"):
                path = Path(files[i + 1])
                for raw in path.read_text(encoding="utf-8").splitlines():
                    line = raw.strip()
                    if line and not line.startswith("#") and not line.startswith("-"):
                        req_args.append(line)
                i += 2
                continue
            if arg.startswith("-"):
                if arg in ("--extra-index-url", "-i", "--index-url"):
                    i += 2
                    continue
                i += 1
                continue
            req_args.append(arg)
            i += 1
        names = []
        for raw in req_args:
            m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", raw)
            if not m:
                continue
            name = m.group(1).lower()
            if name in meta_map and name not in names:
                names.append(name)
        for name in names:
            _write_dist(sp, name)
        return 0

    try:
        ev.ENV_ROOT = Path(tmp)
        cuda_dir = Path(tmp) / "cuda"
        cuda_dir.mkdir(parents=True)
        (cuda_dir / "requirements.txt").write_text(
            "--index-url https://download.pytorch.org/whl/cu128\n"
            "torch>=2.7.0\ntorchvision>=0.22.0\n", encoding="utf-8"
        )
        (cuda_dir / "requirements-cpu.txt").write_text(
            "--index-url https://download.pytorch.org/whl/cpu\n"
            "torch>=2.7.0\ntorchvision>=0.22.0\n", encoding="utf-8"
        )
        (Path(tmp) / "others" / "yolo").mkdir(parents=True)
        (Path(tmp) / "others" / "yolo" / "requirements.txt").write_text(
            "# envmanger: shared-runtime\ndemo-tool>=1.0\n", encoding="utf-8"
        )
        ev._pip_install = fake_pip

        ev.detect_nvidia_gpu = lambda: False
        check("显卡检测：无 N 卡选择 CPU 版",
              ev.cuda_torch_variant() == "cpu"
              and ev.requirements_path("cuda").name == "requirements-cpu.txt",
              str(ev.requirements_path("cuda")))
        report_cpu = ev.environment_report(["cuda"])[0]
        check("环境报告展示 CPU 版标识",
              report_cpu.get("variant") == "cpu"
              and report_cpu.get("requirements_path", "").endswith("requirements-cpu.txt"),
              str(report_cpu))
        ev.detect_nvidia_gpu = lambda: True
        check("显卡检测：有 N 卡选择 GPU 版",
              ev.cuda_torch_variant() == "gpu"
              and ev.requirements_path("cuda").name == "requirements.txt",
              str(ev.requirements_path("cuda")))
        report_gpu = ev.environment_report(["cuda"])[0]
        check("环境报告展示 GPU 版标识",
              report_gpu.get("variant") == "gpu"
              and report_gpu.get("requirements_path", "").endswith("requirements.txt"),
              str(report_gpu))

        ev.detect_nvidia_gpu = lambda: False
        calls.clear()
        check("shared-runtime 指令识别", ev._uses_shared_runtime("others/yolo"))
        ev.install_requirements(["others/yolo"], quiet=True)
        cuda_sp = ev.site_packages_dir("cuda")
        yolo_sp = ev.site_packages_dir("others/yolo")
        cuda_inst = ev._installed_distributions(cuda_sp)
        yolo_inst = ev._installed_distributions(yolo_sp)
        check("无 N 卡安装 cuda 时使用 CPU requirements",
              any("requirements-cpu.txt" in str(a) for call in calls for a in call),
              str(calls[:2]))
        check("cuda 共享环境安装 torch/torchvision",
              "torch" in cuda_inst and "torchvision" in cuda_inst, str(cuda_inst))
        check("yolo 环境不重复安装 torch/torchvision",
              "torch" not in yolo_inst and "torchvision" not in yolo_inst, str(yolo_inst))
        check("yolo 传递依赖已补齐（helper-lib/other-lib）",
              {"demo-tool", "helper-lib", "other-lib"} <= set(yolo_inst), str(yolo_inst))
        check("共享 torch 的传递依赖不会误装到 yolo 环境",
              "sympy" not in yolo_inst, str(yolo_inst))
        expanded = ev._expand_shared_envs(["others/yolo"])
        check("cuda 共享环境排在工具环境之前",
              expanded == ["cuda", "others/yolo"], str(expanded))
        check("torch 别名指向 cuda 共享环境",
              ev.resolve_env("torch") == "cuda", ev.resolve_env("torch"))
        ev.activate_environment(["others/yolo"])
        sp_t, sp_y = str(cuda_sp), str(yolo_sp)
        check("sys.path 中 cuda 位于 yolo 之前",
              sp_t in sys.path and sp_y in sys.path
              and sys.path.index(sp_t) < sys.path.index(sp_y),
              str(sys.path[:5]))
    finally:
        ev.ENV_ROOT = old_root
        ev._pip_install = old_pip
        ev.detect_nvidia_gpu = old_detect
        sys.path[:] = old_path
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    app = QApplication.instance() or QApplication([])

    # 1. envmanger 环境报告
    report = environment_report()
    by_name = {item["name"]: item for item in report}
    check("环境报告包含核心/可选环境",
          all(n in by_name for n in ("common", "ui", "cuda", "others/yolo",
                                     "others/paddleocr", "others/models"))
          and "torch" not in by_name,
          str(list(by_name)))
    check("common 与 ui 已就绪",
          by_name.get("common", {}).get("ok") and by_name.get("ui", {}).get("ok"),
          str(by_name.get("common")))
    check("环境报告记录缺失列表与安装目录",
          isinstance(by_name.get("others/yolo", {}).get("missing"), list)
          and bool(by_name.get("common", {}).get("site_packages")))
    test_shared_torch_runtime()

    # 2. 启动首页环境面板
    from frontend.ui.main.startup_page import NewProjectDialog, StartupPage
    page = StartupPage()
    page.resize(1200, 720)
    page.show()
    app.processEvents()
    check("首页环境列表与环境报告数量一致",
          page.env_list.count() == len(report), f"{page.env_list.count()} != {len(report)}")
    texts = [page.env_list.item(i).text() for i in range(page.env_list.count())]
    check("首页环境列表显示已就绪与缺失状态",
          any("common" in t and "已就绪" in t for t in texts)
          and any("缺少" in t for t in texts), str(texts))
    check("首页提供环境检查与一键安装按钮",
          page.btn_env_install.isEnabled() and page.btn_env_refresh.isEnabled())
    check("首页提供模型下载入口",
          hasattr(page, "btn_model_download") and page.btn_model_download.isEnabled())

    # 3. 新建项目模板对话框
    dlg = NewProjectDialog([
        {"id": "yolo_detect", "name": "YOLO 目标检测", "description": "desc1"},
        {"id": "ocr", "name": "OCR", "description": "desc2"},
    ])
    dlg.name_edit.setText("demo_proj")
    dlg.template_combo.setCurrentIndex(1)
    check("新建项目对话框返回名称与模板",
          dlg.project_name() == "demo_proj" and dlg.template_id() == "ocr"
          and dlg.desc_label.text() == "desc2")

    # 4. 后端模板 API 与项目创建
    server = subprocess.Popen(
        [sys.executable, "-m", "backend.main", "--host", HOST, "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = httpx.Client(base_url=BASE, timeout=30.0, trust_env=False)
    tmp = tempfile.mkdtemp(prefix="ailabeling_p4_")
    pids: list = []
    try:
        for _ in range(40):
            try:
                if client.get("/api/health").status_code == 200:
                    break
            except Exception:
                time.sleep(0.25)
        else:
            print("backend not ready")
            return 1

        from frontend.ui.common.model_download_dialog import ModelDownloadDialog
        from frontend.api_client import ApiClient
        from PyQt6.QtCore import Qt

        dlg = ModelDownloadDialog(api=ApiClient(BASE))
        app.processEvents()
        ids = [
            dlg.model_list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(dlg.model_list.count())
        ]
        check("模型下载对话框展示 SAM2 预置模型",
              {"sam2_tiny", "sam2_small", "sam2_base_plus", "sam2_large"} <= set(ids)
              and "mobile_sam" not in ids and "sam_vit_b" not in ids, str(ids))
        src_ids = [
            dlg.source_combo.itemData(i) for i in range(dlg.source_combo.count())
        ]
        check("模型下载对话框支持魔搭与 HuggingFace",
              {"modelscope", "huggingface", "hf_mirror", "url"} <= set(src_ids),
              str(src_ids))
        hf_idx = dlg.source_combo.findData("huggingface")
        dlg.source_combo.setCurrentIndex(hf_idx)
        app.processEvents()
        check("选择 HuggingFace 自动预填 SAM2.1 仓库与文件",
              dlg.repo_edit.text() == "facebook/sam2.1-hiera-tiny"
              and dlg.file_edit.text() == "sam2.1_hiera_tiny.pt",
              f"{dlg.repo_edit.text()} / {dlg.file_edit.text()}")
        ms_idx = dlg.source_combo.findData("modelscope")
        dlg.source_combo.setCurrentIndex(ms_idx)
        app.processEvents()
        check("选择魔搭自动预填仓库与文件",
              dlg.repo_edit.text() == "yatengLG/ISAT_with_segment_anything_checkpoints"
              and dlg.file_edit.text() == "checkpoints/sam2.1_hiera_tiny.pt",
              f"{dlg.repo_edit.text()} / {dlg.file_edit.text()}")
        dlg.close()

        r = client.get("/api/tools/templates")
        templates = r.json() if r.status_code == 200 else []
        tids = {t.get("id") for t in templates}
        check("模板 API 返回预置模板",
              r.status_code == 200 and {"blank", "yolo_detect", "yolo_seg", "yolo_obb",
                                        "yolo_pose", "yolo_cls", "ocr"} <= tids,
              str(tids))

        def create(name: str, **extra) -> dict:
            body = {"name": name, "root_dir": os.path.join(tmp, name)}
            body.update(extra)
            rr = client.post("/api/projects", json=body)
            if rr.status_code == 201:
                pids.append(rr.json()["id"])
            return rr

        r = create("tpl_detect", template="yolo_detect")
        check("按 YOLO 检测模板创建项目", r.status_code == 201, r.text)
        p = r.json()
        tool_ids = [n["tool_id"] for n in p.get("pipeline", {}).get("nodes", [])]
        export_node = next((n for n in p.get("pipeline", {}).get("nodes", [])
                            if n["tool_id"] == "export_dataset"), {})
        check("检测模板带出流程与导出格式",
              tool_ids == ["image_loader", "manual_label", "export_dataset"]
              and export_node.get("params", {}).get("format") == "yolo_det"
              and p.get("task_type") == "yolo_detect"
              and p.get("settings", {}).get("template") == "yolo_detect",
              f"{tool_ids} / {export_node} / {p.get('settings')}")

        r = create("tpl_seg", template="yolo_seg")
        p = r.json()
        export_node = next((n for n in p.get("pipeline", {}).get("nodes", [])
                            if n["tool_id"] == "export_dataset"), {})
        check("分割模板导出格式为 yolo_seg",
              export_node.get("params", {}).get("format") == "yolo_seg", str(export_node))

        r = create("tpl_ocr", template="ocr")
        p = r.json()
        tool_ids = [n["tool_id"] for n in p.get("pipeline", {}).get("nodes", [])]
        check("OCR 模板任务类型与流程正确",
              p.get("task_type") == "paddleocr_det"
              and tool_ids == ["image_loader", "ocr_label", "export_dataset"],
              f"{p.get('task_type')} / {tool_ids}")

        r = create("tpl_cls", template="yolo_cls")
        p = r.json()
        check("分类模板带出多类别标签",
              {"class_a", "class_b"} <= set(p.get("labels", [])), str(p.get("labels")))

        r = create("tpl_plain")
        p = r.json()
        check("不选模板保持原默认行为",
              r.status_code == 201 and p.get("pipeline", {}).get("nodes") == []
              and p.get("labels") == ["object"], str(p))

        r = create("tpl_bad", template="not_exists")
        check("未知模板返回 400", r.status_code == 400, r.text)

        # 5. 启动脚本模块可导入与检查入口
        import start as start_script
        check("统一启动脚本可导入检查入口",
              callable(getattr(start_script, "main", None))
              and callable(getattr(start_script, "_cmd_check_env", None)))
    finally:
        for pid in pids:
            try:
                client.delete(f"/api/projects/{pid}?delete_files=false")
            except Exception:
                pass
        client.close()
        server.terminate()
        try:
            server.wait(timeout=5)
        except Exception:
            server.kill()
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
