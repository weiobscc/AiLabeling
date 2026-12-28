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


def main() -> int:
    app = QApplication.instance() or QApplication([])

    # 1. envmanger 环境报告
    report = environment_report()
    by_name = {item["name"]: item for item in report}
    check("环境报告包含核心/可选环境",
          all(n in by_name for n in ("common", "ui", "cuda", "others/yolo", "others/paddleocr")),
          str(list(by_name)))
    check("common 与 ui 已就绪",
          by_name.get("common", {}).get("ok") and by_name.get("ui", {}).get("ok"),
          str(by_name.get("common")))
    check("环境报告记录缺失列表与安装目录",
          isinstance(by_name.get("others/yolo", {}).get("missing"), list)
          and bool(by_name.get("common", {}).get("site_packages")))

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
                            if n["tool_id"] == "export_yolo"), {})
        check("检测模板带出流程与导出格式",
              tool_ids == ["image_loader", "rect_label", "export_yolo"]
              and export_node.get("params", {}).get("format") == "yolo_det"
              and p.get("task_type") == "yolo_detect"
              and p.get("settings", {}).get("template") == "yolo_detect",
              f"{tool_ids} / {export_node} / {p.get('settings')}")

        r = create("tpl_seg", template="yolo_seg")
        p = r.json()
        export_node = next((n for n in p.get("pipeline", {}).get("nodes", [])
                            if n["tool_id"] == "export_yolo"), {})
        check("分割模板导出格式为 yolo_seg",
              export_node.get("params", {}).get("format") == "yolo_seg", str(export_node))

        r = create("tpl_ocr", template="ocr")
        p = r.json()
        tool_ids = [n["tool_id"] for n in p.get("pipeline", {}).get("nodes", [])]
        check("OCR 模板任务类型与流程正确",
              p.get("task_type") == "paddleocr_det"
              and tool_ids == ["image_loader", "ocr_label", "export_paddleocr"],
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
