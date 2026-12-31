"""训练池任务闭环测试：统一状态、Mock 长任务、进度/日志、运行中取消、训练页日志面板。

运行方式（项目根目录）：
    python tests\\test_p1_tasks.py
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

from envmanger.envmanger import ensure_environment

ensure_environment(["common", "ui"])

import httpx
from PIL import Image

HOST = "127.0.0.1"
PORT = 8202
BASE = f"http://{HOST}:{PORT}"
PASS = 0
FAIL = 0


def check(name: str, ok: bool, extra: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  — {extra}" if extra else ""))


def _wait_job(client: httpx.Client, job_id: int, statuses, timeout: float = 6.0) -> dict:
    deadline = time.time() + timeout
    job: dict = {}
    while time.time() < deadline:
        rr = client.get(f"/api/jobs/{job_id}")
        if rr.status_code != 200:
            break
        job = rr.json()
        if job.get("status") in statuses:
            return job
        time.sleep(0.02)
    return job


def main() -> int:
    server = subprocess.Popen(
        [sys.executable, "-m", "backend.main", "--host", HOST, "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = httpx.Client(base_url=BASE, timeout=30.0, trust_env=False)
    tmp = tempfile.mkdtemp(prefix="ailabeling_p1_tasks_")
    pid = None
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

        rr = client.post("/api/projects", json={
            "name": "p1_tasks_test", "root_dir": os.path.join(tmp, "proj"),
        })
        assert rr.status_code == 201, rr.text
        pid = rr.json()["id"]
        dataset_dir = os.path.join(tmp, "dataset")
        os.makedirs(dataset_dir, exist_ok=True)
        Image.new("RGB", (64, 64), "red").save(os.path.join(dataset_dir, "a.png"))
        with open(os.path.join(dataset_dir, "data.yaml"), "w", encoding="utf-8") as fh:
            fh.write("path: .\ntrain: images\nval: images\nnc: 1\nnames: [a]\n")

        # 1. Mock 长任务：进度递增 + 日志 + 运行中取消
        rr = client.post(f"/api/projects/{pid}/jobs", json={
            "name": "mock_yolo",
            "job_type": "train_yolo",
            "dataset_path": dataset_dir,
            "params": {"mock": True, "mock_steps": 80, "mock_interval": 0.03},
        })
        check("创建 Mock 训练任务 201", rr.status_code == 201, rr.text)
        job = rr.json()
        job_id = job["id"]
        check("任务返回统一字段（状态/日志/Mock 标识）",
              job.get("status") in ("pending", "running")
              and job.get("mock") is True
              and isinstance(job.get("logs"), list) and len(job["logs"]) >= 1
              and job.get("cancel_requested") is False,
              str(job))

        running = _wait_job(client, job_id, ("running",))
        seen_progress = []
        running_seen = False
        deadline = time.time() + 3.0
        last = running
        while time.time() < deadline:
            current = client.get(f"/api/jobs/{job_id}").json()
            status = current.get("status")
            if status == "running":
                p = float(current.get("progress") or 0.0)
                if p > 0.0 and p < 1.0:
                    seen_progress.append(p)
                    running_seen = True
                    last = current
                if running_seen and len(seen_progress) >= 2:
                    break
            elif status in ("success", "failed", "cancelled"):
                break
            time.sleep(0.03)
        check("Mock 任务运行中返回中间进度（0<p<1）",
              running_seen and len(seen_progress) >= 1
              and all(0.0 < p < 1.0 for p in seen_progress),
              f"{seen_progress} / {last.get('status')}")
        check("运行中任务可看到进度日志与 Mock 消息",
              len(last.get("logs") or []) >= 2
              and ("Mock" in str(last.get("message", "")) or len(seen_progress) >= 1)
              and last.get("status") == "running",
              str(last))

        rr = client.post(f"/api/jobs/{job_id}/cancel")
        cancel_resp = rr.json() if rr.status_code == 200 else {}
        check("运行中任务取消请求被接受",
              rr.status_code == 200
              and cancel_resp.get("status") == "running"
              and cancel_resp.get("cancel_requested") is True
              and "取消" in str(cancel_resp.get("message", "")),
              rr.text)

        final = _wait_job(client, job_id, ("cancelled", "success", "failed"), timeout=5.0)
        check("运行中任务经检查点停止为 cancelled",
              final.get("status") == "cancelled"
              and float(final.get("progress") or 0.0) < 1.0
              and final.get("cancel_requested") is False,
              str(final))
        logs_text = "\n".join(final.get("logs") or [])
        check("取消后日志记录请求与停止信息",
              "取消" in logs_text and "停止" in logs_text, logs_text[-200:])
        rr = client.post(f"/api/jobs/{job_id}/cancel")
        check("终态任务重复取消保持原状态",
              rr.status_code == 200 and rr.json().get("status") == "cancelled")

        # 2. Mock PaddleOCR 正常完成并生成产物
        rr = client.post(f"/api/projects/{pid}/jobs", json={
            "name": "mock_paddle",
            "job_type": "train_paddleocr",
            "dataset_path": dataset_dir,
            "params": {"mock": True, "mock_steps": 4, "mock_interval": 0.01},
        })
        check("创建 Mock PaddleOCR 任务 201", rr.status_code == 201, rr.text)
        paddle_id = rr.json()["id"]
        done = _wait_job(client, paddle_id, ("success", "failed", "cancelled"))
        out_dir = done.get("output_dir", "")
        check("Mock PaddleOCR 任务完成且进度 100%",
              done.get("status") == "success"
              and float(done.get("progress") or 0.0) == 1.0
              and done.get("mock") is True
              and os.path.isdir(out_dir)
              and os.path.isfile(os.path.join(out_dir, "mock_result.json")),
              str(done))
        done_logs = "\n".join(done.get("logs") or [])
        check("完成日志包含 Mock epoch 与训练完成",
              "[Mock]" in done_logs and "训练完成" in done_logs,
              done_logs[-200:])

        # 3. 非 Mock PaddleOCR 保留明确错误提示
        rr = client.post(f"/api/projects/{pid}/jobs", json={
            "name": "real_paddle",
            "job_type": "train_paddleocr",
            "dataset_path": dataset_dir,
            "params": {"mock": False},
        })
        real_id = rr.json()["id"]
        real_done = _wait_job(client, real_id, ("success", "failed", "cancelled"))
        msg = str(real_done.get("message", ""))
        check("非 Mock PaddleOCR 失败且有明确上下文",
              real_done.get("status") == "failed"
              and ("paddleocr" in msg.lower() or "尚未接入" in msg)
              and len(real_done.get("logs") or []) >= 2,
              f"{real_done.get('status')} / {msg}")

        # 4. 单任务查询接口
        rr = client.get(f"/api/jobs/{paddle_id}")
        check("单任务查询返回完整状态与日志",
              rr.status_code == 200 and rr.json().get("id") == paddle_id
              and isinstance(rr.json().get("logs"), list),
              rr.text)
        check("不存在任务返回 404", client.get("/api/jobs/99999999").status_code == 404)

        # 5. 训练页日志面板与取消按钮状态
        from PyQt6.QtWidgets import QApplication
        from frontend.api_client import ApiClient, get_api_client, set_api_client
        from frontend.ui.tools.train_page import TrainPage

        app = QApplication.instance() or QApplication([])
        api = get_api_client()
        old_base = api.base_url
        api.base_url = BASE
        try:
            class FakeSession:
                project_id = pid
                root_dir = os.path.join(tmp, "proj")
                active_annotation_set_id = "default"
                active_node_id = ""

                def annotation_set_name(self, set_id=None):
                    return "默认集合"

            class FakeWs:
                def __init__(self):
                    self.session = FakeSession()
                    self.messages = []

                def message(self, text, _ms=2000):
                    self.messages.append(text)

                def update_active_node_params(self, _values):
                    pass

            ws = FakeWs()
            page = TrainPage(ws)
            page.refresh()
            app.processEvents()
            check("训练页加载 Mock 标识与任务列表",
                  page.jobs_table.rowCount() >= 3
                  and any("Mock" in str(page.jobs_table.item(r, 2).text())
                          for r in range(page.jobs_table.rowCount())),
                  f"rows={page.jobs_table.rowCount()}")
            target_row = -1
            for r in range(page.jobs_table.rowCount()):
                if page.jobs_table.item(r, 0).text() == str(paddle_id):
                    target_row = r
                    break
            check("训练页找到已完成 Mock 任务行", target_row >= 0)
            if target_row >= 0:
                page.jobs_table.selectRow(target_row)
                app.processEvents()
                log_text = page.log_view.toPlainText()
                check("训练页选中任务显示日志详情",
                      "训练完成" in log_text and "[Mock]" in log_text, log_text[:200])
                status_text = page.jobs_table.item(target_row, 4).text()
                check("训练页状态列显示中文状态", status_text == "已完成", status_text)
                check("终态任务取消按钮不可用", not page.btn_cancel.isEnabled())

            # 统一模型训练工具：选择框架后加入训练池（PaddleOCR 映射）
            import frontend.tools_registry as tools_reg

            tools_reg._load_defaults()
            check("工具注册表提供统一导出/训练工具",
                  "export_dataset" in tools_reg.TOOL_REGISTRY
                  and "model_train" in tools_reg.TOOL_REGISTRY
                  and all(t not in tools_reg.TOOL_REGISTRY for t in (
                      "export_yolo", "export_paddleocr",
                      "train_yolo", "train_paddleocr")),
                  str(sorted(tools_reg.TOOL_REGISTRY.keys())))
            train_meta = tools_reg.TOOL_REGISTRY["model_train"]
            page.set_node(
                "train_node", "model_train", train_meta,
                tools_reg.default_params("model_train"),
            )
            page.dataset_combo.addItem("[外部] 测试数据集", dataset_dir)
            page.dataset_combo.setCurrentIndex(page.dataset_combo.count() - 1)
            fw_widget = page._form._widgets.get("framework")
            if fw_widget is not None:
                fw_idx = fw_widget.findData("paddleocr")
                if fw_idx >= 0:
                    fw_widget.setCurrentIndex(fw_idx)
            app.processEvents()
            values = page._form.values()
            check("切换训练框架后模型自动匹配 PaddleOCR",
                  values.get("framework") == "paddleocr"
                  and str(values.get("model", "")).startswith("PP-OCR"),
                  str(values))
            page.chk_mock.setChecked(True)
            page.name_edit.setText("ui_paddle_mock")
            page.enqueue_job()
            app.processEvents()
            jobs = client.get(f"/api/projects/{pid}/jobs").json()
            uni_job = next(
                (j for j in jobs if j.get("name") == "ui_paddle_mock"), None
            )
            check("统一训练工具按框架加入训练池为 PaddleOCR 任务",
                  uni_job is not None
                  and uni_job.get("job_type") == "train_paddleocr"
                  and uni_job.get("mock") is True,
                  str(uni_job))
            if uni_job is not None:
                try:
                    client.post(f"/api/jobs/{uni_job['id']}/cancel")
                except Exception:
                    pass
            page.deleteLater()
            app.processEvents()
        finally:
            api.base_url = old_base
    finally:
        if pid is not None:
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
