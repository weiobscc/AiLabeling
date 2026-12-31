"""8.2 推理页非阻塞执行测试：后台推理任务、进度/失败统计、取消、推理页交互。

运行方式（项目根目录）：
    python tests\\test_p1_infer_tasks.py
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
PORT = 8203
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


def _wait_task(client: httpx.Client, job_id: int, statuses, timeout: float = 6.0) -> dict:
    deadline = time.time() + timeout
    job: dict = {}
    while time.time() < deadline:
        rr = client.get(f"/api/detection/tasks/{job_id}")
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
    tmp = tempfile.mkdtemp(prefix="ailabeling_p1_infer_")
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

        img_dir = os.path.join(tmp, "imgs")
        os.makedirs(img_dir, exist_ok=True)
        Image.new("RGB", (320, 240), "red").save(os.path.join(img_dir, "a.png"))
        Image.new("RGB", (320, 240), "green").save(os.path.join(img_dir, "b.png"))
        rr = client.post("/api/projects", json={
            "name": "p1_infer_tasks", "root_dir": os.path.join(tmp, "proj"),
        })
        assert rr.status_code == 201, rr.text
        pid = rr.json()["id"]
        client.put(f"/api/projects/{pid}/pipeline", json={
            "nodes": [
                {"id": "n1", "tool_id": "image_loader", "params": {}, "level": 0},
                {"id": "n2", "tool_id": "model_infer", "params": {}, "level": 1},
            ],
        })
        rr = client.post(f"/api/projects/{pid}/samples/scan",
                         params={"folder": img_dir, "recursive": True})
        valid_ids = [row["id"] for row in rr.json()]
        check("扫描得到 2 张有效样本", len(valid_ids) == 2, str(rr.json()))
        missing_path = os.path.join(tmp, "missing.png")
        rr = client.post(f"/api/projects/{pid}/samples/batch", json={
            "paths": [missing_path],
        })
        invalid_sid = rr.json()[0]["id"]

        # 1. 后台推理任务：进度、失败统计、结果入库
        rr = client.post("/api/detection/tasks", json={
            "project_id": pid,
            "tool_id": "model_infer",
            "node_id": "n_async",
            "task": "detect",
            "model": "yolov8n",
            "conf": 0.0,
            "sample_ids": [valid_ids[0], invalid_sid, 99999999],
            "annotation_set_id": "default",
            "image_source": "original",
            "mock_interval": 0.1,
            "name": "异步检测",
        })
        check("创建后台推理任务 201", rr.status_code == 201, rr.text)
        job = rr.json() if rr.status_code == 201 else {}
        job_id = int(job.get("id") or 0)
        check("推理任务标识 Mock 与统一字段",
              job.get("job_type") == "infer" and job.get("mock") is True
              and job.get("status") in ("pending", "running")
              and isinstance(job.get("logs"), list)
              and isinstance(job.get("result"), dict),
              str(job))
        running_seen = False
        partial_result = {}
        progress_samples = []
        deadline = time.time() + 4.0
        while time.time() < deadline:
            cur = client.get(f"/api/detection/tasks/{job_id}").json()
            st = cur.get("status")
            res = cur.get("result") or {}
            if st == "running":
                running_seen = True
                progress_samples.append(float(cur.get("progress") or 0.0))
                if res.get("total") == 3 and int(res.get("processed") or 0) < 3:
                    partial_result = res
                p = cur.get("message", "")
                if "推理中" in p or "已处理" in p:
                    partial_result = partial_result or res
            if st in ("success", "failed", "cancelled"):
                break
            time.sleep(0.015)
        final = _wait_task(client, job_id, ("success", "failed", "cancelled"))
        result = final.get("result") or {}
        check("后台推理返回中间运行状态与进度",
              running_seen and len(progress_samples) >= 1
              and any(0.0 <= p < 1.0 for p in progress_samples),
              f"running={running_seen} progress={progress_samples[:5]}")
        check("运行中 result 暴露总数/已处理进度",
              partial_result.get("total") == 3
              and int(partial_result.get("processed") or 0) < 3,
              str(partial_result))
        check("后台推理完成并统计失败样本",
              final.get("status") == "success"
              and result.get("total") == 3
              and result.get("processed") == 3
              and result.get("failed") == 2
              and int(result.get("total_results") or 0) > 0
              and len(result.get("failed_samples") or []) == 2,
              str(final))
        check("推理完成消息与日志含 Mock 与失败上下文",
              "[Mock]" in str(final.get("message", ""))
              and "失败 2" in str(final.get("message", ""))
              and any("推理失败" in line for line in (final.get("logs") or []))
              and any("[Mock]" in line for line in (final.get("logs") or [])),
              str(final.get("logs"))[-300:])
        rr = client.get(f"/api/samples/{valid_ids[0]}/annotations", params={
            "annotation_set_id": "default",
            "producer": "auto:model_infer:n_async:",
        })
        auto_anns = rr.json()
        check("异步推理结果写入节点与标注集前缀",
              len(auto_anns) == int(result.get("total_results") or -1)
              and all(a["annotation_set_id"] == "default" for a in auto_anns)
              and all(a["producer"] == "auto:model_infer:n_async:detect:mock"
                      for a in auto_anns),
              f"{len(auto_anns)} / {result.get('total_results')}")
        check("失败样本未生成标注",
              len(client.get(f"/api/samples/{invalid_sid}/annotations").json()) == 0)

        rr = client.get(f"/api/detection/tasks/{job_id}")
        check("单任务查询接口返回推理任务",
              rr.status_code == 200 and rr.json().get("id") == job_id
              and rr.json().get("job_type") == "infer")
        rr = client.get(f"/api/detection/projects/{pid}/inference-tasks")
        check("项目推理任务列表包含新任务",
              rr.status_code == 200
              and any(j.get("id") == job_id for j in rr.json()),
              rr.text[:200])
        rr = client.get(f"/api/projects/{pid}/jobs")
        check("训练池列表过滤推理任务",
              rr.status_code == 200
              and all(j.get("job_type") != "infer" for j in rr.json()),
              str(rr.json()))

        # 2. 取消运行中的后台推理任务
        rr = client.post("/api/detection/tasks", json={
            "project_id": pid,
            "tool_id": "model_infer",
            "node_id": "n_cancel",
            "task": "segment",
            "model": "yolov8n-seg",
            "conf": 0.1,
            "sample_ids": [valid_ids[0]] * 8,
            "annotation_set_id": "default",
            "mock_interval": 0.06,
        })
        cancel_id = rr.json()["id"]
        cancel_seen = False
        partial = {}
        deadline = time.time() + 4.0
        while time.time() < deadline:
            cur = client.get(f"/api/detection/tasks/{cancel_id}").json()
            res = cur.get("result") or {}
            if cur.get("status") == "running" and int(res.get("processed") or 0) >= 1 \
                    and int(res.get("processed") or 0) < 8:
                partial = cur
                cancel_seen = True
                break
            if cur.get("status") in ("success", "failed", "cancelled"):
                break
            time.sleep(0.02)
        check("取消前任务在运行中且有部分进度",
              cancel_seen and 1 <= int(partial["result"]["processed"]) < 8,
              str(partial.get("result")))
        rr = client.post(f"/api/detection/tasks/{cancel_id}/cancel")
        cancel_resp = rr.json() if rr.status_code == 200 else {}
        check("运行中推理任务接受取消请求",
              rr.status_code == 200
              and cancel_resp.get("cancel_requested") is True
              and "取消" in str(cancel_resp.get("message", "")),
              rr.text)
        cancelled = _wait_task(client, cancel_id, ("cancelled", "success", "failed"), 5.0)
        c_res = cancelled.get("result") or {}
        check("推理任务经检查点停止并保留部分统计",
              cancelled.get("status") == "cancelled"
              and 1 <= int(c_res.get("processed") or 0) < 8
              and int(c_res.get("total") or 0) == 8
              and float(cancelled.get("progress") or 0.0) < 1.0
              and "已取消" in str(cancelled.get("message", ""))
              and "已处理" in str(cancelled.get("message", "")),
              str(cancelled))

        # 3. 参数校验
        rr = client.post("/api/detection/tasks", json={
            "project_id": pid, "task": "detect", "sample_ids": [],
        })
        check("推理任务缺少样本返回 400", rr.status_code == 400, rr.text)
        rr = client.post("/api/detection/tasks", json={
            "project_id": pid, "task": "no_such", "sample_ids": [valid_ids[0]],
        })
        check("推理任务未知任务类型返回 400", rr.status_code == 400, rr.text)

        # 4. 推理页非阻塞交互（进度/取消/失败数）
        from PyQt6.QtWidgets import QApplication
        import frontend.tools_registry as tools_reg
        from frontend.api_client import ApiClient, set_api_client
        from frontend.session import RuntimeSession
        from frontend.ui.tools.detect_page import DetectPage

        tools_reg._load_defaults()
        app = QApplication.instance() or QApplication([])
        api = ApiClient(BASE)
        set_api_client(api)
        session = RuntimeSession()
        session.api = api
        session.sync_queue._api = api
        session.bind_project(pid, annotation_sets=[
            {"id": "default", "name": "默认分支", "labels": []},
        ], active_annotation_set_id="default")

        class FakeWs:
            def __init__(self, sess):
                self.session = sess
                self.messages = []
                self.refresh_count = 0

            def message(self, text, _ms=2000):
                self.messages.append(text)

            def refresh_all(self):
                self.refresh_count += 1

            def update_active_node_params(self, _values):
                pass

            def add_samples_dialog(self):
                pass

            def set_current_sample_index(self, _idx):
                pass

        ws = FakeWs(session)
        page = DetectPage(ws)
        mock_idx = page.engine_combo.findData("mock")
        if mock_idx >= 0:
            page.engine_combo.setCurrentIndex(mock_idx)
        page._mock_interval = 0.5
        page.resize(1100, 780)
        app.processEvents()
        cur = session.current()
        check("推理页加载当前样本", cur is not None and bool(cur.db_id))

        t0 = time.time()
        page.run_current()
        elapsed = time.time() - t0
        check("点击推理立即返回（非阻塞启动）",
              elapsed < 0.35 and page._task_id is not None,
              f"elapsed={elapsed:.3f}s task={page._task_id}")
        check("推理运行中禁用启动按钮并启用停止按钮",
              not page.btn_one.isEnabled() and not page.btn_all.isEnabled()
              and page.btn_cancel.isEnabled()
              and not page.task_progress.isHidden(),
              f"{page.btn_one.isEnabled()} / {page.btn_cancel.isEnabled()} / hidden={page.task_progress.isHidden()}")
        page._poll_task()
        check("推理页显示 Mock 运行状态",
              "Mock" in page.task_status_label.text()
              and ("推理" in page.task_status_label.text()),
              page.task_status_label.text())

        page._cancel_task()
        deadline = time.time() + 4.0
        while time.time() < deadline and page._task_id is not None:
            app.processEvents()
            page._poll_task()
            time.sleep(0.03)
        check("推理页取消后恢复空闲并显示取消状态",
              page._task_id is None and page.btn_one.isEnabled()
              and page.btn_cancel.isEnabled() is False
              and "已取消" in page.task_status_label.text(),
              page.task_status_label.text())

        page._mock_interval = 0.02
        page.run_all()
        deadline = time.time() + 5.0
        while time.time() < deadline and page._task_id is not None:
            app.processEvents()
            page._poll_task()
            time.sleep(0.03)
        label = page.task_status_label.text()
        check("全部样本推理完成显示进度与失败数",
              page._task_id is None and "推理完成" in label
              and "已处理 3/3" in label and "失败 1" in label
              and page.task_progress.value() == 100
              and page.btn_one.isEnabled() and page.btn_all.isEnabled(),
              label)
        check("推理完成后自动刷新结果与界面",
              ws.refresh_count >= 1 and len(ws.messages) >= 1,
              f"{ws.refresh_count} / {ws.messages[-2:]}")
        s_current = session.current()
        session.ensure_sample_loaded(s_current)
        check("当前样本已加载推理结果叠加",
              len([a for a in s_current.annotations if a.is_auto]) > 0,
              str(len(s_current.annotations)))
        page._task_timer.stop()
        page.deleteLater()
        app.processEvents()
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
