"""8.4 导出与预处理任务化测试：预览 image_source、后台导出/预处理进度与取消、导出页/预处理页交互。

运行方式（项目根目录）：
    python tests\\test_p1_export_tasks.py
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
PORT = 8204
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


def _wait_job(client: httpx.Client, getter, job_id: int, statuses, timeout: float = 8.0) -> dict:
    deadline = time.time() + timeout
    job: dict = {}
    while time.time() < deadline:
        rr = getter(job_id)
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
    tmp = tempfile.mkdtemp(prefix="ailabeling_p1_export_")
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
        for name, color in (("a.png", "red"), ("b.png", "green"), ("c.png", "blue")):
            Image.new("RGB", (320, 240), color).save(os.path.join(img_dir, name))
        rr = client.post("/api/projects", json={
            "name": "p1_export_tasks", "root_dir": os.path.join(tmp, "proj"),
        })
        assert rr.status_code == 201, rr.text
        pid = rr.json()["id"]
        pipeline_full = {
            "schema_version": 3,
            "nodes": [
                {"id": "n1", "tool_id": "image_loader", "params": {}, "level": 0},
                {"id": "n2", "tool_id": "preprocess_resize",
                 "params": {"width": 160, "height": 120, "keep_ratio": False},
                 "level": 1},
                {"id": "n3", "tool_id": "manual_label",
                 "params": {"annotation_set_id": "default"}, "level": 2},
                {"id": "n4", "tool_id": "export_dataset",
                 "params": {"format": "yolo_det"}, "level": 3},
            ],
            "links": [
                {"from": "n1", "to": "n2"},
                {"from": "n2", "to": "n3"},
                {"from": "n3", "to": "n4"},
            ],
        }
        client.put(f"/api/projects/{pid}/pipeline", json=pipeline_full)
        rr = client.post(f"/api/projects/{pid}/samples/scan",
                         params={"folder": img_dir, "recursive": True})
        sids = [row["id"] for row in rr.json()]
        check("扫描得到 3 张样本", len(sids) == 3, str(sids))
        for sid, coords in zip(sids[:2], ([10, 10, 110, 110], [20, 20, 120, 120])):
            client.post(f"/api/samples/{sid}/annotations", json={
                "label": "object", "coords": coords, "ann_type": "rect",
                "producer": "manual",
            })

        # 1. 预览统计支持 image_source 与预处理链提示
        rr = client.get(f"/api/export/preview/{pid}", params={
            "format": "yolo_det", "node_id": "n4", "image_source": "original",
        })
        st_orig = rr.json()
        check("原图预览统计正确（按上游标注集过滤）",
              rr.status_code == 200 and st_orig.get("images") == 2
              and st_orig.get("boxes") == 2 and st_orig.get("empty") == 1
              and st_orig.get("requested_image_source") == "original"
              and st_orig.get("image_source") == "original"
              and st_orig.get("preprocess_chain") == []
              and st_orig.get("fallback_note") == "",
              str(st_orig))
        rr = client.get(f"/api/export/preview/{pid}", params={
            "format": "yolo_det", "node_id": "n4", "image_source": "preprocessed",
        })
        st_pre = rr.json()
        check("预处理图预览返回上游预处理链与缓存提示",
              st_pre.get("requested_image_source") == "preprocessed"
              and st_pre.get("image_source") == "preprocessed"
              and st_pre.get("preprocess_chain") == ["preprocess_resize"]
              and st_pre.get("cached_derived") == 0
              and st_pre.get("fallback_note") == ""
              and st_pre.get("images") == 2,
              str(st_pre))

        pipeline_no_pre = {
            "schema_version": 3,
            "nodes": [
                {"id": "n1", "tool_id": "image_loader", "params": {}, "level": 0},
                {"id": "n3", "tool_id": "manual_label",
                 "params": {"annotation_set_id": "default"}, "level": 1},
            ],
            "links": [{"from": "n1", "to": "n3"}],
        }
        client.put(f"/api/projects/{pid}/pipeline", json=pipeline_no_pre)
        rr = client.get(f"/api/export/preview/{pid}", params={
            "format": "yolo_det", "node_id": "n3", "image_source": "preprocessed",
        })
        st_fb = rr.json()
        check("未配置预处理节点时预览给出回退提示",
              st_fb.get("image_source") == "original"
              and st_fb.get("preprocess_chain") == []
              and "未配置预处理节点" in str(st_fb.get("fallback_note", "")),
              str(st_fb))
        client.put(f"/api/projects/{pid}/pipeline", json=pipeline_full)

        # 2. 后台分支预处理任务：进度/缓存/取消
        rr = client.post("/api/preprocess/tasks", json={
            "project_id": pid, "node_id": "n4", "use_cache": True,
        })
        check("创建后台预处理任务 201", rr.status_code == 201, rr.text)
        pre_job = rr.json()
        check("预处理任务字段完整",
              pre_job.get("job_type") == "preprocess"
              and pre_job.get("status") in ("pending", "running")
              and isinstance(pre_job.get("logs"), list),
              str(pre_job))
        pre_done = _wait_job(
            client, lambda jid: client.get(f"/api/preprocess/tasks/{jid}"),
            pre_job["id"], ("success", "failed", "cancelled"),
        )
        pre_res = pre_done.get("result") or {}
        check("后台预处理任务完成并报告进度结果",
              pre_done.get("status") == "success"
              and float(pre_done.get("progress") or 0) == 1.0
              and pre_res.get("node_id") == "n4"
              and pre_res.get("ops") == ["preprocess_resize"]
              and pre_res.get("total") == 3
              and pre_res.get("processed") == 3
              and pre_res.get("generated") == 3
              and pre_res.get("cached") == 0
              and bool(pre_res.get("chain_hash")),
              str(pre_done))
        check("预处理日志包含开始/样本/完成信息",
              any("开始生成" in line for line in (pre_done.get("logs") or []))
              and any("预处理" in line for line in (pre_done.get("logs") or []))
              and "预处理完成" in str(pre_done.get("message", "")),
              str((pre_done.get("logs") or [])[:4]))
        chain_dirs = []
        chains_root = os.path.join(tmp, "proj", "derived", "chains")
        if os.path.isdir(chains_root):
            for fn in os.listdir(chains_root):
                d = os.path.join(chains_root, fn)
                if os.path.isdir(d):
                    chain_dirs.extend(os.listdir(d))
        check("预处理派生图按 chain_hash 落盘", len(chain_dirs) == 3, str(chain_dirs))

        rr = client.post("/api/preprocess/tasks", json={
            "project_id": pid, "node_id": "n4", "use_cache": True,
        })
        pre2 = _wait_job(
            client, lambda jid: client.get(f"/api/preprocess/tasks/{jid}"),
            rr.json()["id"], ("success", "failed", "cancelled"),
        )
        check("再次执行预处理任务命中缓存",
              pre2.get("status") == "success"
              and (pre2.get("result") or {}).get("cached") == 3
              and any("缓存命中" in line for line in (pre2.get("logs") or [])),
              str(pre2))

        rr = client.get(f"/api/export/preview/{pid}", params={
            "format": "yolo_det", "node_id": "n4", "image_source": "preprocessed",
        })
        check("预处理完成后预览显示缓存派生图数量",
              rr.json().get("cached_derived") == 3, rr.text[:200])

        rr = client.post("/api/preprocess/tasks", json={
            "project_id": pid, "node_id": "n4", "use_cache": False,
            "mock_interval": 0.15,
        })
        cancel_pre_id = rr.json()["id"]
        deadline = time.time() + 3.0
        running_pre = {}
        while time.time() < deadline:
            cur = client.get(f"/api/preprocess/tasks/{cancel_pre_id}").json()
            if cur.get("status") == "running":
                running_pre = cur
                break
            time.sleep(0.01)
        rr = client.post(f"/api/preprocess/tasks/{cancel_pre_id}/cancel")
        check("运行中预处理任务接受取消",
              rr.status_code == 200 and rr.json().get("cancel_requested") is True,
              rr.text)
        pre_cancel = _wait_job(
            client, lambda jid: client.get(f"/api/preprocess/tasks/{jid}"),
            cancel_pre_id, ("cancelled", "success", "failed"),
        )
        cpre = pre_cancel.get("result") or {}
        check("预处理任务取消后停止并保留部分进度",
              pre_cancel.get("status") == "cancelled"
              and float(pre_cancel.get("progress") or 0.0) < 1.0
              and int(cpre.get("processed") or 0) < int(cpre.get("total") or 3)
              and "已取消" in str(pre_cancel.get("message", "")),
              f"{running_pre.get('progress')} / {pre_cancel}")
        check("预处理任务列表接口包含任务",
              any(j.get("id") == pre_job["id"]
                  for j in client.get(
                      f"/api/preprocess/projects/{pid}/preprocess-tasks"
                  ).json()))

        # 3. 后台导出任务：原图/预处理图/PaddleOCR/失败/取消
        export_root = os.path.join(tmp, "exports")
        rr = client.post("/api/export/dataset/tasks", json={
            "project_id": pid, "output_dir": export_root,
            "format": "yolo_det", "node_id": "n4",
            "image_source": "original", "val_ratio": 0.0, "test_ratio": 0.0,
        })
        check("创建后台导出任务 201", rr.status_code == 201, rr.text)
        exp_job = rr.json()
        check("导出任务字段完整",
              exp_job.get("job_type") == "export_dataset"
              and exp_job.get("mock") is False
              and exp_job.get("status") in ("pending", "running"),
              str(exp_job))
        exp_done = _wait_job(
            client, lambda jid: client.get(f"/api/export/tasks/{jid}"),
            exp_job["id"], ("success", "failed", "cancelled"),
        )
        exp_res = exp_done.get("result") or {}
        out_dir = exp_res.get("output_dir", "")
        check("后台导出任务完成并返回产物信息",
              exp_done.get("status") == "success"
              and float(exp_done.get("progress") or 0) == 1.0
              and os.path.normpath(out_dir)
              == os.path.normpath(os.path.join(export_root, "yolo_det"))
              and exp_res.get("exported_images") == 2
              and exp_res.get("total_boxes") == 2
              and exp_res.get("classes") == ["object"]
              and "导出完成" in str(exp_done.get("message", "")),
              str(exp_done))
        check("导出任务日志记录阶段进度",
              any("写入" in line for line in (exp_done.get("logs") or []))
              and any("导出完成" in line for line in (exp_done.get("logs") or [])),
              str((exp_done.get("logs") or [])[-4:]))
        check("导出文件已落盘",
              os.path.isfile(os.path.join(out_dir, "data.yaml"))
              and os.path.isdir(os.path.join(out_dir, "images", "train"))
              and os.path.isfile(os.path.join(out_dir, "manifest.json")))
        check("导出任务查询/列表接口正常且不混入训练池",
              client.get(f"/api/export/tasks/{exp_job['id']}").status_code == 200
              and any(j.get("id") == exp_job["id"]
                      for j in client.get(
                          f"/api/export/projects/{pid}/export-tasks"
                      ).json())
              and all(j.get("job_type") != "export_dataset"
                      for j in client.get(f"/api/projects/{pid}/jobs").json()))
        check("非导出任务查询导出接口返回 404",
              client.get("/api/export/tasks/99999999").status_code == 404)

        rr = client.post("/api/export/dataset/tasks", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "export_pre"),
            "format": "yolo_det", "node_id": "n4",
            "image_source": "preprocessed", "val_ratio": 0.0, "test_ratio": 0.0,
        })
        exp_pre = _wait_job(
            client, lambda jid: client.get(f"/api/export/tasks/{jid}"),
            rr.json()["id"], ("success", "failed", "cancelled"),
        )
        exp_pre_res = exp_pre.get("result") or {}
        check("后台导出支持预处理图来源",
              exp_pre.get("status") == "success"
              and exp_pre_res.get("image_source") == "preprocessed"
              and exp_pre_res.get("exported_images") == 2,
              str(exp_pre))
        pre_out = exp_pre_res.get("output_dir", "")
        img_files = []
        img_train = os.path.join(pre_out, "images", "train")
        if os.path.isdir(img_train):
            img_files = os.listdir(img_train)
        if img_files:
            with Image.open(os.path.join(img_train, img_files[0])) as im:
                check("预处理图导出图片尺寸为 160x120", im.size == (160, 120), str(im.size))
        else:
            check("预处理图导出图片尺寸为 160x120", False, "no image")
        manifest_path = os.path.join(pre_out, "manifest.json")
        manifest = {}
        if os.path.isfile(manifest_path):
            import json as _json
            manifest = _json.load(open(manifest_path, encoding="utf-8"))
        check("预处理图导出 manifest 记录图片源与链",
              manifest.get("image_source") == "preprocessed"
              and manifest.get("preprocess_chain") == ["preprocess_resize"],
              str(manifest))

        rr = client.post("/api/export/paddleocr/tasks", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "export_ocr"),
            "mode": "det", "node_id": "n4", "image_source": "original",
        })
        ocr_done = _wait_job(
            client, lambda jid: client.get(f"/api/export/tasks/{jid}"),
            rr.json()["id"], ("success", "failed", "cancelled"),
        )
        ocr_res = ocr_done.get("result") or {}
        ocr_dir = ocr_res.get("output_dir", "")
        check("后台 PaddleOCR 导出任务完成",
              ocr_done.get("status") == "success"
              and os.path.normpath(ocr_dir)
              == os.path.normpath(os.path.join(tmp, "export_ocr", "paddleocr_det"))
              and ocr_res.get("exported_images") == 2
              and ocr_res.get("total_boxes") == 2
              and os.path.isfile(os.path.join(ocr_dir, "label.txt"))
              and os.path.getsize(os.path.join(ocr_dir, "label.txt")) > 0,
              str(ocr_done))

        blocked = os.path.join(tmp, "blocked_file")
        with open(blocked, "w", encoding="utf-8") as fh:
            fh.write("file")
        rr = client.post("/api/export/dataset/tasks", json={
            "project_id": pid, "output_dir": blocked, "format": "yolo_det",
            "node_id": "n4", "val_ratio": 0.0, "test_ratio": 0.0,
        })
        fail_job = _wait_job(
            client, lambda jid: client.get(f"/api/export/tasks/{jid}"),
            rr.json()["id"], ("success", "failed", "cancelled"),
        )
        check("导出任务失败保留错误上下文",
              fail_job.get("status") == "failed"
              and bool(fail_job.get("message"))
              and any("任务失败" in line for line in (fail_job.get("logs") or [])),
              str(fail_job))

        rr = client.post("/api/export/dataset/tasks", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "export_cancel"),
            "format": "yolo_det", "node_id": "n4",
            "val_ratio": 0.0, "test_ratio": 0.0, "mock_interval": 0.15,
        })
        cancel_exp_id = rr.json()["id"]
        deadline = time.time() + 3.0
        running_exp = []
        while time.time() < deadline:
            cur = client.get(f"/api/export/tasks/{cancel_exp_id}").json()
            if cur.get("status") == "running" and float(cur.get("progress") or 0) > 0:
                running_exp.append(cur)
                break
            if cur.get("status") in ("success", "failed", "cancelled"):
                break
            time.sleep(0.01)
        rr = client.post(f"/api/export/tasks/{cancel_exp_id}/cancel")
        check("运行中导出任务接受取消",
              rr.status_code == 200 and rr.json().get("cancel_requested") is True,
              rr.text)
        exp_cancel = _wait_job(
            client, lambda jid: client.get(f"/api/export/tasks/{jid}"),
            cancel_exp_id, ("cancelled", "success", "failed"),
        )
        check("导出任务取消后停止并提示部分文件规则",
              exp_cancel.get("status") == "cancelled"
              and float(exp_cancel.get("progress") or 0.0) < 1.0
              and "已取消" in str(exp_cancel.get("message", ""))
              and "重跑将覆盖目标目录" in str(exp_cancel.get("message", ""))
              and any("取消" in line or "停止" in line
                      for line in (exp_cancel.get("logs") or [])),
              f"{len(running_exp)} / {exp_cancel}")

        # 4. 导出页：异步预览 + 预处理来源提示 + 后台生成
        from PyQt6.QtWidgets import QApplication
        import frontend.tools_registry as tools_reg
        from frontend.api_client import ApiClient, set_api_client
        from frontend.session import RuntimeSession
        from frontend.ui.tools.export_page import ExportPage
        from frontend.ui.tools.preprocess_page import PreprocessPage

        tools_reg._load_defaults()
        app = QApplication.instance() or QApplication([])
        api = ApiClient(BASE)
        set_api_client(api)
        session = RuntimeSession()
        session.api = api
        session.sync_queue._api = api
        session.bind_project(pid, annotation_sets=[
            {"id": "default", "name": "默认标注集", "labels": []},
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

        def wait_until(cond, timeout=6.0):
            end = time.time() + timeout
            while time.time() < end:
                app.processEvents()
                if cond():
                    return True
                time.sleep(0.02)
            app.processEvents()
            return cond()

        ws = FakeWs(session)
        page = ExportPage(ws)
        page._task_timer.stop()
        exp_meta = tools_reg.TOOL_REGISTRY["export_dataset"]
        page.set_node(
            "n4", "export_dataset", exp_meta,
            tools_reg.default_params("export_dataset"),
        )
        page.refresh()
        check("导出页初始化即开始异步统计",
              "正在统计" in page.preview_label.text()
              or "图片源" in page.preview_label.text(),
              page.preview_label.text())
        check("异步预览完成后显示原图统计",
              wait_until(lambda: "正在统计" not in page.preview_label.text())
              and "图片源：原图" in page.preview_label.text()
              and "将导出：2 张图" in page.preview_label.text(),
              page.preview_label.text())
        page.source_combo.setCurrentIndex(page.source_combo.findData("preprocessed"))
        page.refresh()
        check("切换预处理图后预览异步显示分支链与缓存",
              wait_until(lambda: "正在统计" not in page.preview_label.text())
              and "流程预处理后" in page.preview_label.text()
              and "preprocess_resize" in page.preview_label.text()
              and "已缓存派生图 3 张" in page.preview_label.text(),
              page.preview_label.text())

        page.source_combo.setCurrentIndex(page.source_combo.findData("original"))
        ui_out = os.path.join(tmp, "ui_export")
        page._manual_dir = True
        page.dir_edit.setText(ui_out)
        page.refresh()
        wait_until(lambda: "正在统计" not in page.preview_label.text())
        t0 = time.time()
        page.generate()
        elapsed = time.time() - t0
        running_ui = page._task_id is not None
        fast_done = page._task_id is None and "导出完成" in page.task_status_label.text()
        check("导出生成立即返回并进入后台状态",
              elapsed < 0.8 and (running_ui or fast_done)
              and (fast_done or (
                  not page.btn_generate.isEnabled()
                  and page.btn_cancel_task.isEnabled()
                  and not page.task_progress.isHidden()
              )),
              f"elapsed={elapsed:.3f} task={page._task_id} label={page.task_status_label.text()}")
        deadline = time.time() + 8.0
        while time.time() < deadline and page._task_id is not None:
            app.processEvents()
            page._poll_task()
            time.sleep(0.03)
        check("导出页后台任务完成后显示日志与产物",
              page._task_id is None and "导出完成" in page.task_status_label.text()
              and "生成产物" in page.log.toPlainText()
              and "data.yaml" in page.log.toPlainText()
              and page.task_progress.value() == 100
              and page.btn_generate.isEnabled(),
              f"{page.task_status_label.text()} / {page.log.toPlainText()[:120]}")
        check("导出页产物已写入 I/O 目录",
              os.path.isfile(os.path.join(ui_out, "yolo_det", "data.yaml")))
        check("导出完成自动刷新预览统计",
              wait_until(lambda: "正在统计" not in page.preview_label.text())
              and "图片源：原图" in page.preview_label.text(),
              page.preview_label.text())
        exp_meta = tools_reg.TOOL_REGISTRY["export_dataset"]
        ocr_params = tools_reg.default_params("export_dataset")
        ocr_params["format"] = "paddleocr_rec"
        page.set_node("n4", "export_dataset", exp_meta, ocr_params)
        check("统一导出页支持 PaddleOCR 格式并隐藏划分设置",
              page._is_ocr() and page._mode() == "rec"
              and page.split_options.isHidden()
              and "PaddleOCR 识别 rec" in page.title.text()
              and page._format_folder() == "paddleocr_rec",
              f"{page._format()} / {page.title.text()}")
        merge_params = tools_reg.default_params("export_dataset")
        merge_params.update({"format": "yolo_det", "merge_sources": True})
        page.set_node("n4", "export_dataset", exp_meta, merge_params)
        check("导出页勾选合并上游来源并写入导出设置",
              page.chk_merge_sources.isChecked()
              and page._collect_params().get("merge_sources") is True
              and page._target_dir() == os.path.join(page._current_dir(), "yolo_det"),
              f"{page._collect_params()} / {page._target_dir()}")
        page._task_timer.stop()
        page.deleteLater()

        # 5. 预处理页：整批任务进度
        ws2 = FakeWs(session)
        pre_page = PreprocessPage(ws2)
        pre_page._task_timer.stop()
        pre_page._mock_interval = 0.12
        t0 = time.time()
        pre_page.run_chain_batch()
        elapsed = time.time() - t0
        pre_running = pre_page._task_id is not None
        pre_fast_done = (
            pre_page._task_id is None
            and "预处理完成" in pre_page.task_status_label.text()
        )
        check("预处理页整批任务非阻塞启动",
              elapsed < 0.8 and (pre_running or pre_fast_done)
              and (pre_fast_done or pre_page.btn_stop_task.isEnabled()),
              f"elapsed={elapsed:.3f} task={pre_page._task_id} label={pre_page.task_status_label.text()}")
        deadline = time.time() + 8.0
        while time.time() < deadline and pre_page._task_id is not None:
            app.processEvents()
            pre_page._poll_task()
            time.sleep(0.03)
        check("预处理页整批任务完成并显示进度",
              pre_page._task_id is None
              and "预处理完成" in pre_page.task_status_label.text()
              and pre_page.task_progress.value() == 100
              and pre_page.btn_run_batch.isEnabled(),
              pre_page.task_status_label.text())
        pre_page._task_timer.stop()
        pre_page.deleteLater()

        # 5.1 预处理页：原图/预览切换（内存预览不落盘）
        import base64 as _b64
        import frontend.ui.tools.preprocess_page as pre_mod
        sample_now = session.current()
        img_bytes = b""
        if sample_now is not None and os.path.isfile(sample_now.path):
            img_bytes = open(sample_now.path, "rb").read()
        b64_img = _b64.b64encode(img_bytes).decode("ascii")

        class FakePreviewApi:
            def __init__(self):
                self.calls = []

            def preview_preprocess_node(self, project_id, node_id="", sample_id=0, include_self=True):
                self.calls.append((project_id, node_id, int(sample_id), include_self))
                return {
                    "node_id": node_id, "sample_id": sample_id,
                    "ops": ["preprocess_resize"],
                    "image_base64": b64_img,
                    "width": 160, "height": 120,
                    "affine": [0.5, 0, 0, 0, 0.5, 0],
                    "chain_hash": "chain_preview",
                }

        ws3 = FakeWs(session)
        pre_view = PreprocessPage(ws3)
        pre_view._task_timer.stop()
        pre_meta = tools_reg.TOOL_REGISTRY["preprocess_resize"]
        pre_view.set_node(
            "n2", "preprocess_resize", pre_meta,
            tools_reg.default_params("preprocess_resize"),
        )
        pre_view.refresh()
        orig_get_pre_api = pre_mod.get_api_client
        fake_preview = FakePreviewApi()
        pre_mod.get_api_client = lambda: fake_preview
        try:
            pre_view.btn_preview.setChecked(True)
            preview_on = wait_until(
                lambda: pre_view.btn_preview.isChecked()
                and pre_view.btn_preview.text() == "查看原图"
                and bool(pre_view._last_preview_chain)
                and bool(fake_preview.calls)
                and pre_view.canvas._current_path.startswith("preview:"),
                timeout=3.0,
            )
            pre_view.btn_preview.setChecked(False)
            app.processEvents()
            preview_off = (
                not pre_view.btn_preview.isChecked()
                and pre_view.btn_preview.text() == "预览预处理效果"
                and pre_view.canvas._current_path == (sample_now.path if sample_now else "")
            )
        finally:
            pre_mod.get_api_client = orig_get_pre_api
        check("预处理页预览按钮异步切换原图与预览（内存预览）",
              preview_on and preview_off,
              f"on={preview_on} off={preview_off} path={pre_view.canvas._current_path}")

        # 5.2 预览请求防抖：高频触发只回调最新一次
        from frontend.ui.tools.preview_async import AsyncPreviewRequester
        debounce_hits = []
        debounce_req = AsyncPreviewRequester(delay_ms=80)
        debounce_req.ready.connect(lambda tok, val: debounce_hits.append((tok, val)))
        debounce_req.request(lambda: "first")
        app.processEvents()
        debounce_req.request(lambda: "second")
        wait_until(lambda: bool(debounce_hits), timeout=2.0)
        check("预览请求防抖合并且只回调最新结果",
              len(debounce_hits) == 1 and debounce_hits[0][1] == "second",
              str(debounce_hits))
        debounce_req.cancel()
        pre_view._task_timer.stop()
        pre_view.deleteLater()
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
