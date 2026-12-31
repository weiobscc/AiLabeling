"""数据集合并工具测试：多格式合并、策略/错误校验、后台任务、页面与流程衔接。

运行方式（项目根目录）：
    python tests\\test_p1_merge.py
"""
from __future__ import annotations

import json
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
PORT = 8206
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


def _wait_job(client: httpx.Client, job_id: int, statuses, timeout: float = 8.0) -> dict:
    deadline = time.time() + timeout
    job: dict = {}
    while time.time() < deadline:
        rr = client.get(f"/api/merge/tasks/{job_id}")
        if rr.status_code != 200:
            break
        job = rr.json()
        if job.get("status") in statuses:
            return job
        time.sleep(0.02)
    return job


def _img(path: str, color: str = "red", size=(64, 48)) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _write_yolo_det(root: str, classes, entries) -> str:
    """entries: [(split, filename, [label lines])]"""
    os.makedirs(root, exist_ok=True)
    for split, name, lines in entries:
        _img(os.path.join(root, "images", split, name))
        lbl = os.path.join(root, "labels", split, os.path.splitext(name)[0] + ".txt")
        os.makedirs(os.path.dirname(lbl), exist_ok=True)
        with open(lbl, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    with open(os.path.join(root, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write(
            f"path: {os.path.abspath(root)}\n"
            "train: images/train\nval: images/val\n"
            f"nc: {len(classes)}\nnames:\n{names}\n"
        )
    with open(os.path.join(root, "classes.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(classes) + "\n")
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "name": os.path.basename(root),
            "task_type": "yolo_det",
            "format": "yolo_det",
            "classes": list(classes),
            "images": len(entries),
            "boxes": sum(len(x[2]) for x in entries),
        }, fh, ensure_ascii=False, indent=2)
    return root


def _write_yolo_cls(root: str, classes, entries) -> str:
    """entries: [(split, class_name, filename)]"""
    os.makedirs(root, exist_ok=True)
    for split, cls_name, name in entries:
        _img(os.path.join(root, split, cls_name, name))
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "name": os.path.basename(root),
            "task_type": "yolo_cls",
            "format": "yolo_cls",
            "classes": list(classes),
            "images": len(entries),
            "boxes": len(entries),
        }, fh, ensure_ascii=False, indent=2)
    return root


def _write_paddle_det(root: str, lines) -> str:
    """lines: [(image_name, payload)]"""
    os.makedirs(root, exist_ok=True)
    out_lines = []
    for name, payload in lines:
        _img(os.path.join(root, "images", name))
        out_lines.append(f"images/{name}\t{payload}")
    with open(os.path.join(root, "label.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out_lines) + "\n")
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "name": os.path.basename(root),
            "task_type": "paddleocr_det",
            "format": "paddleocr_det",
            "classes": ["text"],
            "images": len(lines),
            "boxes": len(lines),
        }, fh, ensure_ascii=False, indent=2)
    return root


def _write_coco_det(root: str, classes, entries) -> str:
    """entries: [(filename, class_name, bbox)] single train split"""
    os.makedirs(root, exist_ok=True)
    cls_to_id = {c: i + 1 for i, c in enumerate(classes)}
    images = []
    anns = []
    for idx, (name, cls_name, bbox) in enumerate(entries, start=1):
        _img(os.path.join(root, "images", "train", name))
        images.append({
            "id": idx, "file_name": f"train/{name}",
            "width": 64, "height": 48,
        })
        anns.append({
            "id": idx, "image_id": idx, "category_id": cls_to_id[cls_name],
            "bbox": list(bbox), "area": float(bbox[2] * bbox[3]),
            "iscrowd": 0, "segmentation": [],
        })
    ann_dir = os.path.join(root, "annotations")
    os.makedirs(ann_dir, exist_ok=True)
    with open(os.path.join(ann_dir, "instances_train.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "images": images, "annotations": anns,
            "categories": [
                {"id": cls_to_id[c], "name": c} for c in classes
            ],
        }, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "name": os.path.basename(root),
            "task_type": "coco_det",
            "format": "coco_det",
            "classes": list(classes),
            "images": len(entries),
            "boxes": len(entries),
        }, fh, ensure_ascii=False, indent=2)
    return root


def _make_ocr_payload(texts):
    return json.dumps([
        {
            "transcription": t,
            "points": [[1, 1], [20, 1], [20, 12], [1, 12]],
        }
        for t in texts
    ], ensure_ascii=False)


def main() -> int:
    server = subprocess.Popen(
        [sys.executable, "-m", "backend.main", "--host", HOST, "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = httpx.Client(base_url=BASE, timeout=30.0, trust_env=False)
    tmp = tempfile.mkdtemp(prefix="ailabeling_p1_merge_")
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

        proj_root = os.path.join(tmp, "proj")
        rr = client.post("/api/projects", json={
            "name": "p1_merge_test", "root_dir": proj_root,
        })
        assert rr.status_code == 201, rr.text
        pid = rr.json()["id"]

        # 工具注册表
        rr = client.get("/api/tools/merge_dataset")
        meta = rr.json() if rr.status_code == 200 else {}
        check("工具注册表包含数据集合并工具",
              rr.status_code == 200
              and meta.get("name") == "数据集合并"
              and meta.get("kind") == "merge"
              and meta.get("page") == "merge"
              and any(p.get("key") == "dataset_paths"
                      for p in (meta.get("params") or [])),
              str(meta))

        # 构造测试数据集
        ds_y1 = _write_yolo_det(os.path.join(tmp, "yolo1"), ["cat"], [
            ("train", "a.png", ["0 0.5 0.5 0.2 0.2"]),
            ("val", "v.png", ["0 0.4 0.4 0.2 0.2"]),
        ])
        ds_y2 = _write_yolo_det(os.path.join(tmp, "yolo2"), ["dog"], [
            ("train", "a.png", ["0 0.3 0.3 0.1 0.1"]),
            ("train", "b.png", ["0 0.6 0.6 0.1 0.1"]),
        ])
        ds_ocr1 = _write_paddle_det(os.path.join(tmp, "ocr1"), [
            ("a.png", _make_ocr_payload(["hello"])),
        ])
        ds_ocr2 = _write_paddle_det(os.path.join(tmp, "ocr2"), [
            ("a.png", _make_ocr_payload(["first", "second"])),
            ("c.png", _make_ocr_payload(["third"])),
        ])
        ds_cls1 = _write_yolo_cls(os.path.join(tmp, "cls1"), ["cat"], [
            ("train", "cat", "a.png"),
            ("val", "cat", "v.png"),
        ])
        ds_cls2 = _write_yolo_cls(os.path.join(tmp, "cls2"), ["dog"], [
            ("train", "dog", "b.png"),
        ])
        ds_coco1 = _write_coco_det(os.path.join(tmp, "coco1"), ["cat"], [
            ("a.png", "cat", [1, 1, 20, 20]),
        ])
        ds_coco2 = _write_coco_det(os.path.join(tmp, "coco2"), ["dog"], [
            ("a.png", "dog", [2, 2, 18, 18]),
            ("b.png", "dog", [3, 3, 16, 16]),
        ])

        # 1. YOLO 检测：类别并集 + 重名重命名 + 保留划分
        out_yolo = os.path.join(tmp, "merged_yolo")
        rr = client.post("/api/merge/tasks", json={
            "project_id": pid,
            "dataset_paths": [ds_y1, ds_y2],
            "output_dir": out_yolo,
            "class_strategy": "union",
            "conflict_policy": "rename",
            "split_policy": "keep",
        })
        check("创建 YOLO 合并任务 201", rr.status_code == 201, rr.text)
        job = _wait_job(client, rr.json()["id"], ("success", "failed", "cancelled"))
        res = job.get("result") or {}
        check("YOLO 合并任务完成并按并集重映射类别",
              job.get("status") == "success"
              and res.get("exported_images") == 4
              and res.get("total_boxes") == 4
              and res.get("classes") == ["cat", "dog"]
              and res.get("splits", {}).get("train") == 3
              and res.get("splits", {}).get("val") == 1,
              str(job))
        label_train = os.path.join(out_yolo, "labels", "train")
        lbl_map = {}
        for fn in os.listdir(label_train) if os.path.isdir(label_train) else []:
            lines = open(os.path.join(label_train, fn), encoding="utf-8").read().splitlines()
            lbl_map[fn] = lines[0].split()[0] if lines else ""
        check("重名文件自动重命名并重映射 label 索引",
              lbl_map.get("a.txt") == "0"
              and lbl_map.get("a_1.txt") == "1"
              and lbl_map.get("b.txt") == "1"
              and os.path.isfile(os.path.join(out_yolo, "images", "train", "a_1.png"))
              and os.path.isfile(os.path.join(out_yolo, "labels", "val", "v.txt")),
              str(lbl_map))
        manifest = json.load(open(os.path.join(out_yolo, "manifest.json"), encoding="utf-8"))
        check("合并 manifest 记录来源与选项",
              manifest.get("merged") is True
              and len(manifest.get("merged_sources") or []) == 2
              and manifest.get("merge_options", {}).get("class_strategy") == "union"
              and manifest.get("splits", {}).get("counts", {}).get("train") == 3,
              str(manifest))
        check("合并任务日志包含输出目录与合并完成",
              any("合并" in line for line in (job.get("logs") or []))
              and "数据集合并完成" in str(job.get("message", "")),
              str(job.get("logs")))

        # 2. 默认输出目录：项目 datasets/merged_<类型>_<时间>
        rr = client.post("/api/merge/tasks", json={
            "project_id": pid,
            "dataset_paths": [ds_y1],
            "output_dir": "",
        })
        job_def = _wait_job(client, rr.json()["id"], ("success", "failed"))
        out_def = str((job_def.get("result") or {}).get("output_dir") or "")
        check("输出目录留空时自动生成到项目 datasets 下",
              job_def.get("status") == "success"
              and os.path.isfile(os.path.join(out_def, "manifest.json"))
              and os.path.normcase(os.path.abspath(out_def)).startswith(
                  os.path.normcase(os.path.abspath(os.path.join(proj_root, "datasets")))
              )
              and os.path.basename(out_def).startswith("merged_yolo_det_"),
              out_def)
        rr = client.get(f"/api/export/datasets/{pid}")
        ds_names = [d.get("name") for d in (rr.json() if rr.status_code == 200 else [])]
        check("合并结果可被数据集列表扫描到",
              rr.status_code == 200 and os.path.basename(out_def) in ds_names,
              str(ds_names))

        # 3. 严格类别不一致 / 混合类型失败
        rr = client.post("/api/merge/tasks", json={
            "project_id": pid,
            "dataset_paths": [ds_y1, ds_y2],
            "output_dir": os.path.join(tmp, "strict_fail"),
            "class_strategy": "strict",
        })
        job_strict = _wait_job(client, rr.json()["id"], ("success", "failed"))
        check("严格类别模式类别不一致失败并提示",
              job_strict.get("status") == "failed"
              and "类别不一致" in str(job_strict.get("message", "")),
              str(job_strict))
        rr = client.post("/api/merge/tasks", json={
            "project_id": pid,
            "dataset_paths": [ds_y1, ds_ocr1],
            "output_dir": os.path.join(tmp, "mixed_fail"),
        })
        job_mixed = _wait_job(client, rr.json()["id"], ("success", "failed"))
        check("不同类型数据集合并失败并提示",
              job_mixed.get("status") == "failed"
              and "同类型" in str(job_mixed.get("message", "")),
              str(job_mixed))

        # 4. 重新划分 / 冲突跳过
        out_resplit = os.path.join(tmp, "merged_resplit")
        rr = client.post("/api/merge/tasks", json={
            "project_id": pid,
            "dataset_paths": [ds_y1, ds_y2],
            "output_dir": out_resplit,
            "split_policy": "resplit",
            "val_ratio": 0.5,
            "test_ratio": 0.0,
        })
        job_resplit = _wait_job(client, rr.json()["id"], ("success", "failed"))
        res_split = job_resplit.get("result") or {}
        check("合并后重新划分按比例生成 train/val",
              job_resplit.get("status") == "success"
              and res_split.get("exported_images") == 4
              and res_split.get("splits", {}).get("train") == 2
              and res_split.get("splits", {}).get("val") == 2
              and res_split.get("splits", {}).get("test") == 0,
              str(res_split))
        out_skip = os.path.join(tmp, "merged_skip")
        rr = client.post("/api/merge/tasks", json={
            "project_id": pid,
            "dataset_paths": [ds_y1, ds_y2],
            "output_dir": out_skip,
            "conflict_policy": "skip",
        })
        job_skip = _wait_job(client, rr.json()["id"], ("success", "failed"))
        res_skip = job_skip.get("result") or {}
        check("冲突跳过策略跳过重名样本",
              job_skip.get("status") == "success"
              and res_skip.get("exported_images") == 3
              and res_skip.get("total_boxes") == 3
              and res_skip.get("skipped") == 1,
              str(res_skip))

        # 5. PaddleOCR 检测合并
        out_ocr = os.path.join(tmp, "merged_ocr")
        rr = client.post("/api/merge/tasks", json={
            "project_id": pid,
            "dataset_paths": [ds_ocr1, ds_ocr2],
            "output_dir": out_ocr,
        })
        job_ocr = _wait_job(client, rr.json()["id"], ("success", "failed"))
        res_ocr = job_ocr.get("result") or {}
        ocr_lines = []
        label_ocr = os.path.join(out_ocr, "label.txt")
        if os.path.isfile(label_ocr):
            ocr_lines = open(label_ocr, encoding="utf-8").read().splitlines()
        check("PaddleOCR 检测数据集合并（重名重命名+文本行合并）",
              job_ocr.get("status") == "success"
              and res_ocr.get("exported_images") == 3
              and res_ocr.get("total_boxes") == 4
              and len(ocr_lines) == 3
              and os.path.isfile(os.path.join(out_ocr, "images", "a_1.png"))
              and os.path.isfile(os.path.join(out_ocr, "images", "c.png")),
              f"{res_ocr} / {ocr_lines}")

        # 6. YOLO 分类数据集合并
        out_cls = os.path.join(tmp, "merged_cls")
        rr = client.post("/api/merge/tasks", json={
            "project_id": pid,
            "dataset_paths": [ds_cls1, ds_cls2],
            "output_dir": out_cls,
        })
        job_cls = _wait_job(client, rr.json()["id"], ("success", "failed"))
        res_cls = job_cls.get("result") or {}
        check("YOLO 分类数据集合并",
              job_cls.get("status") == "success"
              and res_cls.get("classes") == ["cat", "dog"]
              and res_cls.get("exported_images") == 3
              and os.path.isfile(os.path.join(out_cls, "train", "cat", "a.png"))
              and os.path.isfile(os.path.join(out_cls, "val", "cat", "v.png"))
              and os.path.isfile(os.path.join(out_cls, "train", "dog", "b.png"))
              and os.path.isfile(os.path.join(out_cls, "data.yaml")),
              str(res_cls))

        # 7. COCO 检测数据集合并
        out_coco = os.path.join(tmp, "merged_coco")
        rr = client.post("/api/merge/tasks", json={
            "project_id": pid,
            "dataset_paths": [ds_coco1, ds_coco2],
            "output_dir": out_coco,
        })
        job_coco = _wait_job(client, rr.json()["id"], ("success", "failed"))
        res_coco = job_coco.get("result") or {}
        coco_json_path = os.path.join(out_coco, "annotations", "instances_train.json")
        coco_out = (
            json.load(open(coco_json_path, encoding="utf-8"))
            if os.path.isfile(coco_json_path) else {}
        )
        check("COCO 检测数据集合并并重映射类别 ID",
              job_coco.get("status") == "success"
              and res_coco.get("images") is None
              and res_coco.get("exported_images") == 3
              and res_coco.get("total_boxes") == 3
              and res_coco.get("classes") == ["cat", "dog"]
              and len(coco_out.get("categories", [])) == 2
              and len(coco_out.get("images", [])) == 3
              and len(coco_out.get("annotations", [])) == 3
              and os.path.isfile(os.path.join(out_coco, "images", "train", "a_1.png")),
              f"{res_coco} / {coco_out}")

        # 8. 任务列表 / 取消 / 查询异常
        rr = client.get(f"/api/merge/projects/{pid}/merge-tasks")
        tasks = rr.json() if rr.status_code == 200 else []
        check("合并任务列表接口返回任务",
              rr.status_code == 200 and len(tasks) >= 6
              and all(t.get("job_type") == "merge_dataset" for t in tasks),
              str(len(tasks)))
        check("普通任务查询接口对合并任务类型隔离",
              client.get("/api/merge/tasks/99999999").status_code == 404)
        rr = client.post("/api/merge/tasks", json={
            "project_id": pid,
            "dataset_paths": [ds_y1, ds_y2],
            "output_dir": os.path.join(tmp, "merged_cancel"),
            "mock_interval": 0.12,
        })
        cancel_id = rr.json()["id"]
        deadline = time.time() + 3.0
        running = None
        while time.time() < deadline:
            cur = client.get(f"/api/merge/tasks/{cancel_id}").json()
            if cur.get("status") == "running":
                running = cur
                break
            if cur.get("status") in ("success", "failed", "cancelled"):
                break
            time.sleep(0.01)
        rr = client.post(f"/api/merge/tasks/{cancel_id}/cancel")
        check("运行中合并任务接受取消",
              rr.status_code == 200
              and (rr.json().get("cancel_requested") is True
                   or rr.json().get("status") == "cancelled"),
              rr.text)
        final_cancel = _wait_job(client, cancel_id, ("cancelled", "success", "failed"))
        check("合并任务取消后停止并提示覆盖规则",
              final_cancel.get("status") == "cancelled"
              and final_cancel.get("cancel_requested") is False
              and "已取消" in str(final_cancel.get("message", "")),
              f"{running} / {final_cancel}")

        # 9. 前端合并页：加载参数、后台任务、结果日志
        from PyQt6.QtWidgets import QApplication
        import frontend.tools_registry as tools_reg
        from frontend.api_client import ApiClient, set_api_client
        from frontend.ui.tools.merge_page import MergePage

        tools_reg._load_defaults()
        app = QApplication.instance() or QApplication([])
        api = ApiClient(BASE)
        set_api_client(api)

        class FakeSession:
            project_id = pid
            root_dir = proj_root

        class FakeWs:
            def __init__(self):
                self.session = FakeSession()
                self.messages = []
                self.params_updates = []

            def message(self, text, _ms=2000):
                self.messages.append(text)

            def update_active_node_params(self, values):
                self.params_updates.append(dict(values or {}))

        ws = FakeWs()
        page = MergePage(ws)
        page._task_timer.stop()
        merge_meta = tools_reg.TOOL_REGISTRY["merge_dataset"]
        params = tools_reg.default_params("merge_dataset")
        params.update({
            "dataset_paths": [ds_y1, ds_y2],
            "output_dir": os.path.join(tmp, "ui_merge"),
            "class_strategy": "union",
            "conflict_policy": "rename",
            "split_policy": "keep",
        })
        page.set_node("m1", "merge_dataset", merge_meta, params)
        page.refresh()
        check("合并页加载数据集目录与选项参数",
              page.dataset_paths() == [ds_y1, ds_y2]
              and page.paths_list.count() == 2
              and page.split_options.isHidden()
              and page.btn_start.isEnabled(),
              f"{page.dataset_paths()} / {page.split_options.isHidden()}")
        page.split_combo.setCurrentIndex(page.split_combo.findData("resplit"))
        check("切换重新划分后显示比例设置并同步节点参数",
              not page.split_options.isHidden()
              and ws.params_updates
              and ws.params_updates[-1].get("split_policy") == "resplit")
        page.split_combo.setCurrentIndex(page.split_combo.findData("keep"))
        t0 = time.time()
        page.start_merge()
        elapsed = time.time() - t0
        task_running = page._task_id is not None
        done_fast = page._task_id is None and "合并完成" in page.task_status_label.text()
        check("合并页启动后台任务非阻塞",
              elapsed < 0.8 and (task_running or done_fast),
              f"elapsed={elapsed:.3f} task={page._task_id} status={page.task_status_label.text()}")
        deadline = time.time() + 8.0
        while time.time() < deadline and page._task_id is not None:
            app.processEvents()
            page._poll_task()
            time.sleep(0.03)
        log_text = page.log.toPlainText()
        check("合并页完成后显示结果与日志",
              page._task_id is None
              and "合并完成" in page.task_status_label.text()
              and "合并来源" in log_text
              and "输出目录" in log_text
              and os.path.isfile(os.path.join(tmp, "ui_merge", "manifest.json"))
              and page.task_progress.value() == 100,
              f"{page.task_status_label.text()} / {log_text[:200]}")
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
