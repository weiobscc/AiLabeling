"""项目文件夹快照与导入测试：便携快照自动维护、zip/文件夹导入后继续标注、主页按钮。"""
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
PORT = 8208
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


def _wait_ready(client: httpx.Client) -> bool:
    for _ in range(40):
        try:
            if client.get("/api/health").status_code == 200:
                return True
        except Exception:
            time.sleep(0.25)
    return False


def main() -> int:
    os.chdir(_ROOT)
    server = subprocess.Popen(
        [sys.executable, "-m", "backend.main", "--host", HOST, "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = httpx.Client(base_url=BASE, timeout=30.0, trust_env=False)
    tmp = tempfile.mkdtemp(prefix="ailabeling_project_import_")
    created_ids: list = []
    imported_root = os.path.join(tmp, "imported_zip")
    try:
        if not _wait_ready(client):
            print("backend not ready")
            return 1
        suffix = str(time.time_ns())[-8:]
        base_name = f"portable_proj_{suffix}"
        img_dir = os.path.join(tmp, "imgs")
        os.makedirs(img_dir, exist_ok=True)
        Image.new("RGB", (320, 240), "red").save(os.path.join(img_dir, "a.png"))
        Image.new("RGB", (320, 240), "green").save(os.path.join(img_dir, "b.png"))
        root_dir = os.path.join(tmp, base_name)

        rr = client.post("/api/projects", json={"name": base_name, "root_dir": root_dir})
        check("创建源项目 201", rr.status_code == 201, rr.text)
        pid = rr.json()["id"]
        created_ids.append(pid)

        rr = client.put(f"/api/projects/{pid}/pipeline", json={
            "schema_version": 3,
            "nodes": [
                {"id": "n1", "tool_id": "image_loader", "params": {"folder": img_dir}, "level": 0},
                {"id": "p1", "tool_id": "preprocess_resize",
                 "params": {"width": 160, "height": 120}, "level": 1},
                {"id": "m1", "tool_id": "manual_label",
                 "params": {"annotation_set_id": "set_a"}, "level": 2, "order": 0},
                {"id": "o1", "tool_id": "ocr_label",
                 "params": {"annotation_set_id": "set_c"}, "level": 2, "order": 1},
                {"id": "e1", "tool_id": "export_dataset",
                 "params": {"format": "yolo_det", "output_dir": os.path.join(root_dir, "datasets")},
                 "level": 3},
            ],
            "links": [
                {"from": "n1", "to": "p1"},
                {"from": "p1", "to": "m1"},
                {"from": "p1", "to": "o1"},
                {"from": "m1", "to": "e1"},
                {"from": "o1", "to": "e1"},
            ],
        })
        check("保存源流程 200", rr.status_code == 200, rr.text)
        rr = client.put(f"/api/projects/{pid}/annotation-sets/set_a", json={
            "name": "人工集A", "labels": ["cat", "dog"],
        })
        check("更新标注集元数据 200", rr.status_code == 200, rr.text)

        rr = client.post(f"/api/projects/{pid}/samples/scan",
                         params={"folder": img_dir, "recursive": True})
        check("扫描图片样本 200", rr.status_code == 200 and len(rr.json()) == 2, rr.text)
        r = client.get(f"/api/projects/{pid}/samples")
        samples = r.json()
        check("源项目样本 2 条", r.status_code == 200 and len(samples) == 2, r.text)
        s1, s2 = samples[0]["id"], samples[1]["id"]

        client.post(f"/api/projects/{pid}/labels", json={"name": "cat"})
        client.post(f"/api/projects/{pid}/labels", json={"name": "dog"})
        rr = client.post(f"/api/samples/{s1}/annotations/batch", json={
            "delete": [],
            "annotation_set_id": "set_a",
            "upsert": [{
                "ann_id": "imp-a1", "type": "rect", "label": "cat",
                "coords": [10, 10, 80, 60], "producer": "manual",
                "annotation_set_id": "set_a",
            }],
        })
        check("写入人工标注 200", rr.status_code == 200 and len(rr.json()) == 1, rr.text)
        rr = client.post(f"/api/samples/{s2}/annotations/batch", json={
            "delete": [],
            "annotation_set_id": "set_c",
            "upsert": [{
                "ann_id": "imp-o1", "type": "ocr_quad", "label": "text",
                "coords": [[5, 5], [100, 5], [100, 40], [5, 40]],
                "text": "HELLO", "producer": "manual",
                "annotation_set_id": "set_c",
            }],
        })
        check("写入 OCR 标注 200", rr.status_code == 200 and len(rr.json()) == 1, rr.text)
        rr = client.put(f"/api/samples/{s2}", json={"status": "skipped"})
        check("更新样本跳过状态 200", rr.status_code == 200, rr.text)

        # 1. 快照自动维护
        snapshot_path = os.path.join(root_dir, "project.json")
        check("项目目录自动生成 project.json", os.path.isfile(snapshot_path))
        manifest = {}
        if os.path.isfile(snapshot_path):
            manifest = json.load(open(snapshot_path, encoding="utf-8"))
        check("快照格式与 schema 正确",
              manifest.get("format") == "ailabeling_project"
              and manifest.get("schema_version") == 1,
              str(manifest)[:200])
        check("快照包含项目流程/标签/标注集",
              manifest.get("project", {}).get("pipeline", {}).get("schema_version") == 3
              and "cat" in (manifest.get("labels") or [])
              and any(x.get("id") == "set_a" and x.get("name") == "人工集A"
                      for x in (manifest.get("annotation_sets") or [])),
              str(manifest.get("annotation_sets"))[:200])
        entries = manifest.get("samples") or []
        check("快照样本 2 条且状态保留",
              len(entries) == 2
              and any(e.get("status") == "skipped" for e in entries),
              str(entries)[:300])
        portable_imgs = [e.get("path", "") for e in entries]
        check("图片便携副本已写入项目 images 目录",
              len(portable_imgs) == 2
              and all(p.startswith("images/") and os.path.isfile(os.path.join(root_dir, p))
                      for p in portable_imgs),
              str(portable_imgs))
        sidecars = []
        for e in entries:
            rel = e.get("annotations_file", "")
            if rel:
                sc_path = os.path.join(root_dir, rel)
                sidecars.append(os.path.isfile(sc_path))
        check("每个样本标注侧车文件存在", len(sidecars) == 2 and all(sidecars), str(sidecars))
        ann_map = {}
        for e in entries:
            sc_path = os.path.join(root_dir, e.get("annotations_file", ""))
            if os.path.isfile(sc_path):
                ann_map[os.path.basename(e.get("original_path", ""))] = json.load(
                    open(sc_path, encoding="utf-8")
                )
        check("快照记录最新标注内容",
              len((ann_map.get("a.png") or {}).get("annotations") or []) == 1
              and (ann_map.get("b.png") or {}).get("annotations", [{}])[0].get("text") == "HELLO",
              str(ann_map)[:300])

        # 2. 压缩项目文件夹并从 zip 导入
        archive_base = os.path.join(tmp, "portable_export")
        archive_path = shutil.make_archive(
            archive_base, "zip", root_dir=os.path.dirname(root_dir),
            base_dir=os.path.basename(root_dir),
        )
        rr = client.post("/api/projects/import", json={
            "source_path": archive_path, "root_dir": imported_root,
        })
        check("导入项目 zip 201", rr.status_code == 201, rr.text)
        if rr.status_code != 201:
            return 1
        report = rr.json()
        imp = report.get("project") or {}
        imp_id = int(imp.get("id") or 0)
        if imp_id:
            created_ids.append(imp_id)
        check("导入摘要统计正确",
              report.get("samples_imported") == 2
              and report.get("annotations_imported") == 2
              and "cat" in (imp.get("labels") or [])
              and "dog" in (imp.get("labels") or []),
              json.dumps(report, ensure_ascii=False)[:300])
        imp_name = str(imp.get("name") or "")
        check("重名项目自动避让", imp_name.startswith(base_name) and imp_name != base_name, imp_name)
        check("导入项目 root_dir 指向新目录",
              os.path.normpath(imp.get("root_dir", "")) == os.path.normpath(imported_root),
              imp.get("root_dir", ""))
        imp_nodes = {n.get("id"): n for n in (imp.get("pipeline") or {}).get("nodes", [])}
        imp_manual_set = ((imp_nodes.get("m1") or {}).get("params") or {}).get("annotation_set_id")
        imp_ocr_set = ((imp_nodes.get("o1") or {}).get("params") or {}).get("annotation_set_id")
        check("导入标注集 ID 冲突已重映射",
              bool(imp_manual_set) and imp_manual_set != "set_a"
              and bool(imp_ocr_set) and imp_ocr_set != "set_c",
              f"manual={imp_manual_set} ocr={imp_ocr_set}")
        check("导入流程 image_loader 目录重映射到新项目",
              os.path.normpath(((imp_nodes.get("n1") or {}).get("params") or {}).get("folder", ""))
              == os.path.normpath(os.path.join(imported_root, "images")),
              str((imp_nodes.get("n1") or {}).get("params")))
        imp_sets = client.get(f"/api/projects/{imp_id}/annotation-sets").json()
        check("导入标注集元数据恢复",
              any(x.get("id") == imp_manual_set and x.get("name") == "人工集A"
                  and x.get("labels") == ["cat", "dog"] for x in imp_sets),
              str(imp_sets)[:300])

        imp_samples = client.get(f"/api/projects/{imp_id}/samples").json()
        check("导入样本 2 条且路径位于新目录",
              len(imp_samples) == 2
              and all(os.path.normpath(s["path"]).startswith(os.path.normpath(imported_root))
                      and os.path.isfile(s["path"]) for s in imp_samples),
              str(imp_samples)[:300])
        imp_by_name = {os.path.basename(s["path"]): s for s in imp_samples}
        check("导入保留样本跳过状态",
              any(s.get("status") == "skipped" for s in imp_samples),
              str([s.get("status") for s in imp_samples]))
        det = client.post("/api/samples/details", json={
            "ids": [s["id"] for s in imp_samples],
            "annotation_set_id": imp_manual_set,
        }).json()
        manual_sm = next((d for d in det if os.path.basename(d["path"]) == "a.png"), None)
        check("导入人工标注可按映射标注集读取",
              manual_sm is not None
              and len(manual_sm.get("annotations") or []) == 1
              and manual_sm["annotations"][0].get("label") == "cat",
              str(manual_sm)[:300])
        det_ocr = client.post("/api/samples/details", json={
            "ids": [s["id"] for s in imp_samples],
            "annotation_set_id": imp_ocr_set,
        }).json()
        ocr_sm = next((d for d in det_ocr if os.path.basename(d["path"]) == "b.png"), None)
        check("导入 OCR 标注可按映射标注集读取",
              ocr_sm is not None
              and len(ocr_sm.get("annotations") or []) == 1
              and ocr_sm["annotations"][0].get("text") == "HELLO",
              str(ocr_sm)[:300])

        # 导入后继续标注
        imp_s1 = imp_by_name.get("a.png", {}).get("id")
        rr = client.post(f"/api/samples/{imp_s1}/annotations/batch", json={
            "delete": [],
            "annotation_set_id": imp_manual_set,
            "upsert": [{
                "ann_id": "imp-a2", "type": "rect", "label": "dog",
                "coords": [50, 50, 100, 100], "producer": "manual",
                "annotation_set_id": imp_manual_set,
            }],
        })
        check("导入后可继续新增标注",
              rr.status_code == 200 and len(rr.json()) == 2, rr.text)
        stats = client.get(f"/api/projects/{imp_id}/label-stats",
                           params={"annotation_set_id": imp_manual_set}).json()
        check("导入后标签统计包含新标注", stats.get("cat") == 1 and stats.get("dog") == 1, str(stats))
        imp_manifest = {}
        imp_manifest_path = os.path.join(imported_root, "project.json")
        if os.path.isfile(imp_manifest_path):
            imp_manifest = json.load(open(imp_manifest_path, encoding="utf-8"))
        imp_sidecar = None
        for e in imp_manifest.get("samples") or []:
            if os.path.basename(e.get("original_path", "")) == "a.png" or "a.png" in e.get("path", ""):
                sc = os.path.join(imported_root, e.get("annotations_file", ""))
                if os.path.isfile(sc):
                    imp_sidecar = json.load(open(sc, encoding="utf-8"))
        check("导入后修改会同步更新新目录快照",
              imp_sidecar is not None
              and len(imp_sidecar.get("annotations") or []) == 2,
              str(imp_sidecar)[:200])

        # 3. 直接导入未压缩的项目文件夹
        folder_name = f"portable_folder_{suffix}"
        folder_root = os.path.join(tmp, folder_name)
        shutil.copytree(root_dir, folder_root)
        rr = client.post("/api/projects/import", json={
            "source_path": folder_root, "name": folder_name,
        })
        check("导入项目文件夹 201", rr.status_code == 201, rr.text)
        if rr.status_code == 201:
            rep2 = rr.json()
            pid2 = int((rep2.get("project") or {}).get("id") or 0)
            if pid2:
                created_ids.append(pid2)
            check("文件夹导入统计正确",
                  rep2.get("samples_imported") == 2
                  and rep2.get("annotations_imported") == 2,
                  json.dumps(rep2, ensure_ascii=False)[:200])
            imp_root2 = (rep2.get("project") or {}).get("root_dir", "")
            check("文件夹导入自动复制到本地项目目录",
                  os.path.isdir(imp_root2)
                  and os.path.normpath(imp_root2) != os.path.normpath(folder_root)
                  and os.path.isfile(os.path.join(imp_root2, "project.json")),
                  imp_root2)

        # 4. 无效来源错误提示
        empty_dir = os.path.join(tmp, "not_a_project")
        os.makedirs(empty_dir, exist_ok=True)
        rr = client.post("/api/projects/import", json={"source_path": empty_dir})
        check("无效目录导入返回 400 提示",
              rr.status_code == 400 and "project.json" in rr.text, rr.text)

        # 5. 主页导入按钮存在并发出请求信号
        from PyQt6.QtWidgets import QApplication
        from frontend.ui.main.startup_page import StartupPage

        app = QApplication.instance() or QApplication([])
        page = StartupPage()
        fired = []
        page.project_import_requested.connect(lambda: fired.append(True))
        check("主页存在导入项目按钮",
              hasattr(page, "btn_import") and page.btn_import.text() == "导入项目")
        page.btn_import.click()
        check("点击导入项目发出信号", fired == [True])
        page.deleteLater()
        app.processEvents()
        print(f"结果: {PASS} PASS / {FAIL} FAIL")
        return 1 if FAIL else 0
    finally:
        try:
            client.close()
        except Exception:
            pass
        for cid in created_ids:
            try:
                client2 = httpx.Client(base_url=BASE, timeout=10.0, trust_env=False)
                client2.delete(f"/api/projects/{cid}", params={"delete_files": "true"})
                client2.close()
            except Exception:
                pass
        server.terminate()
        try:
            server.wait(timeout=5)
        except Exception:
            server.kill()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
