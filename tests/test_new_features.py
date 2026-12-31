"""新增功能端到端测试：流程/标签/预处理/OCR标注与导出/训练池。

运行方式（项目根目录）：
    python tests\\test_new_features.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from envmanger.envmanger import ensure_environment

ensure_environment("common")

import httpx
from PIL import Image

HOST = "127.0.0.1"
PORT = 8198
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


def main() -> int:
    os.chdir(_ROOT)
    server = subprocess.Popen(
        [sys.executable, "-m", "backend.main", "--host", HOST, "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = httpx.Client(base_url=BASE, timeout=30.0, trust_env=False)
    tmp_root = tempfile.mkdtemp(prefix="ailabeling_proj_")
    img_dir = tempfile.mkdtemp(prefix="ailabeling_img_")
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

        # 1. 新建项目（自定义根目录）与目录骨架
        r = client.post("/api/projects", json={"name": "feature_test", "root_dir": tmp_root})
        check("创建项目 201", r.status_code == 201, r.text)
        proj = r.json()
        pid = proj["id"]
        check("root_dir 生效", proj["root_dir"] == os.path.abspath(tmp_root))
        for sub in ("images", "derived", "datasets", "runs", "models"):
            check(f"项目子目录 {sub}", os.path.isdir(os.path.join(tmp_root, sub)))

        # 2. 流程 pipeline 保存与默认参数补齐
        pipeline = {
            "schema_version": 1,
            "nodes": [
                {"id": "n1", "tool_id": "image_loader", "params": {}, "level": 0},
                {"id": "n2", "tool_id": "preprocess_resize",
                 "params": {"width": 320, "height": 320}, "level": 1},
                {"id": "n3", "tool_id": "manual_label",
                 "params": {"label": "cat", "annotation_set_id": "set_demo"}, "level": 2},
                {"id": "n4", "tool_id": "ocr_label",
                 "params": {"annotation_set_id": "set_demo"}, "level": 2},
                {"id": "n5", "tool_id": "export_yolo", "params": {}, "level": 3},
                {"id": "n6", "tool_id": "export_paddleocr", "params": {"mode": "det"}, "level": 3},
                {"id": "n7", "tool_id": "train_yolo", "params": {"epochs": 3}, "level": 4},
            ],
            "links": [
                {"from": "n1", "to": "n2"},
                {"from": "n2", "to": "n3"},
                {"from": "n2", "to": "n4"},
                {"from": "n3", "to": "n5"},
                {"from": "n4", "to": "n6"},
                {"from": "n5", "to": "n7"},
            ],
        }
        r = client.put(f"/api/projects/{pid}/pipeline", json=pipeline)
        check("保存流程 200", r.status_code == 200, r.text)
        saved = r.json()
        by_id = {n["id"]: n for n in saved.get("nodes", [])}
        check("流程节点数 7", len(saved.get("nodes", [])) == 7)
        check("人工标注节点 tool_id 正确",
              by_id.get("n3", {}).get("tool_id") == "manual_label",
              str(by_id.get("n3")))
        check("默认参数补齐 keep_ratio",
              by_id.get("n2", {}).get("params", {}).get("keep_ratio") is True)
        check("旧导出/训练节点迁移到统一工具",
              by_id.get("n5", {}).get("tool_id") == "export_dataset"
              and by_id.get("n6", {}).get("tool_id") == "export_dataset"
              and by_id.get("n6", {}).get("params", {}).get("format") == "paddleocr_det"
              and by_id.get("n7", {}).get("tool_id") == "model_train"
              and by_id.get("n7", {}).get("params", {}).get("framework") == "yolo"
              and by_id.get("n7", {}).get("params", {}).get("epochs") == 3,
              str({k: (v.get("tool_id"), v.get("params", {}).get("format"))
                   for k, v in by_id.items()}))
        check("流程节点关系 links 校验并持久化",
              saved.get("links") == [
                  {"from": "n1", "to": "n2"},
                  {"from": "n2", "to": "n3"},
                  {"from": "n2", "to": "n4"},
                  {"from": "n3", "to": "n5"},
                  {"from": "n4", "to": "n6"},
                  {"from": "n5", "to": "n7"},
              ],
              str(saved.get("links")))
        check("流程 schema v3 且标注节点绑定标注集",
              saved.get("schema_version") == 3
              and "branches" not in saved
              and by_id["n3"]["params"].get("annotation_set_id") == "set_demo"
              and by_id["n4"]["params"].get("annotation_set_id") == "set_demo"
              and by_id["n1"]["params"].get("annotation_set_id") is None,
              str(saved))
        r = client.get(f"/api/projects/{pid}")
        check("项目返回 pipeline 与 tool_ids",
              len(r.json().get("pipeline", {}).get("nodes", [])) == 7
              and r.json().get("tool_ids", [])[1] == "preprocess_resize")
        r = client.put(f"/api/projects/{pid}/pipeline", json={"nodes": [{"tool_id": "no_such"}]})
        check("非法节点被拒绝", r.status_code == 400)

        # 3. 标签持久化与删除
        r = client.post(f"/api/projects/{pid}/labels", json={"name": "dog"})
        check("新增标签", r.status_code == 201 and r.json().get("name") == "dog")
        r = client.get(f"/api/projects/{pid}/labels")
        check("标签列表包含 dog", "dog" in r.json())

        # 4. 样本扫描与标注（rect + batch OCR）
        img1 = os.path.join(img_dir, "a.png")
        Image.new("RGB", (640, 480), "red").save(img1)
        r = client.post(f"/api/projects/{pid}/samples/scan",
                        params={"folder": img_dir, "recursive": True})
        samples = r.json()
        check("扫描样本 1 张", len(samples) == 1)
        sid = samples[0]["id"]
        client.put(f"/api/samples/{sid}", json={"width": 640, "height": 480})

        r = client.post(f"/api/samples/{sid}/annotations", json={
            "label": "cat", "coords": [10, 20, 110, 120], "ann_type": "rect",
            "producer": "manual", "annotation_set_id": "set_demo",
            "source_node_id": "n3",
        })
        check("创建人工矩形标注", r.status_code == 201)

        # 批量同步：新增 OCR 四点标注 + 更新已有矩形标注
        rect_id = r.json()["ann_id"]
        r = client.post(f"/api/samples/{sid}/annotations/batch", json={
            "annotation_set_id": "set_demo",
            "delete": [],
            "upsert": [
                {"ann_id": rect_id, "type": "rect", "label": "cat",
                 "coords": [20, 20, 120, 130], "producer": "manual"},
                {"type": "ocr_quad", "label": "text",
                 "coords": [[200, 100], [420, 100], [420, 160], [200, 160]],
                 "text": "PLC-01", "producer": "manual"},
            ],
        })
        check("批量同步 200", r.status_code == 200, r.text)
        anns = r.json()
        check("批量后标注数 2", len(anns) == 2)
        ocr_ann = next((a for a in anns if a["type"] == "ocr_quad"), None)
        check("OCR 文本与四点坐标保存",
              ocr_ann is not None and ocr_ann["text"] == "PLC-01" and len(ocr_ann["coords"]) == 4)

        # 5. 预处理生成派生图
        derived_dir = os.path.join(tmp_root, "derived", "chains")
        before_preview_files = []
        if os.path.isdir(derived_dir):
            for _root, _dirs, _files in os.walk(derived_dir):
                before_preview_files.extend(_files)
        r = client.post("/api/preprocess/preview", json={
            "project_id": pid, "node_id": "n3", "sample_id": sid,
            "include_self": False,
        })
        pv = r.json()
        after_preview_files = []
        if os.path.isdir(derived_dir):
            for _root, _dirs, _files in os.walk(derived_dir):
                after_preview_files.extend(_files)
        sample_meta = client.get(f"/api/samples/{sid}").json().get("meta") or {}
        check("内存预处理预览 200 且不落盘",
              r.status_code == 200
              and pv.get("ops") == ["preprocess_resize"]
              and bool(pv.get("image_base64"))
              and len(after_preview_files) == len(before_preview_files)
              and not (sample_meta.get("derived") or {}),
              f"{r.status_code} ops={pv.get('ops')} files={len(after_preview_files)} meta={sample_meta}")
        r = client.post("/api/preprocess/run", json={
            "project_id": pid, "tool_id": "preprocess_resize",
            "params": {"width": 320, "height": 320, "keep_ratio": True},
            "sample_ids": [sid],
        })
        check("预处理 200", r.status_code == 200, r.text)
        pres = r.json().get("results", [])
        check("派生图生成", len(pres) == 1 and os.path.isfile(pres[0]["derived_path"]))
        if pres:
            with Image.open(pres[0]["derived_path"]) as im:
                check("派生图尺寸正确(320x240)", im.size == (320, 240), str(im.size))
            check("变换参数记录", pres[0]["transform"].get("op") == "resize")

        # 6. OCR mock 推理（统一模型推理节点 task=ocr）
        r = client.post("/api/detection/run", json={
            "tool_id": "model_infer", "node_id": "ocr1",
            "task": "ocr", "model": "PP-OCRv5", "conf": 0.1,
            "sample_ids": [sid],
            "annotation_set_id": "set_demo",
        })
        check("OCR 推理 200", r.status_code == 200)
        res = r.json()[0]["results"] if r.json() else []
        check("OCR 推理产出 ocr_quad",
              len(res) > 0 and res[0].get("ann_type") == "ocr_quad")

        # 7. 导出 PaddleOCR 数据集到项目目录
        r = client.post("/api/export/paddleocr", json={
            "project_id": pid, "mode": "det", "include_auto": False,
            "copy_images": True, "node_id": "n6",
        })
        check("OCR 导出 200", r.status_code == 200, r.text)
        exp = r.json()
        out_dir = exp["output_dir"]
        check("OCR 输出在项目 datasets 下", out_dir.startswith(os.path.join(tmp_root, "datasets")))
        label_path = os.path.join(out_dir, "label.txt")
        check("label.txt 生成", os.path.isfile(label_path))
        if os.path.isfile(label_path):
            with open(label_path, "r", encoding="utf-8") as f:
                content = f.read()
            check("label.txt 包含 OCR 文本与图片路径",
                  "PLC-01" in content and "images/" in content)
        check("manifest.json 生成", os.path.isfile(os.path.join(out_dir, "manifest.json")))

        # 8. YOLO 导出默认输出到项目目录（含 train/val 目录结构）
        r = client.post("/api/export/yolo", json={
            "project_id": pid, "include_auto": False, "copy_images": True,
            "node_id": "n5",
        })
        check("YOLO 导出 200", r.status_code == 200, r.text)
        yolo_exp = r.json() if r.status_code == 200 else {}
        yolo_dir = yolo_exp.get("output_dir", "")
        check("YOLO 输出在项目 datasets 下", yolo_dir.startswith(os.path.join(tmp_root, "datasets")))
        check("YOLO manifest 生成", os.path.isfile(os.path.join(yolo_dir, "manifest.json")))
        check("YOLO train 目录生成",
              os.path.isdir(os.path.join(yolo_dir, "images", "train"))
              and os.path.isdir(os.path.join(yolo_dir, "labels", "train")))
        yaml_path = os.path.join(yolo_dir, "data.yaml")
        if os.path.isfile(yaml_path):
            with open(yaml_path, "r", encoding="utf-8") as f:
                yaml_text = f.read()
            check("data.yaml 区分 train/val",
                  "train: images/train" in yaml_text and "val: images/val" in yaml_text)
        if yolo_exp.get("splits"):
            check("manifest 记录划分", yolo_exp["splits"].get("train", 0) >= 1)

        # 8.1 多边形标注（实例分割）导出 YOLO-seg / COCO-seg
        r = client.post(f"/api/samples/{sid}/annotations", json={
            "label": "cat",
            "coords": [[30, 30], [100, 35], [90, 100], [25, 80]],
            "ann_type": "poly", "producer": "manual",
            "annotation_set_id": "set_demo",
        })
        check("创建多边形标注", r.status_code == 201, r.text)

        seg_base = os.path.join(tmp_root, "seg_export")
        seg_dir = os.path.join(seg_base, "yolo_seg")
        r = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": seg_base, "format": "yolo_seg",
            "include_auto": False, "copy_images": True, "node_id": "n5",
        })
        check("YOLO-seg 导出 200", r.status_code == 200, r.text)
        check("输出目录追加格式层级",
              r.status_code == 200 and os.path.normpath(r.json()["output_dir"]) == os.path.normpath(seg_dir))
        seg_files = []
        for split in ("train", "val"):
            d = os.path.join(seg_dir, "labels", split)
            if os.path.isdir(d):
                seg_files += [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".txt")]
        check("YOLO-seg 标注文件生成", len(seg_files) > 0)
        if seg_files:
            with open(seg_files[0], "r", encoding="utf-8") as f:
                seg_lines = [ln.strip() for ln in f.readlines() if ln.strip()]
            poly_lines = [ln for ln in seg_lines if len(ln.split()) >= 7]
            check("YOLO-seg 多边形行格式（类别+>=3点）", len(poly_lines) > 0, str(seg_lines))

        coco_base = os.path.join(tmp_root, "coco_export")
        coco_dir = os.path.join(coco_base, "coco_seg")
        r = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": coco_base, "format": "coco_seg",
            "include_auto": False, "copy_images": True, "node_id": "n5",
        })
        check("COCO-seg 导出 200", r.status_code == 200, r.text)
        coco_json = os.path.join(coco_dir, "annotations", "instances_train.json")
        check("COCO 标注 JSON 生成", os.path.isfile(coco_json))
        if os.path.isfile(coco_json):
            with open(coco_json, "r", encoding="utf-8") as f:
                coco = json.load(f)
            has_seg = any(ann.get("segmentation") for ann in coco.get("annotations", []))
            check("COCO 包含 images/annotations/categories",
                  bool(coco.get("images")) and bool(coco.get("annotations"))
                  and bool(coco.get("categories")))
            check("COCO 包含多边形 segmentation", has_seg)

        # 8.2 预处理图片来源（流程中 preprocess_resize 320x320 保持比例）
        pp_base = os.path.join(tmp_root, "preprocessed_export")
        pp_dir = os.path.join(pp_base, "yolo_det")
        r = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": pp_base, "format": "yolo_det",
            "include_auto": False, "copy_images": True,
            "image_source": "preprocessed", "seed": 7, "node_id": "n5",
        })
        check("预处理图导出 200", r.status_code == 200, r.text)
        pp_images = []
        for split in ("train", "val"):
            d = os.path.join(pp_dir, "images", split)
            if os.path.isdir(d):
                pp_images += [os.path.join(d, f) for f in os.listdir(d)
                              if f.lower().endswith((".jpg", ".png"))]
        check("预处理图已写入数据集", len(pp_images) > 0)
        if pp_images:
            with Image.open(pp_images[0]) as im:
                check("预处理图尺寸为 320x240", im.size == (320, 240), str(im.size))
        manifest_path = os.path.join(pp_dir, "manifest.json")
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                pp_manifest = json.load(f)
            check("manifest 记录预处理来源与划分",
                  pp_manifest.get("image_source") == "preprocessed"
                  and bool(pp_manifest.get("splits", {}).get("files")))

        # 9. 数据集列表
        r = client.get(f"/api/export/datasets/{pid}")
        names = [d["name"] for d in r.json()]
        check("数据集列表包含 yolo_det 与 paddleocr_det",
              "yolo_det" in names and "paddleocr_det" in names, str(names))

        # 10. 训练池任务
        r = client.post(f"/api/projects/{pid}/jobs", json={
            "name": "t1", "job_type": "train_yolo",
            "dataset_path": yolo_dir, "params": {"model": "yolov8n", "epochs": 1},
        })
        check("创建训练任务 201", r.status_code == 201, r.text)
        job_id = r.json()["id"]
        status = "pending"
        for _ in range(40):
            r = client.get(f"/api/projects/{pid}/jobs")
            job = next((j for j in r.json() if j["id"] == job_id), None)
            status = job["status"] if job else "missing"
            if status in ("failed", "success", "done", "cancelled"):
                break
            time.sleep(0.25)
        check("训练任务执行结束（环境未安装则失败提示）",
              status in ("failed", "success", "done"), f"status={status}")
        if status == "failed":
            check("失败信息包含环境提示", "envmanger" in (job.get("message", "") or ""))
        r = client.post(f"/api/projects/{pid}/jobs", json={
            "job_type": "train_yolo", "dataset_path": os.path.join(tmp_root, "no_such"),
        })
        check("无效数据集被拒绝", r.status_code == 400)

        # 11. 删除标签并清理标注
        r = client.delete(f"/api/projects/{pid}/labels/cat")
        check("删除标签 200", r.status_code == 200)
        check("关联标注被清理", r.json().get("removed_annotations", 0) >= 1)

        client.delete(f"/api/projects/{pid}")
    finally:
        client.close()
        server.terminate()
        try:
            server.wait(timeout=5)
        except Exception:
            server.kill()
        shutil.rmtree(tmp_root, ignore_errors=True)
        shutil.rmtree(img_dir, ignore_errors=True)

    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
