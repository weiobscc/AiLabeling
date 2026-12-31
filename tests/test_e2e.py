"""
端到端测试 —— 覆盖后端完整 API 数据流链路。

运行方式:
    cd d:\\Projects\\AiLabeling
    py tests\\test_e2e.py

测试链路:
    1. 健康检查
    2. 工具注册表 (groups / registry / kind)
    3. 项目 CRUD (创建 → 列表 → 详情 → 更新 → 删除)
    4. 样本管理 (扫描文件夹 → 列表 → 更新尺寸 → 单个查询)
    5. 标注 CRUD (创建 → 列表 → 删除 → 清空)
    6. 检测推理 (mock YOLO)
    7. 导出数据集 (YOLO 格式)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import http.server
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from envmanger.envmanger import ensure_environment

ensure_environment("common")

import httpx

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
BACKEND_DIR = _ROOT
HOST = "127.0.0.1"
PORT = 8199
BASE = f"http://{HOST}:{PORT}"

PASS = 0
FAIL = 0


# --------------------------------------------------------------------------- #
# 测试辅助
# --------------------------------------------------------------------------- #
@dataclass
class State:
    client: httpx.Client
    project_id: Optional[int] = None
    sample_ids: List[int] = field(default_factory=list)
    ann_ids: List[str] = field(default_factory=list)

    def api(self, method: str, path: str, **kw) -> httpx.Response:
        url = f"{BASE}{path}"
        return self.client.request(method, url, **kw)

    def get(self, path: str, **kw) -> httpx.Response:
        return self.api("GET", path, **kw)

    def post(self, path: str, **kw) -> httpx.Response:
        return self.api("POST", path, **kw)

    def put(self, path: str, **kw) -> httpx.Response:
        return self.api("PUT", path, **kw)

    def delete(self, path: str, **kw) -> httpx.Response:
        return self.api("DELETE", path, **kw)


def check(name: str, ok: bool, extra: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  — {extra}" if extra else ""))


def assert_status(r: httpx.Response, expected: int, label: str = "") -> bool:
    ok = r.status_code == expected
    extra = f"status {r.status_code} != {expected}, body={r.text[:120]}" if not ok else ""
    check(label or f"{r.request.method} {r.request.url.path} → {expected}", ok, extra)
    return ok


# --------------------------------------------------------------------------- #
# 测试用例
# --------------------------------------------------------------------------- #
def test_health(s: State) -> None:
    print("\n── 1. 健康检查 ──")
    r = s.get("/api/health")
    assert_status(r, 200)
    data = r.json()
    check("status == ok", data.get("status") == "ok")


def test_tools(s: State) -> None:
    print("\n── 2. 工具注册表 ──")
    r = s.get("/api/tools/groups")
    assert_status(r, 200)
    groups = r.json()
    check("groups 非空", len(groups) >= 3, f"got {len(groups)}")

    r = s.get("/api/tools/registry")
    assert_status(r, 200)
    registry = r.json()
    check("registry 包含 manual_label", "manual_label" in registry)
    check("registry 包含 model_infer", "model_infer" in registry)
    check("矩形/多边形独立节点已移除",
          "rect_label" not in registry and "polygon_label" not in registry)
    check("分散推理节点已移除",
          not any(t in registry for t in (
              "yolo_detect", "yolo_segment", "yolo_obb", "yolo_pose",
              "yolo_classify", "paddleocr_detect",
          )))
    check("registry 包含统一导出/训练工具",
          "export_dataset" in registry and "model_train" in registry
          and all(t not in registry for t in (
              "export_yolo", "export_paddleocr", "train_yolo", "train_paddleocr")) )

    r = s.get("/api/tools/manual_label")
    assert_status(r, 200)
    tool = r.json()
    check("manual_label kind == annotate", tool.get("kind") == "annotate")
    check("manual_label name 正确", tool.get("name") == "人工标注")

    r = s.get("/api/tools/model_infer/kind")
    assert_status(r, 200)
    check("model_infer kind", r.json().get("kind") == "infer")

    r = s.get("/api/tools/model_infer")
    assert_status(r, 200)
    infer_meta = r.json()
    check("model_infer 携带任务模型目录",
          infer_meta.get("name") == "模型推理"
          and {"detect", "segment", "obb", "pose", "classify", "ocr"}
          <= set((infer_meta.get("model_catalog") or {}).keys()),
          str(infer_meta.get("model_catalog", {}).keys()))


def test_project_crud(s: State) -> None:
    print("\n── 3. 项目 CRUD ──")

    r = s.post("/api/projects", json={"name": "__e2e_test_project__"})
    assert_status(r, 201)
    proj = r.json()
    s.project_id = proj["id"]
    check("project id > 0", s.project_id > 0)
    check("project name 正确", proj["name"] == "__e2e_test_project__")
    check("labels 初始包含 object", "object" in proj["labels"])
    check("sample_count == 0", proj["sample_count"] == 0)

    pid = s.project_id

    r = s.get("/api/projects")
    assert_status(r, 200)
    projects = r.json()
    check("项目列表包含测试项目", any(p["id"] == pid for p in projects))

    r = s.get(f"/api/projects/{pid}")
    assert_status(r, 200)
    check("单项目查询成功", r.json()["id"] == pid)

    r = s.put(f"/api/projects/{pid}", json={
        "name": "__e2e_renamed__",
        "tools": ["manual_label", "model_infer", "export_dataset"],
    })
    assert_status(r, 200)
    updated = r.json()
    check("项目改名成功", updated["name"] == "__e2e_renamed__")
    check("tool_ids 已保存", updated["tool_ids"] == ["manual_label", "model_infer", "export_dataset"])


def test_samples(s: State) -> None:
    print("\n── 4. 样本管理 ──")

    tmpdir = tempfile.mkdtemp(prefix="e2e_images_")

    from PIL import Image
    img1 = os.path.join(tmpdir, "test_001.png")
    img2 = os.path.join(tmpdir, "test_002.jpg")
    Image.new("RGB", (640, 480), "red").save(img1)
    Image.new("RGB", (800, 600), "blue").save(img2)

    pid = s.project_id

    r = s.post(
        f"/api/projects/{pid}/samples/scan",
        params={"folder": tmpdir, "recursive": True},
    )
    assert_status(r, 200)
    samples = r.json()
    check("扫描到 2 张图片", len(samples) == 2, f"got {len(samples)}")
    s.sample_ids = [sm["id"] for sm in samples]

    r = s.get(f"/api/projects/{pid}/samples")
    assert_status(r, 200)
    all_samples = r.json()
    check("列表返回 2 个样本", len(all_samples) == 2)

    for sid in s.sample_ids:
        r = s.put(f"/api/samples/{sid}", json={"width": 640, "height": 480})
        assert_status(r, 200)
    check("更新样本尺寸成功", True)

    r = s.get(f"/api/samples/{s.sample_ids[0]}")
    assert_status(r, 200)
    sm = r.json()
    check("单个样本宽度 == 640", sm["width"] == 640)
    check("单个样本高度 == 480", sm["height"] == 480)

    shutil.rmtree(tmpdir, ignore_errors=True)


def test_annotations(s: State) -> None:
    print("\n── 5. 标注 CRUD ──")

    sid = s.sample_ids[0]

    r = s.post(f"/api/samples/{sid}/annotations", json={
        "label": "cat",
        "coords": [100, 80, 300, 350],
        "ann_type": "rect",
        "producer": "manual",
    })
    assert_status(r, 201)
    ann = r.json()
    s.ann_ids.append(ann["ann_id"])
    check("创建标注 → label=cat", ann["label"] == "cat")
    check("创建标注 → 坐标正确", ann["coords"] == [100, 80, 300, 350])
    check("创建标注 → producer=manual", ann["producer"] == "manual")

    r = s.post(f"/api/samples/{sid}/annotations", json={
        "label": "dog",
        "coords": [400, 200, 600, 500],
        "ann_type": "rect",
        "producer": "manual",
    })
    assert_status(r, 201)
    ann2 = r.json()
    s.ann_ids.append(ann2["ann_id"])

    r = s.get(f"/api/samples/{sid}/annotations")
    assert_status(r, 200)
    anns = r.json()
    check("样本有 2 个标注", len(anns) == 2, f"got {len(anns)}")

    r = s.delete(f"/api/annotations/{s.ann_ids[0]}")
    assert_status(r, 200)

    r = s.get(f"/api/samples/{sid}/annotations")
    assert_status(r, 200)
    anns = r.json()
    check("删除后剩 1 个标注", len(anns) == 1, f"got {len(anns)}")

    r = s.delete(f"/api/samples/{sid}/annotations/clear")
    assert_status(r, 200)

    r = s.get(f"/api/samples/{sid}/annotations")
    assert_status(r, 200)
    anns = r.json()
    check("清空后标注为 0", len(anns) == 0, f"got {len(anns)}")


def test_detection(s: State) -> None:
    print("\n── 6. 模型推理 ──")

    r = s.post("/api/detection/run", json={
        "tool_id": "model_infer",
        "node_id": "n1",
        "task": "detect",
        "model": "yolov8n",
        "conf": 0.3,
        "sample_ids": s.sample_ids,
    })
    assert_status(r, 200)
    results = r.json()
    check("推理返回结果数 == 样本数", len(results) == len(s.sample_ids),
          f"got {len(results)}")

    total = sum(rr["count"] for rr in results)
    check("推理到标注框 > 0", total > 0, f"total boxes = {total}")

    r = s.get(f"/api/samples/{s.sample_ids[0]}/annotations?producer=auto")
    assert_status(r, 200)
    auto_anns = r.json()
    auto_count = sum(1 for a in auto_anns if a["producer"].startswith("auto:"))
    check("自动标注已入库", auto_count > 0, f"auto annotations = {auto_count}")

    # 切换任务后 Mock 输出对应标注类型
    task_expect = {
        "segment": ("poly", 4),
        "obb": ("obb", 4),
        "pose": ("keypoint", 5),
        "classify": ("cls", 0),
        "ocr": ("ocr_quad", 4),
    }
    for task, (ann_type, min_len) in task_expect.items():
        payload = {
            "tool_id": "model_infer",
            "node_id": f"task_{task}",
            "task": task,
            "conf": 0.1,
            "sample_ids": [s.sample_ids[0]],
        }
        r = s.post("/api/detection/run", json=payload)
        ok = r.status_code == 200
        res = r.json()[0]["results"] if ok and r.json() else []
        check(f"任务 {task} 输出 {ann_type}",
              ok and len(res) > 0
              and all(x.get("ann_type") == ann_type for x in res)
              and (min_len == 0 or all(len(x.get("coords") or []) >= min_len for x in res)),
              r.text[:200])
        if task == "ocr":
            check("OCR 任务输出文本与 text 标签",
                  all(x.get("label") == "text" and x.get("text") for x in res),
                  str(res[:1]))

    r = s.post("/api/detection/run", json={
        "tool_id": "model_infer", "node_id": "n1", "task": "no_such_task",
        "conf": 0.3, "sample_ids": s.sample_ids,
    })
    check("未知推理任务返回 400", r.status_code == 400, r.text)


def test_sam(s: State) -> None:
    print("\n── 6.1 SAM 交互式辅助 ──")

    r = s.get("/api/sam/models")
    assert_status(r, 200)
    data = r.json()
    models = data.get("models") or []
    root = str(data.get("model_root") or "")
    check("模型目录为 backend/model_zoo",
          root.replace("\\", "/").rstrip("/").endswith("backend/model_zoo"), root)
    check("模型子目录存在",
          all(os.path.isdir(os.path.join(root, n)) for n in ("sam", "yolo", "paddleocr")),
          root)
    check("SAM 模型目录仅含 SAM 2.1 系列",
          {"sam2_tiny", "sam2_small", "sam2_base_plus", "sam2_large"}
          <= {m.get("id") for m in models}
          and "mobile_sam" not in {m.get("id") for m in models}
          and "sam_vit_b" not in {m.get("id") for m in models},
          str([m.get("id") for m in models]))

    sid = s.sample_ids[0]
    r = s.post("/api/sam/segment", json={
        "sample_id": sid, "model": "sam2_tiny",
        "points": [[200, 150, 1]], "box": None,
    })
    assert_status(r, 200)
    seg = r.json()
    check("点提示返回多边形",
          len(seg.get("polygon") or []) >= 3 and seg.get("engine") == "mock",
          str(seg)[:200])

    r = s.post("/api/sam/segment", json={
        "sample_id": sid, "model": "sam2_small",
        "points": [], "box": [50, 60, 250, 200],
    })
    assert_status(r, 200)
    seg2 = r.json()
    poly = seg2.get("polygon") or []
    check("框提示返回多边形且贴合提示框",
          len(poly) >= 3
          and all(50 <= p[0] <= 250 and 60 <= p[1] <= 200 for p in poly),
          str(seg2)[:200])

    r = s.post("/api/sam/segment", json={
        "sample_id": sid, "model": "sam2_tiny", "points": [],
    })
    check("无提示返回 400", r.status_code == 400, r.text)

    r = s.post("/api/sam/segment", json={
        "sample_id": sid, "model": "no_such_model", "points": [[10, 10, 1]],
    })
    check("未知 SAM 模型返回 400", r.status_code == 400, r.text)


def test_models(s: State) -> None:
    print("\n── 6.2 模型下载中心 ──")
    r = s.get("/api/models/catalog")
    assert_status(r, 200)
    cat = r.json()
    root = str(cat.get("model_root") or "")
    check("模型下载目录为 backend/model_zoo",
          root.replace("\\", "/").rstrip("/").endswith("backend/model_zoo"), root)
    source_ids = {x.get("id") for x in cat.get("sources") or []}
    check("支持魔搭 / HuggingFace / 镜像 / 直链下载源",
          {"modelscope", "huggingface", "hf_mirror", "url"} <= source_ids,
          str(source_ids))
    models = {m.get("id"): m for m in cat.get("models") or []}
    check("模型目录包含 SAM 2.1 四个权重模型",
          {"sam2_tiny", "sam2_small", "sam2_base_plus", "sam2_large"} <= set(models)
          and "mobile_sam" not in models and "sam_vit_b" not in models,
          str(list(models.keys())))
    check("预置模型带魔搭与 HuggingFace 源信息",
          all({"modelscope", "huggingface"} <= set((models.get(mid) or {}).get("sources", {}))
              for mid in ("sam2_tiny", "sam2_small", "sam2_base_plus", "sam2_large")),
          str({k: list((v.get("sources") or {}).keys()) for k, v in models.items()}))

    payload = b"ailabeling-model-payload" * 1024
    payload_dir = tempfile.mkdtemp(prefix="e2e_model_src_")
    with open(os.path.join(payload_dir, "dummy.bin"), "wb") as fh:
        fh.write(payload)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=payload_dir, **kwargs)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    target_file = os.path.join(root, "sam", "__e2e_model.bin")
    try:
        r = s.post("/api/models/download", json={
            "source": "url", "url": f"http://127.0.0.1:{port}/dummy.bin",
            "category": "sam", "filename": "__e2e_model.bin", "overwrite": True,
        })
        assert_status(r, 200)
        job = r.json()
        job_id = str(job.get("job_id") or "")
        check("下载任务创建成功",
              bool(job_id) and job.get("status") in ("pending", "running", "success"),
              str(job))
        final: dict = {}
        for _ in range(200):
            rr = s.get(f"/api/models/downloads/{job_id}")
            if rr.status_code != 200:
                break
            final = rr.json()
            if final.get("status") in ("success", "failed", "cancelled"):
                break
            time.sleep(0.05)
        file_ok = False
        if os.path.isfile(target_file):
            with open(target_file, "rb") as fh:
                file_ok = fh.read() == payload
        check("下载任务完成并流式落盘",
              final.get("status") == "success"
              and float(final.get("progress") or 0) >= 99.9
              and file_ok, str(final))

        r = s.post("/api/models/download", json={
            "source": "url", "url": f"http://127.0.0.1:{port}/dummy.bin",
            "category": "sam", "filename": "__e2e_model.bin", "overwrite": False,
        })
        check("已存在模型未覆盖时拒绝下载", r.status_code == 400, r.text)
        r = s.post("/api/models/download", json={
            "source": "modelscope", "model_id": "no_such_model",
        })
        check("未知模型返回 400", r.status_code == 400, r.text)
        r = s.post("/api/models/download", json={"source": "url", "url": ""})
        check("缺少直链返回 400", r.status_code == 400, r.text)
        r = s.delete("/api/models/file", params={
            "category": "sam", "filename": "__e2e_model.bin",
        })
        check("删除本地模型文件",
              r.status_code == 200 and not os.path.exists(target_file), r.text)
    finally:
        httpd.shutdown()
        httpd.server_close()
        shutil.rmtree(payload_dir, ignore_errors=True)
        try:
            if os.path.exists(target_file):
                os.remove(target_file)
        except OSError:
            pass


def test_export(s: State) -> None:
    print("\n── 7. 导出数据集 ──")

    tmpdir = tempfile.mkdtemp(prefix="e2e_export_")

    r = s.post("/api/export/yolo", json={
        "project_id": s.project_id,
        "output_dir": tmpdir,
        "include_auto": True,
        "copy_images": False,
    })
    assert_status(r, 200)
    exp = r.json()

    check("exported_images > 0", exp["exported_images"] > 0)
    check("total_boxes > 0", exp["total_boxes"] > 0)
    check("classes 非空", len(exp["classes"]) > 0)

    for sid in s.sample_ids:
        r = s.put(f"/api/samples/{sid}", json={"width": 640, "height": 480})

    r = s.post(f"/api/samples/{s.sample_ids[0]}/annotations", json={
        "label": "cat",
        "coords": [100, 80, 300, 350],
        "ann_type": "rect",
        "producer": "manual",
    })
    assert_status(r, 201)

    r = s.post("/api/export/yolo", json={
        "project_id": s.project_id,
        "output_dir": tmpdir,
        "include_auto": False,
        "copy_images": False,
    })
    assert_status(r, 200)
    exp2 = r.json()
    check("仅人工标注也可导出", exp2["exported_images"] >= 1)

    yolo_dir = os.path.join(tmpdir, "yolo_det")
    txt_files = []
    for split in ("train", "val"):
        labels_dir = os.path.join(yolo_dir, "labels", split)
        if os.path.isdir(labels_dir):
            for f in os.listdir(labels_dir):
                if f.endswith(".txt"):
                    txt_files.append(os.path.join(labels_dir, f))
    check("labels 目录生成 .txt", len(txt_files) > 0, f"found {len(txt_files)}")
    if txt_files:
        with open(txt_files[0], "r", encoding="utf-8") as f:
            content = f.read().strip()
        check("YOLO 格式正确 (5列)", len(content.split()) == 5, f"content={content}")

    check("data.yaml 已生成", os.path.isfile(os.path.join(yolo_dir, "data.yaml")))
    check("classes.txt 已生成", os.path.isfile(os.path.join(yolo_dir, "classes.txt")))

    r = s.get(f"/api/export/preview/{s.project_id}?include_auto=true")
    assert_status(r, 200)
    stats = r.json()
    check("预览统计 images > 0", stats["images"] > 0)

    shutil.rmtree(tmpdir, ignore_errors=True)


def test_cleanup(s: State) -> None:
    print("\n── 8. 清理 ──")
    pid = s.project_id
    r = s.delete(f"/api/projects/{pid}")
    assert_status(r, 200)

    r = s.get(f"/api/projects/{pid}")
    check("已删除项目 404", r.status_code == 404)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run_tests(server_proc: subprocess.Popen) -> None:
    client = httpx.Client(timeout=httpx.Timeout(30.0), trust_env=False)
    s = State(client=client)

    for attempt in range(30):
        try:
            s.get("/api/health")
            break
        except Exception:
            time.sleep(0.5)
    else:
        print("ERROR: 后端启动超时")
        server_proc.terminate()
        sys.exit(1)

    print("=" * 60)
    print("AiLabeling 后端 API 端到端测试")
    print("=" * 60)

    try:
        test_health(s)
        test_tools(s)
        test_project_crud(s)
        test_samples(s)
        test_annotations(s)
        test_detection(s)
        test_sam(s)
        test_models(s)
        test_export(s)
        test_cleanup(s)
    except Exception as exc:
        print(f"\nFATAL: {exc}")
        import traceback
        traceback.print_exc()
    finally:
        client.close()
        server_proc.terminate()
        server_proc.wait(timeout=5)

    print(f"\n{'=' * 60}")
    print(f"结果: {PASS} PASS  /  {FAIL} FAIL")
    print(f"{'=' * 60}")

    if FAIL > 0:
        sys.exit(1)


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    os.chdir(BACKEND_DIR)

    server_proc = subprocess.Popen(
        [sys.executable, "-m", "backend.main",
         "--host", HOST, "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        run_tests(server_proc)
    finally:
        server_proc.terminate()
        server_proc.wait(timeout=5)