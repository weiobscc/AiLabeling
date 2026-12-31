"""P2-8 推理引擎接入测试：引擎状态、Mock/自动回退、显式环境提示、YOLO/PaddleOCR/SAM 适配与推理页。

运行方式（项目根目录）：
    python tests\\test_p2_engines.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from envmanger.envmanger import ensure_environment

ensure_environment(["common", "ui"])

import httpx
from PIL import Image

HOST = "127.0.0.1"
PORT = 8205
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


def _wait_task(client: httpx.Client, job_id: int, statuses, timeout: float = 8.0) -> dict:
    end = time.time() + timeout
    job: dict = {}
    while time.time() < end:
        rr = client.get(f"/api/detection/tasks/{job_id}")
        if rr.status_code != 200:
            break
        job = rr.json()
        if job.get("status") in statuses:
            return job
        time.sleep(0.02)
    return job


def test_engine_units(tmp: str) -> None:
    import backend.services.inference_engines as ie
    import backend.services.sam_service as ss
    from backend.schemas import DetectionResult

    check("引擎解析：auto 按任务选择 YOLO / PaddleOCR",
          ie.resolve_engine("auto", "detect") == "yolo"
          and ie.resolve_engine("auto", "segment") == "yolo"
          and ie.resolve_engine("auto", "ocr") == "paddleocr"
          and ie.resolve_engine("mock", "detect") == "mock",
          "resolve_engine failed")
    bad_mismatch = False
    try:
        ie.resolve_engine("paddleocr", "detect")
    except ValueError as exc:
        bad_mismatch = "仅支持 OCR" in str(exc)
    check("引擎与任务不匹配给出明确错误", bad_mismatch)
    bad_name = False
    try:
        ie.validate_engine_name("no_such")
    except ValueError:
        bad_name = True
    check("未知引擎名称被拒绝", bad_name)

    # ---------------- 假 ultralytics：验证 YOLO 适配转换 ----------------
    class FakeBoxes:
        def __init__(self, xyxy, conf, cls):
            self.xyxy = xyxy
            self.conf = conf
            self.cls = cls

    class FakeMasks:
        def __init__(self, xy):
            self.xy = xy

    class FakeObb:
        def __init__(self, poly, conf, cls):
            self.xyxyxyxy = poly
            self.conf = conf
            self.cls = cls

    class FakeKpts:
        def __init__(self, xy, conf):
            self.xy = xy
            self.conf = conf

    class FakeProbs:
        def __init__(self, top1, top1conf):
            self.top1 = top1
            self.top1conf = top1conf

    class FakeResult:
        def __init__(self, **kwargs):
            self.names = {0: "cat", 1: "dog"}
            self.boxes = kwargs.get("boxes")
            self.masks = kwargs.get("masks")
            self.obb = kwargs.get("obb")
            self.keypoints = kwargs.get("keypoints")
            self.probs = kwargs.get("probs")

    class FakeYoloModel:
        def __init__(self, path):
            self.path = path
            self.calls = []

        def predict(self, image, **kwargs):
            self.calls.append(kwargs)
            task = getattr(self, "task", "detect")
            # 通过 conf 无法区分任务，使用当前测试注入的 current_result
            return [FakeYoloModel.current_result]

    class FakeYOLO:
        instances = []

        def __init__(self, path):
            self.inner = FakeYoloModel(path)
            FakeYOLO.instances.append(self)

        def predict(self, image, **kwargs):
            return self.inner.predict(image, **kwargs)

    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = FakeYOLO
    old_ultra = sys.modules.get("ultralytics")
    old_ensure = ie.ensure_engine_environment
    old_cache = dict(ie._YOLO_MODEL_CACHE)
    sys.modules["ultralytics"] = fake_ultra
    ie.ensure_engine_environment = lambda *_a, **_k: None
    ie._YOLO_MODEL_CACHE.clear()
    try:
        yolo = ie.YoloInferenceEngine()
        img = Image.new("RGB", (320, 240), "white")
        boxes = FakeBoxes([[10, 20, 110, 120], [30, 40, 90, 100]], [0.91, 0.83], [0, 1])

        FakeYoloModel.current_result = FakeResult(boxes=boxes)
        dets = yolo.predict(img, task="detect", model="yolov8n", conf=0.25, iou=0.5)
        check("YOLO detect 转换（标签/框/置信度）",
              len(dets) == 2 and dets[0].label == "cat" and dets[1].label == "dog"
              and dets[0].ann_type == "rect"
              and dets[0].bbox == [10.0, 20.0, 110.0, 120.0]
              and abs(dets[0].confidence - 0.91) < 1e-6,
              str(dets))
        call_kwargs = FakeYOLO.instances[-1].inner.calls[-1]
        check("YOLO 推理透传 conf/iou 且关闭 verbose",
              call_kwargs.get("conf") == 0.25 and call_kwargs.get("iou") == 0.5
              and call_kwargs.get("verbose") is False)

        FakeYoloModel.current_result = FakeResult(
            boxes=boxes,
            masks=FakeMasks([[[10, 10], [100, 10], [100, 100], [10, 100]]]),
        )
        dets = yolo.predict(img, task="segment", model="yolov8n-seg", conf=0.25)
        check("YOLO segment 输出多边形（poly）",
              len(dets) == 1 and dets[0].ann_type == "poly"
              and len(dets[0].coords or []) == 4
              and dets[0].bbox == [10.0, 10.0, 100.0, 100.0],
              str(dets))

        FakeYoloModel.current_result = FakeResult(
            obb=FakeObb([[[10, 10], [100, 20], [90, 100], [0, 90]]], [0.88], [1])
        )
        dets = yolo.predict(img, task="obb", model="yolov8n-obb", conf=0.25)
        check("YOLO OBB 输出旋转框 4 角点",
              len(dets) == 1 and dets[0].ann_type == "obb"
              and dets[0].label == "dog" and len(dets[0].coords or []) == 4,
              str(dets))

        FakeYoloModel.current_result = FakeResult(
            boxes=FakeBoxes([[10, 20, 100, 120]], [0.9], [0]),
            keypoints=FakeKpts([[[50, 60], [40, 80], [60, 80]]], [[0.9, 0.1, 0.01]]),
        )
        dets = yolo.predict(img, task="pose", model="yolov8n-pose", conf=0.25)
        check("YOLO pose 输出关键点与可见性元数据",
              len(dets) == 1 and dets[0].ann_type == "keypoint"
              and len(dets[0].coords or []) == 3
              and dets[0].meta.get("visibility") == [2, 1, 0]
              and dets[0].meta.get("bbox") == [10.0, 20.0, 100.0, 120.0],
              str(dets))

        FakeYoloModel.current_result = FakeResult(probs=FakeProbs(1, 0.93))
        dets = yolo.predict(img, task="classify", model="yolov8n-cls", conf=0.25)
        check("YOLO classify 输出整图分类标签",
              len(dets) == 1 and dets[0].ann_type == "cls"
              and dets[0].label == "dog" and abs(dets[0].confidence - 0.93) < 1e-6
              and dets[0].coords == [],
              str(dets))

        weight = os.path.join(tmp, "local_yolo.pt")
        with open(weight, "wb") as fh:
            fh.write(b"fake")
        FakeYOLO.instances.clear()
        ie._YOLO_MODEL_CACHE.clear()
        FakeYoloModel.current_result = FakeResult(boxes=boxes)
        yolo.predict(img, task="detect", model=weight, conf=0.25)
        check("YOLO 支持本地权重绝对路径加载",
              FakeYOLO.instances and FakeYOLO.instances[-1].inner.path == os.path.abspath(weight),
              str([i.inner.path for i in FakeYOLO.instances]))

        # 缺环境/缺模块时抛出 EngineUnavailable 且提示安装命令
        ie.ensure_engine_environment = old_ensure
        ie._YOLO_MODEL_CACHE.clear()
        sys.modules.pop("ultralytics", None)
        err_text = ""
        try:
            yolo.predict(img, task="detect", model="yolov8n", conf=0.25)
        except ie.EngineUnavailable as exc:
            err_text = str(exc)
        check("YOLO 未安装环境时抛出明确安装提示",
              "envmanger" in err_text or "ultralytics" in err_text,
              err_text)
    finally:
        ie.ensure_engine_environment = old_ensure
        ie._YOLO_MODEL_CACHE.clear()
        ie._YOLO_MODEL_CACHE.update(old_cache)
        if old_ultra is not None:
            sys.modules["ultralytics"] = old_ultra
        else:
            sys.modules.pop("ultralytics", None)

    # ---------------- 假 paddleocr：验证 OCR 适配 ----------------
    class FakePaddleOCR:
        init_kwargs = []
        ocr_calls = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            FakePaddleOCR.init_kwargs.append(kwargs)

        def ocr(self, source, cls=True):
            FakePaddleOCR.ocr_calls.append((type(source).__name__, cls))
            return [[
                [[[10, 10], [100, 10], [100, 40], [10, 40]], ("hello", 0.95)],
                [[[20, 60], [120, 60], [120, 90], [20, 90]], ("世界", 0.50)],
            ]]

    fake_paddle = types.ModuleType("paddleocr")
    fake_paddle.PaddleOCR = FakePaddleOCR
    old_paddle = sys.modules.get("paddleocr")
    old_ensure = ie.ensure_engine_environment
    old_pcache = dict(ie._PADDLE_ENGINE_CACHE)
    sys.modules["paddleocr"] = fake_paddle
    ie.ensure_engine_environment = lambda *_a, **_k: None
    ie._PADDLE_ENGINE_CACHE.clear()
    try:
        ocr_engine = ie.PaddleOCREngine()
        img = Image.new("RGB", (200, 150), "white")
        dets = ocr_engine.predict(
            img, task="ocr", model="PP-OCRv5", conf=0.45, sample_path=""
        )
        check("PaddleOCR 输出四点框、文本与置信度",
              len(dets) == 2 and all(d.ann_type == "ocr_quad" for d in dets)
              and dets[0].text == "hello" and dets[1].text == "世界"
              and abs(dets[0].confidence - 0.95) < 1e-6
              and dets[0].label == "text"
              and len(dets[0].coords or []) == 4
              and dets[0].bbox == [10.0, 10.0, 100.0, 40.0],
              str(dets))
        check("PaddleOCR 构造尝试传 ocr_version 且支持 cls 调用",
              FakePaddleOCR.init_kwargs
              and FakePaddleOCR.init_kwargs[0].get("ocr_version") == "PP-OCRv5"
              and FakePaddleOCR.ocr_calls and FakePaddleOCR.ocr_calls[0][1] is True,
              f"{FakePaddleOCR.init_kwargs} / {FakePaddleOCR.ocr_calls}")
        dets_hi = ocr_engine.predict(
            img, task="ocr", model="PP-OCRv5", conf=0.8, sample_path=""
        )
        check("PaddleOCR 按 conf 过滤低置信文本",
              [d.text for d in dets_hi] == ["hello"], str(dets_hi))
        parsed = ie._parse_paddle_lines({
            "rec_texts": ["abc"], "rec_scores": [0.8],
            "dt_polys": [[[1, 1], [9, 1], [9, 5], [1, 5]]],
        })
        check("PaddleOCR 兼容 v3 风格结果字典解析",
              len(parsed) == 1 and parsed[0][1] == "abc",
              str(parsed))
        ie.ensure_engine_environment = old_ensure
        ie._PADDLE_ENGINE_CACHE.clear()
        sys.modules.pop("paddleocr", None)
        err_text = ""
        try:
            ocr_engine.predict(img, task="ocr", model="PP-OCRv5", conf=0.45)
        except ie.EngineUnavailable as exc:
            err_text = str(exc)
        check("PaddleOCR 未安装环境时抛出明确安装提示",
              "envmanger" in err_text or "paddleocr" in err_text.lower(),
              err_text)
    finally:
        ie.ensure_engine_environment = old_ensure
        ie._PADDLE_ENGINE_CACHE.clear()
        ie._PADDLE_ENGINE_CACHE.update(old_pcache)
        if old_paddle is not None:
            sys.modules["paddleocr"] = old_paddle
        else:
            sys.modules.pop("paddleocr", None)

    # ---------------- 假 SAM 适配 ----------------
    sample_img = os.path.join(tmp, "sam_input.png")
    Image.new("RGB", (320, 240), "white").save(sample_img)
    fake_weight = os.path.join(tmp, "fake_sam2_tiny.pt")
    with open(fake_weight, "wb") as fh:
        fh.write(b"fake")

    class FakeSamModel:
        instances = []

        def __init__(self, path):
            self.path = path
            self.calls = []
            FakeSamModel.instances.append(self)

        def predict(self, image, **kwargs):
            self.calls.append(kwargs)
            return [types.SimpleNamespace(
                masks=types.SimpleNamespace(
                    xy=[[[20, 30], [160, 30], [160, 150], [20, 150]]]
                ),
                boxes=types.SimpleNamespace(conf=[0.92]),
            )]

    class FakeSAM:
        def __new__(cls, path):
            return FakeSamModel(path)

    fake_sam_ultra = types.ModuleType("ultralytics")
    fake_sam_ultra.SAM = FakeSAM
    old_ultra2 = sys.modules.get("ultralytics")
    old_ensure_sam = ss.ensure_engine_environment
    old_model_info = ss.model_info
    old_sam_cache = dict(ss._SAM_MODEL_CACHE)
    sys.modules["ultralytics"] = fake_sam_ultra
    ss.ensure_engine_environment = lambda *_a, **_k: None
    ss._SAM_MODEL_CACHE.clear()

    def fake_model_info(category, filename):
        if category == "sam" and filename == "sam2.1_hiera_tiny.pt":
            return {"installed": True, "path": fake_weight}
        return {"installed": False, "path": os.path.join(tmp, filename)}

    ss.model_info = fake_model_info
    try:
        res = ss.segment(
            sample_img, 320, 240, "sam2_tiny",
            points=[[100, 90, 1], [30, 30, 0]], box=[15, 25, 170, 160],
            engine="auto",
        )
        check("SAM 真实适配：点/框提示调用权重并输出多边形",
              res.get("engine") == "sam2" and res.get("fallback_reason") == ""
              and res.get("model") == "sam2_tiny"
              and len(res.get("polygon") or []) == 4
              and res.get("confidence") == 0.92
              and res.get("bbox") == [20.0, 30.0, 160.0, 150.0],
              str(res))
        calls = FakeSamModel.instances[-1].calls[-1] if FakeSamModel.instances else {}
        check("SAM 适配传递 points/labels 与 bboxes",
              calls.get("points") == [[100.0, 90.0], [30.0, 30.0]]
              and calls.get("labels") == [1, 0]
              and calls.get("bboxes") == [[15.0, 25.0, 170.0, 160.0]]
              and FakeSamModel.instances[-1].path == fake_weight,
              str(calls))

        res_missing = ss.segment(
            sample_img, 320, 240, "sam2_small",
            points=[[50, 50, 1]], box=None, engine="auto",
        )
        check("SAM 权重缺失时自动回退 Mock 并给出下载提示",
              res_missing.get("engine") == "mock"
              and "缺少 SAM 权重" in str(res_missing.get("fallback_reason", ""))
              and len(res_missing.get("polygon") or []) >= 3,
              str(res_missing))
        res_forced = ss.segment(
            sample_img, 320, 240, "sam2_tiny",
            points=[[50, 50, 1]], box=None, engine="mock",
        )
        check("SAM engine=mock 强制 Mock 且无回退原因",
              res_forced.get("engine") == "mock"
              and res_forced.get("fallback_reason") == "",
              str(res_forced))
    finally:
        ss.model_info = old_model_info
        ss.ensure_engine_environment = old_ensure_sam
        ss._SAM_MODEL_CACHE.clear()
        ss._SAM_MODEL_CACHE.update(old_sam_cache)
        if old_ultra2 is not None:
            sys.modules["ultralytics"] = old_ultra2
        else:
            sys.modules.pop("ultralytics", None)


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="ailabeling_p2_engines_")
    server = subprocess.Popen(
        [sys.executable, "-m", "backend.main", "--host", HOST, "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = httpx.Client(base_url=BASE, timeout=30.0, trust_env=False)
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
        img_path = os.path.join(img_dir, "a.png")
        Image.new("RGB", (320, 240), "red").save(img_path)
        rr = client.post("/api/projects", json={
            "name": "p2_engines", "root_dir": os.path.join(tmp, "proj"),
        })
        assert rr.status_code == 201, rr.text
        pid = rr.json()["id"]
        rr = client.post(f"/api/projects/{pid}/samples/scan",
                         params={"folder": img_dir, "recursive": True})
        sid = rr.json()[0]["id"]

        # 1. 引擎状态接口
        rr = client.get("/api/detection/engines")
        data = rr.json() if rr.status_code == 200 else {}
        by_id = {e.get("id"): e for e in (data.get("engines") or [])}
        check("推理引擎状态接口返回三类引擎",
              rr.status_code == 200
              and {"mock", "yolo", "paddleocr"} <= set(by_id)
              and data.get("default_engine") == "auto"
              and by_id.get("mock", {}).get("available") is True
              and by_id.get("mock", {}).get("hint"),
              str(data))
        yolo_available = bool(by_id.get("yolo", {}).get("available"))
        paddle_available = bool(by_id.get("paddleocr", {}).get("available"))
        check("未安装引擎时状态接口给出明确安装提示（不阻塞启动）",
              all(
                  (e.get("available") and bool(e.get("hint")))
                  or ((not e.get("available"))
                      and ("envmanger" in str(e.get("hint"))
                           or "ultralytics" in str(e.get("hint")).lower()
                           or "paddleocr" in str(e.get("hint")).lower()))
                  for eid, e in by_id.items() if eid in ("yolo", "paddleocr")
              ),
              f"yolo={by_id.get('yolo')} paddle={by_id.get('paddleocr')}")

        # 2. 同步接口：默认/显式 mock；auto 回退或真实；显式缺失报错
        rr = client.post("/api/detection/run", json={
            "tool_id": "model_infer", "node_id": "eng_default",
            "task": "detect", "model": "yolov8n", "conf": 0.0,
            "sample_ids": [sid],
        })
        body = rr.json() if rr.status_code == 200 else []
        check("同步推理默认保持 Mock（兼容旧调用）",
              rr.status_code == 200 and body
              and body[0].get("engine") == "mock"
              and body[0].get("fallback_reason") == ""
              and body[0].get("count", 0) > 0,
              rr.text[:240])

        rr = client.post("/api/detection/run", json={
            "tool_id": "model_infer", "node_id": "eng_auto",
            "task": "detect", "model": "yolov8n", "conf": 0.0,
            "sample_ids": [sid], "engine": "auto",
        })
        auto_body = rr.json() if rr.status_code == 200 else []
        check("同步 auto 引擎可推理（缺失回退 Mock 或真实 YOLO）",
              rr.status_code == 200 and auto_body
              and (
                  (not yolo_available
                   and auto_body[0].get("engine") == "mock"
                   and ("envmanger" in str(auto_body[0].get("fallback_reason"))
                        or "ultralytics" in str(auto_body[0].get("fallback_reason")).lower()))
                  or (yolo_available and auto_body[0].get("engine") == "yolo")
              ),
              f"yolo_available={yolo_available} / {rr.text[:300]}")
        anns = client.get(f"/api/samples/{sid}/annotations", params={
            "producer": "auto:model_infer:eng_auto:",
        }).json()
        check("auto 引擎标注带实际引擎后缀与 meta",
              anns and all(
                  a["producer"].startswith("auto:model_infer:eng_auto:detect:")
                  and a["meta"].get("engine") in ("mock", "yolo")
                  for a in anns
              ),
              str(anns[:1]))

        rr = client.post("/api/detection/run", json={
            "tool_id": "model_infer", "node_id": "eng_yolo",
            "task": "detect", "model": "yolov8n", "conf": 0.0,
            "sample_ids": [sid], "engine": "yolo",
        })
        if yolo_available:
            check("显式 YOLO 引擎可推理",
                  rr.status_code == 200
                  and rr.json()[0].get("engine") == "yolo",
                  rr.text[:240])
        else:
            check("显式 YOLO 引擎缺失时返回明确安装提示",
                  rr.status_code == 400
                  and ("envmanger" in rr.text or "ultralytics" in rr.text.lower()),
                  rr.text[:300])

        rr = client.post("/api/detection/run", json={
            "tool_id": "model_infer", "node_id": "eng_bad",
            "task": "detect", "conf": 0.0, "sample_ids": [sid],
            "engine": "paddleocr",
        })
        check("引擎与任务不匹配同步接口返回 400",
              rr.status_code == 400 and "OCR" in rr.text, rr.text[:200])
        rr = client.post("/api/detection/run", json={
            "tool_id": "model_infer", "task": "detect", "sample_ids": [sid],
            "engine": "no_such_engine",
        })
        check("未知推理引擎同步接口返回 400", rr.status_code == 400, rr.text[:200])

        # 3. 后台推理任务：auto / 显式缺失
        rr = client.post("/api/detection/tasks", json={
            "project_id": pid, "tool_id": "model_infer", "node_id": "eng_task",
            "task": "detect", "model": "yolov8n", "conf": 0.0,
            "sample_ids": [sid], "engine": "auto",
        })
        check("创建 auto 后台推理任务", rr.status_code == 201, rr.text)
        job = _wait_task(client, rr.json()["id"], ("success", "failed", "cancelled"))
        res = job.get("result") or {}
        check("auto 后台推理任务结果标识实际引擎/回退原因",
              job.get("status") == "success"
              and res.get("requested_engine") == "auto"
              and res.get("engine") in ("mock", "yolo")
              and (
                  (not yolo_available
                   and res.get("engine") == "mock"
                   and bool(res.get("fallback_reason"))
                   and job.get("mock") is True
                   and any("回退 Mock" in line or "Mock" in line
                           for line in (job.get("logs") or []))
                   and "Mock" in str(job.get("message", "")))
                  or (yolo_available and res.get("engine") == "yolo"
                      and job.get("mock") is False)
              ),
              str(job)[:400])
        anns = client.get(f"/api/samples/{sid}/annotations", params={
            "producer": "auto:model_infer:eng_task:",
        }).json()
        check("后台推理结果使用实际引擎前缀（mock/yolo）",
              anns and all(
                  a["producer"] == f"auto:model_infer:eng_task:detect:{res.get('engine')}"
                  for a in anns
              ),
              str(anns[:1]))

        if not paddle_available:
            rr = client.post("/api/detection/tasks", json={
                "project_id": pid, "tool_id": "model_infer", "node_id": "eng_ocr",
                "task": "ocr", "model": "PP-OCRv5", "conf": 0.1,
                "sample_ids": [sid], "engine": "paddleocr",
            })
            ocr_job = _wait_task(client, rr.json()["id"], ("success", "failed", "cancelled"))
            check("显式 PaddleOCR 缺失时后台任务失败并提示安装",
                  ocr_job.get("status") == "failed"
                  and ("envmanger" in str(ocr_job.get("message", ""))
                       or "paddleocr" in str(ocr_job.get("message", "")).lower()),
                  str(ocr_job)[:300])

        # 4. SAM API 回退与显式 Mock
        rr = client.post("/api/sam/segment", json={
            "sample_id": sid, "model": "sam2_tiny",
            "points": [[150, 120, 1]],
        })
        seg = rr.json() if rr.status_code == 200 else {}
        check("SAM 默认 auto 在环境缺失时回退 Mock 并返回原因",
              rr.status_code == 200 and seg.get("engine") == "mock"
              and ("envmanger" in str(seg.get("fallback_reason", ""))
                   or "ultralytics" in str(seg.get("fallback_reason", "")).lower())
              and len(seg.get("polygon") or []) >= 3,
              str(seg)[:300])
        rr = client.post("/api/sam/segment", json={
            "sample_id": sid, "model": "sam2_tiny",
            "points": [[150, 120, 1]], "engine": "mock",
        })
        check("SAM engine=mock 强制 Mock 且无回退原因",
              rr.status_code == 200 and rr.json().get("engine") == "mock"
              and rr.json().get("fallback_reason") == "")
        rr = client.post("/api/sam/segment", json={
            "sample_id": sid, "model": "sam2_small",
            "box": [50, 50, 200, 180], "engine": "auto",
        })
        seg_missing = rr.json() if rr.status_code == 200 else {}
        check("SAM 缺失权重回退 Mock 并提示下载权重",
              rr.status_code == 200 and seg_missing.get("engine") == "mock"
              and isinstance(seg_missing.get("fallback_reason"), str)
              and bool(seg_missing.get("fallback_reason")),
              str(seg_missing)[:300])

        # 5. 推理页引擎选择与 auto 回退/显式 Mock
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

            def message(self, text, _ms=2000):
                self.messages.append(text)

            def refresh_all(self):
                pass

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
        page = DetectPage(ws)
        page._task_timer.stop()
        engine_ids = [page.engine_combo.itemData(i)
                      for i in range(page.engine_combo.count())]
        check("推理页提供引擎选择并默认自动",
              engine_ids == ["auto", "mock"]
              and page.engine_combo.currentData() == "auto"
              and "引擎" in page.title.text(),
              f"{engine_ids} / {page.title.text()}")

        page.run_current()
        end = time.time() + 8.0
        while time.time() < end and page._task_id is not None:
            app.processEvents()
            page._poll_task()
            time.sleep(0.03)
        label = page.task_status_label.text()
        if yolo_available:
            check("推理页 auto 引擎完成并显示真实引擎",
                  page._task_id is None and "推理完成" in label
                  and "YOLO" in label,
                  label)
        else:
            check("推理页 auto 缺失环境时显示 Mock 回退与原因",
                  page._task_id is None and "推理完成" in label
                  and "Mock" in label and "回退" in label
                  and ("envmanger" in page.task_status_label.toolTip()
                       or "ultralytics" in page.task_status_label.toolTip().lower())
                  and any("已回退 Mock" in m for m in ws.messages),
                  f"{label} / {page.task_status_label.toolTip()} / {ws.messages[-2:]}")

        mock_idx = page.engine_combo.findData("mock")
        page.engine_combo.setCurrentIndex(mock_idx)
        app.processEvents()
        check("切换 Mock 引擎更新标题且记录节点参数",
              "Mock" in page.title.text(), page.title.text())
        page.run_current()
        end = time.time() + 8.0
        while time.time() < end and page._task_id is not None:
            app.processEvents()
            page._poll_task()
            time.sleep(0.03)
        check("推理页显式 Mock 推理完成",
              page._task_id is None
              and "推理完成（Mock）" in page.task_status_label.text(),
              page.task_status_label.text())
        page.deleteLater()
        app.processEvents()

        # 6. 引擎适配单元测试（假模块，不依赖真实重型环境）
        test_engine_units(tmp)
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
