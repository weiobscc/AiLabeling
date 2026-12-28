"""P1-6 导入互通测试：YOLO / COCO / VOC / PaddleOCR 导入与格式转换。

运行方式（项目根目录）：
    python tests\\test_p1_import.py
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
PORT = 8195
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
    server = subprocess.Popen(
        [sys.executable, "-m", "backend.main", "--host", HOST, "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = httpx.Client(base_url=BASE, timeout=30.0, trust_env=False)
    tmp = tempfile.mkdtemp(prefix="ailabeling_import_")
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

        # 源项目：2 张图片，矩形 + 多边形 + OCR 四点
        r = client.post("/api/projects", json={"name": "import_src", "root_dir": os.path.join(tmp, "src_proj")})
        check("创建源项目", r.status_code == 201, r.text)
        pid = r.json()["id"]
        img_dir = os.path.join(tmp, "imgs")
        os.makedirs(img_dir)
        for idx, color in enumerate(("red", "blue")):
            Image.new("RGB", (640, 480), color).save(os.path.join(img_dir, f"img{idx}.png"))
        r = client.post(f"/api/projects/{pid}/samples/scan",
                        params={"folder": img_dir, "recursive": True})
        samples = r.json()
        check("源项目扫描 2 张", len(samples) == 2)
        by_name = {os.path.basename(s["path"]): s["id"] for s in samples}
        sid0 = by_name["img0.png"]
        sid1 = by_name["img1.png"]
        client.put(f"/api/samples/{sid0}", json={"width": 640, "height": 480})
        client.put(f"/api/samples/{sid1}", json={"width": 640, "height": 480})
        client.post(f"/api/samples/{sid0}/annotations", json={
            "label": "cat", "coords": [50, 60, 250, 260], "ann_type": "rect", "producer": "manual",
        })
        client.post(f"/api/samples/{sid0}/annotations", json={
            "label": "cat", "coords": [[100, 100], [300, 120], [280, 320], [80, 280]],
            "ann_type": "poly", "producer": "manual",
        })
        client.post(f"/api/samples/{sid1}/annotations", json={
            "label": "dog", "coords": [30, 40, 200, 180], "ann_type": "rect", "producer": "manual",
        })
        client.post(f"/api/samples/{sid1}/annotations", json={
            "label": "text", "coords": [[100, 80], [400, 80], [400, 160], [100, 160]],
            "ann_type": "ocr_quad", "text": "HELLO", "producer": "manual",
        })

        def new_target_project(name: str) -> int:
            rr = client.post("/api/projects", json={
                "name": name, "root_dir": os.path.join(tmp, f"{name}_proj"),
            })
            assert rr.status_code == 201, rr.text
            return rr.json()["id"]

        def import_dir(target_pid: int, folder: str, fmt: str = "auto", **extra) -> dict:
            body = {"project_id": target_pid, "source_path": folder, "format": fmt}
            body.update(extra)
            rr = client.post("/api/import/dataset", json=body)
            check(f"导入 {fmt} 返回 200", rr.status_code == 200, rr.text)
            return rr.json() if rr.status_code == 200 else {}

        # 1. 导出 YOLO-det 再导入（自动识别）
        r = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "exp_yolo_det"),
            "format": "yolo_det", "include_auto": False, "val_ratio": 0.0,
        })
        yolo_det_dir = r.json()["output_dir"]
        tpid = new_target_project("imp_yolo_det")
        rep = import_dir(tpid, yolo_det_dir)
        check("YOLO-det 自动识别格式", rep.get("format") == "yolo_det", str(rep))
        check("YOLO-det 导入 2 样本 2 矩形",
              rep.get("samples_created") == 2 and rep.get("annotations_imported") == 2, str(rep))
        # 重复导入跳过
        rep2 = import_dir(tpid, yolo_det_dir)
        check("重复导入跳过已有标注",
              rep2.get("annotations_imported") == 0 and rep2.get("annotations_skipped") == 2, str(rep2))
        samples_t = client.get(f"/api/projects/{tpid}/samples").json()
        detail = client.post("/api/samples/details", json={"ids": [samples_t[0]["id"]]}).json()[0]
        first = detail["annotations"][0]
        check("导入矩形坐标正确",
              len(first["coords"]) == 4 and abs(first["coords"][0] - 50) <= 2
              and abs(first["coords"][3] - 260) <= 2, str(first))

        # 2. YOLO-seg 导入 + 导出 COCO-seg（格式转换）
        r = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "exp_yolo_seg"),
            "format": "yolo_seg", "include_auto": False, "val_ratio": 0.0,
        })
        yolo_seg_dir = r.json()["output_dir"]
        tpid2 = new_target_project("imp_yolo_seg")
        rep = import_dir(tpid2, yolo_seg_dir)
        check("YOLO-seg 导入格式", rep.get("format") == "yolo_seg", str(rep))
        check("YOLO-seg 导入多边形与矩形",
              rep.get("annotations_imported", 0) >= 3, str(rep))
        r = client.post("/api/export/dataset", json={
            "project_id": tpid2, "output_dir": os.path.join(tmp, "conv_coco"),
            "format": "coco_seg", "include_auto": False, "val_ratio": 0.0,
        })
        conv_dir = r.json().get("output_dir", "")
        coco_json = os.path.join(conv_dir, "annotations", "instances_train.json")
        check("YOLO-seg → COCO-seg 转换产出", os.path.isfile(coco_json))
        if os.path.isfile(coco_json):
            with open(coco_json, "r", encoding="utf-8") as f:
                coco = json.load(f)
            check("转换后 COCO 有多边形 segmentation",
                  any(a.get("segmentation") for a in coco.get("annotations", [])))

        # 3. COCO-seg 导出再导入
        r = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "exp_coco"),
            "format": "coco_seg", "include_auto": False, "val_ratio": 0.0,
        })
        coco_dir = r.json()["output_dir"]
        tpid3 = new_target_project("imp_coco")
        rep = import_dir(tpid3, coco_dir)
        check("COCO 自动识别格式", rep.get("format") == "coco_seg", str(rep))
        check("COCO 导入 2 样本 >=3 标注",
              rep.get("samples_created") == 2 and rep.get("annotations_imported", 0) >= 3, str(rep))

        # 4. Pascal VOC 导入
        voc_dir = os.path.join(tmp, "voc_data")
        os.makedirs(os.path.join(voc_dir, "JPEGImages"))
        os.makedirs(os.path.join(voc_dir, "Annotations"))
        Image.new("RGB", (320, 240), "green").save(os.path.join(voc_dir, "JPEGImages", "v1.jpg"))
        with open(os.path.join(voc_dir, "Annotations", "v1.xml"), "w", encoding="utf-8") as f:
            f.write("""<annotation>
  <filename>v1.jpg</filename>
  <size><width>320</width><height>240</height></size>
  <object><name>apple</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>110</xmax><ymax>120</ymax></bndbox></object>
</annotation>""")
        tpid4 = new_target_project("imp_voc")
        rep = import_dir(tpid4, voc_dir)
        check("VOC 自动识别格式", rep.get("format") == "voc", str(rep))
        check("VOC 导入 1 样本 1 标注",
              rep.get("samples_created") == 1 and rep.get("annotations_imported") == 1, str(rep))

        # 5. PaddleOCR det 导出再导入（文本即内容，不生成类别标签）
        r = client.post("/api/export/paddleocr", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "exp_ocr"),
            "mode": "det", "include_auto": False, "copy_images": True,
        })
        ocr_dir = r.json()["output_dir"]
        tpid5 = new_target_project("imp_ocr")
        rep = import_dir(tpid5, ocr_dir)
        check("PaddleOCR det 自动识别", rep.get("format") == "paddleocr_det", str(rep))
        check("PaddleOCR 导入全部文本框（4 条）且不生成标签",
              rep.get("annotations_imported") == 4 and rep.get("labels_created") == 0, str(rep))
        labels = client.get(f"/api/projects/{tpid5}/labels").json()
        check("OCR 文本不写入项目标签", "text" not in labels, str(labels))
        ss = client.get(f"/api/projects/{tpid5}/samples").json()
        all_anns = []
        if ss:
            details = client.post(
                "/api/samples/details", json={"ids": [s["id"] for s in ss]}
            ).json()
            for detail in details:
                all_anns.extend(detail.get("annotations", []))
        ocr_ann = next((a for a in all_anns if a.get("text") == "HELLO"), None)
        check("导入 OCR 文本与四点保留",
              ocr_ann is not None and ocr_ann.get("type") == "ocr_quad"
              and ocr_ann.get("label") == "text"
              and len(ocr_ann.get("coords", [])) == 4, str(ocr_ann))

        # 6. 非法路径/格式
        r = client.post("/api/import/dataset", json={
            "project_id": tpid5, "source_path": os.path.join(tmp, "not_exists"),
        })
        check("不存在目录返回 400", r.status_code == 400, r.text)

        for p in (pid, tpid, tpid2, tpid3, tpid4, tpid5):
            try:
                client.delete(f"/api/projects/{p}?delete_files=false")
            except Exception:
                pass
    finally:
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
