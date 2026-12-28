"""P1 补全测试：OBB / Pose / Classify 导入导出、导出校验、PaddleOCR 透视裁剪与 difficult、COCO 配置。

运行方式（项目根目录）：
    python tests\\test_p1_complete.py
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
PORT = 8199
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
    tmp = tempfile.mkdtemp(prefix="ailabeling_p1_complete_")
    created_projects: list = []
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

        def new_project(name: str) -> int:
            rr = client.post("/api/projects", json={
                "name": name, "root_dir": os.path.join(tmp, f"{name}_proj"),
            })
            assert rr.status_code == 201, rr.text
            pid = rr.json()["id"]
            created_projects.append(pid)
            return pid

        def add_ann(sid: int, **fields) -> dict:
            rr = client.post(f"/api/samples/{sid}/annotations", json=fields)
            check(f"创建标注 {fields.get('ann_type')}", rr.status_code == 201, rr.text)
            return rr.json() if rr.status_code == 201 else {}

        def import_dir(target_pid: int, folder: str, fmt: str = "auto") -> dict:
            rr = client.post("/api/import/dataset", json={
                "project_id": target_pid, "source_path": folder, "format": fmt,
            })
            check(f"导入 {fmt} 返回 200", rr.status_code == 200, rr.text)
            return rr.json() if rr.status_code == 200 else {}

        def sample_anns(sid: int) -> list:
            return client.get(f"/api/samples/{sid}/annotations").json()

        # ---------------- 主项目：OBB / Pose / OCR / Rect / Classify ----------------
        pid = new_project("p1_complete_main")
        for lb in ("cat", "dog", "person"):
            client.post(f"/api/projects/{pid}/labels", json={"name": lb})
        img_dir = os.path.join(tmp, "imgs")
        os.makedirs(img_dir)
        img0 = os.path.join(img_dir, "img0.png")
        img1 = os.path.join(img_dir, "img1.png")
        Image.new("RGB", (640, 480), "white").save(img0)
        Image.new("RGB", (640, 480), "gray").save(img1)
        r = client.post(f"/api/projects/{pid}/samples/scan",
                        params={"folder": img_dir, "recursive": True})
        by_name = {os.path.basename(s["path"]): s["id"] for s in r.json()}
        sid0, sid1 = by_name["img0.png"], by_name["img1.png"]
        client.put(f"/api/samples/{sid0}", json={"width": 640, "height": 480})
        client.put(f"/api/samples/{sid1}", json={"width": 640, "height": 480})

        obb_pts = [[100, 100], [220, 120], [210, 180], [90, 160]]
        kp_pts = [[140, 130], [180, 150]]
        add_ann(sid0, label="cat", coords=[40, 40, 140, 140], ann_type="rect", producer="manual")
        add_ann(sid0, label="cat", coords=obb_pts, ann_type="obb", producer="manual")
        add_ann(sid0, label="person", coords=kp_pts, ann_type="keypoint", producer="manual",
                meta={"bbox": [120, 110, 200, 170], "visibility": [2, 2], "keypoints_total": 2})
        add_ann(sid0, label="text",
                coords=[[100, 100], [300, 120], [290, 160], [90, 140]],
                ann_type="ocr_quad", text="TILT", producer="manual",
                meta={"difficult": True})
        add_ann(sid1, label="dog", coords=[], ann_type="cls", producer="manual")

        # 预览接口支持新格式
        r = client.get(f"/api/export/preview/{pid}", params={"format": "yolo_obb"})
        check("预览 yolo_obb", r.status_code == 200 and r.json().get("images") == 1, r.text)
        r = client.get(f"/api/export/preview/{pid}", params={"format": "yolo_pose"})
        check("预览 yolo_pose", r.status_code == 200 and r.json().get("images") == 1, r.text)
        r = client.get(f"/api/export/preview/{pid}", params={"format": "yolo_cls"})
        check("预览 yolo_cls", r.status_code == 200 and r.json().get("images") == 1, r.text)

        # ---------------- YOLO OBB 导出 + 导入 ----------------
        r = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "exp_obb"),
            "format": "yolo_obb", "include_auto": False, "val_ratio": 0.0,
        })
        check("OBB 导出 200", r.status_code == 200, r.text)
        rep = r.json()
        obb_dir = rep["output_dir"]
        obb_files = [os.path.join(root, f) for root, _d, fs in os.walk(os.path.join(obb_dir, "labels"))
                     for f in fs if f.endswith(".txt")]
        obb_line = ""
        if obb_files:
            with open(obb_files[0], "r", encoding="utf-8") as f:
                obb_line = f.read().strip().splitlines()[0]
        check("OBB 标注行含 类 + 8 坐标", len(obb_line.split()) == 9 and obb_line.startswith("0 "), obb_line)
        check("OBB 附带校验报告与日志",
              os.path.isfile(os.path.join(obb_dir, "validation.json"))
              and os.path.isfile(os.path.join(obb_dir, "export_log.txt")))
        opid = new_project("p1_imp_obb")
        irep = import_dir(opid, obb_dir)
        check("OBB 自动识别", irep.get("format") == "yolo_obb", str(irep))
        isamples = client.get(f"/api/projects/{opid}/samples").json()
        im_anns = sample_anns(isamples[0]["id"]) if isamples else []
        obb_ann = next((a for a in im_anns if a["type"] == "obb"), None)
        check("OBB 导入保留四角",
              obb_ann is not None and len(obb_ann["coords"]) == 4
              and abs(obb_ann["coords"][0][0] - 100) <= 3, str(obb_ann))

        # ---------------- YOLO Pose 导出 + 导入 ----------------
        r = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "exp_pose"),
            "format": "yolo_pose", "include_auto": False, "val_ratio": 0.0,
        })
        check("Pose 导出 200", r.status_code == 200, r.text)
        pose_dir = r.json()["output_dir"]
        with open(os.path.join(pose_dir, "data.yaml"), "r", encoding="utf-8") as f:
            yaml_text = f.read()
        check("Pose data.yaml 含 kpt_shape", "kpt_shape: [2, 3]" in yaml_text, yaml_text)
        pose_files = [os.path.join(root, f) for root, _d, fs in os.walk(os.path.join(pose_dir, "labels"))
                      for f in fs if f.endswith(".txt")]
        pose_line = ""
        if pose_files:
            with open(pose_files[0], "r", encoding="utf-8") as f:
                pose_line = f.read().strip().splitlines()[0]
        check("Pose 标注行含类+框+2组关键点", len(pose_line.split()) == 1 + 4 + 2 * 3, pose_line)
        ppid = new_project("p1_imp_pose")
        irep = import_dir(ppid, pose_dir)
        check("Pose 自动识别", irep.get("format") == "yolo_pose", str(irep))
        psamples = client.get(f"/api/projects/{ppid}/samples").json()
        p_anns = sample_anns(psamples[0]["id"]) if psamples else []
        kp_ann = next((a for a in p_anns if a["type"] == "keypoint"), None)
        check("关键点导入保留点位与元数据",
              kp_ann is not None and len(kp_ann["coords"]) == 2
              and kp_ann.get("meta", {}).get("visibility") == [2, 2]
              and len(kp_ann.get("meta", {}).get("bbox", [])) == 4, str(kp_ann))

        # ---------------- YOLO Classify 导出 + 导入 ----------------
        r = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "exp_cls"),
            "format": "yolo_cls", "include_auto": False, "val_ratio": 0.0,
        })
        check("Classify 导出 200", r.status_code == 200, r.text)
        cls_dir = r.json()["output_dir"]
        check("Classify 按类别目录输出",
              os.path.isdir(os.path.join(cls_dir, "train", "dog"))
              and os.path.isdir(os.path.join(cls_dir, "val")))
        cpid = new_project("p1_imp_cls")
        irep = import_dir(cpid, cls_dir)
        check("Classify 自动识别", irep.get("format") == "yolo_cls", str(irep))
        csamples = client.get(f"/api/projects/{cpid}/samples").json()
        c_anns = sample_anns(csamples[0]["id"]) if csamples else []
        check("分类标注导入",
              bool(c_anns) and c_anns[0]["type"] == "cls" and c_anns[0]["label"] == "dog",
              str(c_anns))

        # ---------------- COCO 配置模板 ----------------
        r = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "exp_coco_cfg"),
            "format": "coco_seg", "include_auto": False, "val_ratio": 0.0,
            "generate_configs": True,
        })
        check("COCO 配置导出 200", r.status_code == 200, r.text)
        coco_dir = r.json()["output_dir"]
        check("COCO 生成训练框架配置",
              os.path.isfile(os.path.join(coco_dir, "configs", "ultralytics_coco.yaml"))
              and os.path.isfile(os.path.join(coco_dir, "configs", "mmdetection_README.md")))
        with open(os.path.join(coco_dir, "manifest.json"), "r", encoding="utf-8") as f:
            manifest = json.load(f)
        check("COCO manifest 记录配置与校验",
              "configs" in manifest and "validation" in manifest, str(manifest.keys()))

        # ---------------- PaddleOCR rec 透视裁剪 + difficult ----------------
        r = client.post("/api/export/paddleocr", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "exp_ocr_rec"),
            "mode": "rec", "include_auto": False, "copy_images": True,
        })
        check("OCR rec 导出 200", r.status_code == 200, r.text)
        rec_dir = r.json()["output_dir"]
        with open(os.path.join(rec_dir, "rec_gt.txt"), "r", encoding="utf-8") as f:
            rec_lines = f.read().strip().splitlines()
        rec_line = next((ln for ln in rec_lines if "TILT" in ln), "")
        check("rec_gt 保留 difficult 标记", rec_line.endswith("\t1"), rec_line)
        rec_img_name = rec_line.split("\t")[0]
        rec_img_path = os.path.join(rec_dir, rec_img_name)
        with Image.open(rec_img_path) as crop:
            cw, ch = crop.size
        check("rec 按四点透视裁剪为横向文本图",
              170 <= cw <= 230 and 25 <= ch <= 60 and cw > ch * 3, f"{cw}x{ch}")
        rpid = new_project("p1_imp_rec")
        irep = import_dir(rpid, rec_dir)
        check("PaddleOCR rec 自动识别", irep.get("format") == "paddleocr_rec", str(irep))
        rsamples = client.get(f"/api/projects/{rpid}/samples").json()
        r_anns = sample_anns(rsamples[0]["id"]) if rsamples else []
        r_ann = r_anns[0] if r_anns else None
        check("rec 导入文本与 difficult",
              r_ann is not None and r_ann["type"] == "ocr_quad"
              and r_ann["text"] == "TILT" and r_ann.get("meta", {}).get("difficult") is True,
              str(r_ann))

        # ---------------- 导出前校验报告 ----------------
        vpid = new_project("p1_validation")
        vimg_dir = os.path.join(tmp, "v_imgs")
        os.makedirs(vimg_dir)
        vimg = os.path.join(vimg_dir, "v0.png")
        Image.new("RGB", (320, 240), "blue").save(vimg)
        r = client.post(f"/api/projects/{vpid}/samples/scan",
                        params={"folder": vimg_dir, "recursive": True})
        vsid = r.json()[0]["id"]
        client.put(f"/api/samples/{vsid}", json={"width": 320, "height": 240})
        add_ann(vsid, label="ghost", coords=[20, 20, 80, 80], ann_type="rect", producer="manual")
        add_ann(vsid, label="object", coords=[-50, -50, 400, 300], ann_type="rect", producer="manual")
        add_ann(vsid, label="object", coords=[30, 30, 31, 31], ann_type="rect", producer="manual")
        r = client.post("/api/export/dataset", json={
            "project_id": vpid, "output_dir": os.path.join(tmp, "exp_val"),
            "format": "yolo_det", "include_auto": False, "val_ratio": 0.0,
        })
        check("校验导出 200", r.status_code == 200, r.text)
        vrep = r.json()
        vdir = vrep["output_dir"]
        with open(os.path.join(vdir, "validation.json"), "r", encoding="utf-8") as f:
            vdata = json.load(f)
        counts = vdata.get("counts", {})
        check("校验覆盖非法类别/越界/极小框",
              counts.get("invalid_label", 0) >= 1
              and counts.get("out_of_bounds", 0) >= 1
              and counts.get("tiny_box", 0) >= 1, str(counts))
        with open(os.path.join(vdir, "export_log.txt"), "r", encoding="utf-8") as f:
            vlog = f.read()
        check("导出日志可定位样本路径", vimg in vlog, vlog[:200])
        check("响应含校验摘要", vrep.get("validation", {}).get("total", 0) >= 3, str(vrep.get("validation")))

    finally:
        for p in created_projects:
            try:
                client.delete(f"/api/projects/{p}?delete_files=false")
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
