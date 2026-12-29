"""P0 稳定性与数据安全测试：轻量样本索引、批量标注同步、项目生命周期与索引。

运行方式（项目根目录）：
    python tests\\test_p0_features.py
"""
from __future__ import annotations

import os
import shutil
import sqlite3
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
PORT = 8197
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
    tmp_root = tempfile.mkdtemp(prefix="ailabeling_p0_proj_")
    tmp_root2 = tempfile.mkdtemp(prefix="ailabeling_p0_proj2_")
    img_dir = tempfile.mkdtemp(prefix="ailabeling_p0_img_")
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

        # 1. 扫描与轻量样本索引
        r = client.post("/api/projects", json={"name": "p0_feature_test", "root_dir": tmp_root})
        check("创建项目 201", r.status_code == 201, r.text)
        pid = r.json()["id"]
        for i, color in enumerate(("red", "green", "blue", "yellow")):
            Image.new("RGB", (640, 480), color).save(
                os.path.join(img_dir, f"s{i}.png")
            )
        r = client.post(f"/api/projects/{pid}/samples/scan",
                        params={"folder": img_dir, "recursive": True})
        check("扫描 4 张样本", r.status_code == 200 and len(r.json()) == 4, r.text)
        scan_items = r.json()
        check("扫描返回轻量字段",
              all("annotations" not in it and "name" in it and "annotation_count" in it
                  for it in scan_items))
        sids = [it["id"] for it in scan_items]

        r = client.get(f"/api/projects/{pid}/samples")
        rows = r.json()
        check("轻量列表 4 条", r.status_code == 200 and len(rows) == 4, r.text)
        check("轻量列表不携带标注正文",
              all("annotations" not in it for it in rows))
        check("轻量列表包含必需字段",
              all({"id", "path", "name", "width", "height", "status", "annotation_count"} <= set(it)
                  for it in rows))
        ordered_ids = [it["id"] for it in rows]

        for sid in sids:
            client.put(f"/api/samples/{sid}", json={"width": 640, "height": 480})

        # 2. 批量标注同步：显式幂等 ann_id + 状态流转
        r = client.post(f"/api/samples/{ordered_ids[0]}/annotations/batch", json={
            "delete": [],
            "upsert": [
                {"ann_id": "id-a", "type": "rect", "label": "cat",
                 "coords": [10, 10, 100, 100], "producer": "manual"},
                {"ann_id": "id-b", "type": "rect", "label": "dog",
                 "coords": [20, 20, 120, 120], "producer": "manual"},
            ],
        })
        check("批量新增 200 且 2 条", r.status_code == 200 and len(r.json()) == 2, r.text)
        r = client.post(f"/api/samples/{ordered_ids[0]}/annotations/batch", json={
            "delete": [],
            "upsert": [
                {"ann_id": "id-a", "type": "rect", "label": "cat",
                 "coords": [10, 10, 100, 100], "producer": "manual"},
                {"ann_id": "id-b", "type": "rect", "label": "dog",
                 "coords": [20, 20, 120, 120], "producer": "manual"},
            ],
        })
        check("重复提交幂等不增行", r.status_code == 200 and len(r.json()) == 2, r.text)
        r = client.get(f"/api/samples/{ordered_ids[0]}")
        check("真实人工标注后状态 labeled",
              r.json()["status"] == "labeled", r.text)

        client.post(f"/api/samples/{ordered_ids[1]}/annotations/batch", json={
            "delete": [],
            "upsert": [
                {"ann_id": "id-c", "type": "rect", "label": "cat",
                 "coords": [30, 30, 90, 90], "producer": "manual"},
            ],
        })
        client.post(f"/api/samples/{ordered_ids[2]}/annotations/batch", json={
            "delete": [],
            "upsert": [
                {"ann_id": "id-d", "type": "rect", "label": "dog",
                 "coords": [5, 5, 50, 50], "producer": "auto:model_infer:default:detect:mock"},
            ],
        })

        rows = client.get(f"/api/projects/{pid}/samples").json()
        by_id = {it["id"]: it for it in rows}
        check("annotation_count 正确",
              [by_id[i]["annotation_count"] for i in ordered_ids] == [2, 1, 1, 0],
              str([by_id[i]["annotation_count"] for i in ordered_ids]))
        check("人工标注状态流转 labeled / pending",
              [by_id[i]["status"] for i in ordered_ids]
              == ["labeled", "labeled", "pending", "pending"],
              str([by_id[i]["status"] for i in ordered_ids]))

        # 3. 列表过滤与分页
        page = client.get(f"/api/projects/{pid}/samples",
                          params={"offset": 1, "limit": 2}).json()
        check("offset/limit 分页", [it["id"] for it in page] == ordered_ids[1:3],
              str([it["id"] for it in page]))
        labeled = client.get(f"/api/projects/{pid}/samples",
                             params={"status": "labeled"}).json()
        check("按 status 过滤", [it["id"] for it in labeled] == ordered_ids[:2])
        cats = client.get(f"/api/projects/{pid}/samples",
                          params={"label": "cat"}).json()
        check("按 label 过滤", {it["id"] for it in cats} == set(ordered_ids[:2]))
        pending_dogs = client.get(f"/api/projects/{pid}/samples",
                                  params={"status": "pending", "label": "dog"}).json()
        check("status + label 组合过滤",
              [it["id"] for it in pending_dogs] == [ordered_ids[2]])

        # 4. 批量样本详情与标签统计
        r = client.post("/api/samples/details",
                        json={"ids": [ordered_ids[0], ordered_ids[2], 99999999]})
        details = r.json()
        check("批量详情按请求顺序返回",
              [d["id"] for d in details] == [ordered_ids[0], ordered_ids[2]], r.text)
        check("批量详情包含 annotations",
              len(details[0]["annotations"]) == 2 and len(details[1]["annotations"]) == 1)
        stats = client.get(f"/api/projects/{pid}/label-stats").json()
        check("label-stats 统计", stats.get("cat") == 2 and stats.get("dog") == 2, str(stats))

        # 5. 批量更新 + 删除幂等；删除人工后状态回落 pending
        payload = {
            "delete": ["id-b"],
            "upsert": [
                {"ann_id": "id-a", "type": "rect", "label": "bird",
                 "coords": [15, 15, 150, 150], "producer": "manual"},
            ],
        }
        r = client.post(f"/api/samples/{ordered_ids[0]}/annotations/batch", json=payload)
        anns = r.json()
        check("批量更新+删除", r.status_code == 200 and len(anns) == 1
              and anns[0]["label"] == "bird" and anns[0]["coords"] == [15, 15, 150, 150], r.text)
        r = client.post(f"/api/samples/{ordered_ids[0]}/annotations/batch", json=payload)
        check("更新+删除重复提交幂等", r.status_code == 200 and len(r.json()) == 1)
        stats = client.get(f"/api/projects/{pid}/label-stats").json()
        check("标签统计随更新变化",
              stats.get("bird") == 1 and stats.get("cat") == 1 and stats.get("dog") == 1,
              str(stats))

        r = client.post(f"/api/samples/{ordered_ids[0]}/annotations/batch",
                        json={"delete": ["id-a"], "upsert": []})
        check("删除最后人工标注后状态 pending",
              r.status_code == 200 and len(r.json()) == 0
              and client.get(f"/api/samples/{ordered_ids[0]}").json()["status"] == "pending")

        # 6. 项目级清除 AI 标注
        r = client.delete(f"/api/projects/{pid}/annotations/clear",
                          params={"producer": "auto:model_infer:default:detect:mock"})
        check("项目级清除自动标注", r.status_code == 200 and r.json().get("cleared") == 1, r.text)
        row = next(it for it in client.get(f"/api/projects/{pid}/samples").json()
                   if it["id"] == ordered_ids[2])
        check("自动标注清除后计数归零", row["annotation_count"] == 0)

        # 7. SQLite 索引
        db_path = os.path.join(_ROOT, "backend", "data", "ailabeling.db")
        conn = sqlite3.connect(db_path)
        try:
            sample_ix = {row[1] for row in conn.execute("PRAGMA index_list('samples')")}
            ann_ix = {row[1]: row[2] for row in conn.execute("PRAGMA index_list('annotations')")}
        finally:
            conn.close()
        check("samples.project_id 索引存在", "ix_samples_project_id" in sample_ix, str(sample_ix))
        check("annotations.sample_id 索引存在",
              "ix_annotations_sample_id" in ann_ix, str(ann_ix))
        check("annotations.ann_id 唯一索引存在",
              ann_ix.get("ix_annotations_ann_id") == 1, str(ann_ix))

        # 8. 删除项目：保留 / 删除本地目录
        r = client.delete(f"/api/projects/{pid}", params={"delete_files": "false"})
        check("仅删除项目记录 200", r.status_code == 200, r.text)
        check("保留本地目录", os.path.isdir(tmp_root))
        r = client.get(f"/api/projects/{pid}")
        check("项目已删除 404", r.status_code == 404)

        r = client.post("/api/projects", json={"name": "p0_delete_files", "root_dir": tmp_root2})
        check("创建第二个项目 201", r.status_code == 201, r.text)
        pid2 = r.json()["id"]
        check("第二个项目目录已创建", os.path.isdir(tmp_root2))
        r = client.delete(f"/api/projects/{pid2}", params={"delete_files": "true"})
        check("删除记录并删除目录 200", r.status_code == 200, r.text)
        check("本地目录已删除", not os.path.exists(tmp_root2))
    finally:
        client.close()
        server.terminate()
        try:
            server.wait(timeout=5)
        except Exception:
            server.kill()
        shutil.rmtree(tmp_root, ignore_errors=True)
        shutil.rmtree(tmp_root2, ignore_errors=True)
        shutil.rmtree(img_dir, ignore_errors=True)

    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
