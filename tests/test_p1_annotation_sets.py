"""标注集隔离与单流程模型测试：标注集 CRUD、流程类型校验、缓存、上游来源导出、前端会话。"""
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
PORT = 8207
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
    tmp = tempfile.mkdtemp(prefix="ailabeling_sets_")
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
        root_dir = os.path.join(tmp, "proj")
        rr = client.post("/api/projects", json={
            "name": "sets_test", "root_dir": root_dir,
        })
        assert rr.status_code == 201, rr.text
        pid = rr.json()["id"]

        nodes = [
            {"id": "n1", "tool_id": "image_loader", "params": {}, "level": 0},
            {"id": "p1", "tool_id": "preprocess_resize",
             "params": {"width": 160, "height": 120, "keep_ratio": False}, "level": 1},
            {"id": "p2", "tool_id": "preprocess_gray", "params": {}, "level": 2},
            {"id": "m1", "tool_id": "manual_label",
             "params": {"annotation_set_id": "set_a"}, "level": 3, "order": 0},
            {"id": "m2", "tool_id": "manual_label",
             "params": {"annotation_set_id": "set_b"}, "level": 3, "order": 1},
            {"id": "o1", "tool_id": "ocr_label",
             "params": {"annotation_set_id": "set_c"}, "level": 3, "order": 2},
            {"id": "e1", "tool_id": "export_dataset",
             "params": {"format": "yolo_det"}, "level": 4},
            {"id": "t1", "tool_id": "model_train",
             "params": {"framework": "yolo"}, "level": 5},
        ]
        links = [
            {"from": "n1", "to": "p1"},
            {"from": "p1", "to": "p2"},
            {"from": "p2", "to": "m1"},
            {"from": "p2", "to": "m2"},
            {"from": "p2", "to": "o1"},
            {"from": "m1", "to": "e1"},
            {"from": "m2", "to": "e1"},
            {"from": "o1", "to": "e1"},
            {"from": "e1", "to": "t1"},
        ]
        pipeline = {"schema_version": 3, "nodes": nodes, "links": links}
        rr = client.put(f"/api/projects/{pid}/pipeline", json=pipeline)
        check("保存单流程 schema v3 并校验类型连接",
              rr.status_code == 200
              and rr.json().get("schema_version") == 3
              and "branches" not in rr.json()
              and len(rr.json().get("links", [])) == 9
              and len(rr.json().get("nodes", [])) == 8,
              rr.text)
        saved = rr.json()
        by_id = {n["id"]: n for n in saved["nodes"]}

        # 非法连接：训练节点不能接收标注输出，也不能有后继
        bad1 = {"schema_version": 3, "nodes": nodes, "links": links + [{"from": "m1", "to": "t1"}]}
        rr = client.put(f"/api/projects/{pid}/pipeline", json=bad1)
        check("标注节点直接连训练节点被拒绝",
              rr.status_code == 400 and "类型不兼容" in rr.text, rr.text)
        bad2 = {"schema_version": 3, "nodes": nodes, "links": links + [{"from": "t1", "to": "o1"}]}
        rr = client.put(f"/api/projects/{pid}/pipeline", json=bad2)
        check("训练节点设置后继被类型校验拒绝",
              rr.status_code == 400 and "类型不兼容" in rr.text, rr.text)
        bad3 = {"schema_version": 3, "nodes": nodes, "links": links + [{"from": "m1", "to": "o1"}]}
        rr = client.put(f"/api/projects/{pid}/pipeline", json=bad3)
        check("标注节点之间非法连接被拒绝",
              rr.status_code == 400 and "类型不兼容" in rr.text, rr.text)
        bad4 = {"schema_version": 3, "nodes": nodes, "links": links + [{"from": "p1", "to": "missing"}]}
        rr = client.put(f"/api/projects/{pid}/pipeline", json=bad4)
        check("不存在节点的连接被拒绝", rr.status_code == 400, rr.text)

        # 样本与三分支标注
        rr = client.post(f"/api/projects/{pid}/samples/scan",
                         params={"folder": img_dir, "recursive": True})
        sid = rr.json()[0]["id"]
        client.put(f"/api/samples/{sid}", json={"width": 320, "height": 240})
        rr = client.post(f"/api/samples/{sid}/annotations", json={
            "label": "cat", "coords": [10, 10, 100, 100], "ann_type": "rect",
            "producer": "manual", "annotation_set_id": "set_a", "source_node_id": "m1",
        })
        check("创建 set_a 标注 201",
              rr.status_code == 201
              and rr.json().get("annotation_set_id") == "set_a"
              and rr.json().get("source_node_id") == "m1", rr.text)
        rr = client.post(f"/api/samples/{sid}/annotations", json={
            "label": "dog", "coords": [120, 30, 220, 150], "ann_type": "rect",
            "producer": "manual", "annotation_set_id": "set_b", "source_node_id": "m2",
        })
        check("创建 set_b 标注 201", rr.status_code == 201, rr.text)
        rr = client.post(f"/api/samples/{sid}/annotations", json={
            "label": "text", "coords": [[10, 10], [80, 10], [80, 40], [10, 40]],
            "ann_type": "ocr_quad", "text": "hello",
            "producer": "manual", "annotation_set_id": "set_c", "source_node_id": "o1",
        })
        check("创建 set_c OCR 标注 201", rr.status_code == 201, rr.text)

        def anns(set_id):
            return client.get(f"/api/samples/{sid}/annotations",
                              params={"annotation_set_id": set_id}).json()

        check("标注按 annotation_set_id 隔离",
              [a["label"] for a in anns("set_a")] == ["cat"]
              and [a["label"] for a in anns("set_b")] == ["dog"]
              and [a["text"] for a in anns("set_c")] == ["hello"]
              and len(anns("default")) == 0,
              f"{anns('set_a')} / {anns('set_b')} / {anns('default')}")

        rr = client.post("/api/samples/details", json={
            "ids": [sid], "annotation_set_id": "set_a",
        })
        det_a = rr.json()[0]
        rr = client.post("/api/samples/details", json={
            "ids": [sid], "annotation_set_id": "set_b",
        })
        det_b = rr.json()[0]
        rr = client.post("/api/samples/details", json={
            "ids": [sid], "annotation_set_id": "default",
        })
        det_d = rr.json()[0]
        check("样本详情与状态按标注集计算",
              det_a.get("status") == "labeled"
              and [a["label"] for a in det_a["annotations"]] == ["cat"]
              and [a["label"] for a in det_b["annotations"]] == ["dog"]
              and det_d.get("status") == "pending"
              and det_d.get("annotations") == [],
              f"{det_a.get('status')} / {det_b.get('status')} / {det_d.get('status')}")

        rows_a = client.get(f"/api/projects/{pid}/samples", params={
            "annotation_set_id": "set_a", "status": "labeled", "label": "cat",
        }).json()
        rows_b = client.get(f"/api/projects/{pid}/samples", params={
            "annotation_set_id": "set_b", "label": "cat",
        }).json()
        rows_default = client.get(f"/api/projects/{pid}/samples", params={
            "annotation_set_id": "default",
        }).json()
        check("样本列表状态/标签过滤按标注集生效",
              len(rows_a) == 1 and rows_a[0]["annotation_count"] == 1
              and rows_b == []
              and rows_default[0]["status"] == "pending"
              and rows_default[0]["annotation_count"] == 0,
              f"{rows_a} / {rows_b} / {rows_default}")
        stats_a = client.get(f"/api/projects/{pid}/label-stats",
                             params={"annotation_set_id": "set_a"}).json()
        stats_b = client.get(f"/api/projects/{pid}/label-stats",
                             params={"annotation_set_id": "set_b"}).json()
        check("标签统计按标注集隔离",
              stats_a == {"cat": 1} and stats_b == {"dog": 1},
              f"{stats_a} / {stats_b}")

        # 批量同步按标注集作用域 + source_node_id
        rr = client.post(f"/api/samples/{sid}/annotations/batch", json={
            "annotation_set_id": "set_a",
            "upsert": [{
                "type": "rect", "label": "cat", "coords": [20, 20, 110, 110],
                "producer": "manual", "source_node_id": "m1",
            }],
            "delete": [a["ann_id"] for a in anns("set_a")],
        })
        check("批量同步按标注集替换且不影响其他集合",
              rr.status_code == 200
              and len(rr.json()) == 1
              and rr.json()[0].get("source_node_id") == "m1"
              and len(anns("set_b")) == 1
              and len(anns("set_c")) == 1,
              rr.text)
        # 清理 set_a 为单条便于后续导出统计
        for a in anns("set_a"):
            if a["label"] != "cat":
                client.delete(f"/api/annotations/{a['ann_id']}")
        client.delete(f"/api/samples/{sid}/annotations/clear", params={
            "annotation_set_id": "set_b",
        })
        client.post(f"/api/samples/{sid}/annotations", json={
            "label": "dog", "coords": [120, 30, 220, 150], "ann_type": "rect",
            "producer": "manual", "annotation_set_id": "set_b", "source_node_id": "m2",
        })
        check("清空指定标注集不影响其他集合并可重建",
              len(anns("set_a")) == 1
              and len(anns("set_b")) == 1
              and len(anns("set_c")) == 1,
              f"{anns('set_a')} / {anns('set_b')} / {anns('set_c')}")

        # 标注集 API
        sets = client.get(f"/api/projects/{pid}/annotation-sets").json()
        by_set = {s["id"]: s for s in sets}
        check("标注集列表返回节点数与标注统计",
              {"set_a", "set_b", "set_c"} <= set(by_set)
              and by_set["set_a"]["node_count"] == 1
              and by_set["set_a"]["annotation_count"] == 1
              and by_set["set_b"]["annotation_count"] == 1
              and by_set["set_a"]["orphan"] is False,
              str(sets))
        rr = client.post(f"/api/projects/{pid}/annotation-sets", json={
            "name": "临时集", "labels": ["cat"],
        })
        tmp_set = rr.json() if rr.status_code == 201 else {}
        check("创建标注集 201",
              rr.status_code == 201 and tmp_set.get("orphan") is True, rr.text)
        rr = client.put(
            f"/api/projects/{pid}/annotation-sets/{tmp_set.get('id')}",
            json={"name": "改名集", "labels": ["cat", "dog"]},
        )
        check("更新标注集名称与标签子集",
              rr.status_code == 200 and rr.json().get("name") == "改名集"
              and rr.json().get("labels") == ["cat", "dog"], rr.text)
        rr = client.delete(f"/api/projects/{pid}/annotation-sets/{tmp_set.get('id')}")
        check("删除未使用的标注集成功", rr.status_code == 200, rr.text)
        rr = client.delete(f"/api/projects/{pid}/annotation-sets/set_a")
        check("仍被节点使用的标注集不可删除", rr.status_code == 400, rr.text)

        # 预处理链缓存（按 chain_hash）
        rr = client.post("/api/preprocess/node", json={
            "project_id": pid, "node_id": "m1", "sample_ids": [sid], "use_cache": True,
        })
        pre = rr.json()
        r0 = (pre.get("results") or [{}])[0]
        check("节点上游预处理链生成派生图",
              rr.status_code == 200
              and pre.get("ops") == ["preprocess_resize", "preprocess_gray"]
              and r0.get("width") == 160 and r0.get("height") == 120
              and os.path.isfile(r0.get("derived_path", ""))
              and "chains" in str(r0.get("derived_path", ""))
              and bool(pre.get("chain_hash")),
              str(pre))
        rr = client.post("/api/preprocess/node", json={
            "project_id": pid, "node_id": "m2", "sample_ids": [sid], "use_cache": True,
        })
        pre2 = rr.json()
        r2 = (pre2.get("results") or [{}])[0]
        check("同链不同节点命中同一缓存",
              pre2.get("chain_hash") == pre.get("chain_hash")
              and r2.get("cached") is True
              and r2.get("derived_path") == r0.get("derived_path"),
              f"{pre2.get('chain_hash')} / {r2}")

        # 修改预处理链参数后生成新缓存
        nodes2 = json.loads(json.dumps(nodes))
        for n in nodes2:
            if n["id"] == "p1":
                n["params"] = {"width": 80, "height": 60, "keep_ratio": False}
        client.put(f"/api/projects/{pid}/pipeline", json={
            "schema_version": 3, "nodes": nodes2, "links": links,
        })
        rr = client.post("/api/preprocess/node", json={
            "project_id": pid, "node_id": "m1", "sample_ids": [sid], "use_cache": True,
        })
        pre3 = rr.json()
        r3 = (pre3.get("results") or [{}])[0]
        check("预处理链参数变更生成独立缓存",
              pre3.get("chain_hash") != pre.get("chain_hash")
              and r3.get("cached") is False
              and r3.get("width") == 80 and r3.get("height") == 60
              and r3.get("derived_path") != r0.get("derived_path"),
              str(pre3))
        meta = client.get(f"/api/samples/{sid}").json().get("meta") or {}
        check("样本 meta 按 chain_hash 保留多份缓存",
              isinstance(meta.get("derived"), dict)
              and pre.get("chain_hash") in meta["derived"]
              and pre3.get("chain_hash") in meta["derived"],
              str(meta.get("derived")))
        # 恢复原参数
        client.put(f"/api/projects/{pid}/pipeline", json=pipeline)
        client.post("/api/preprocess/node", json={
            "project_id": pid, "node_id": "m1", "sample_ids": [sid], "use_cache": True,
        })

        # 导出：按来源分别导出与合并导出
        rr = client.get(f"/api/export/preview/{pid}", params={
            "format": "yolo_det", "node_id": "e1", "image_source": "preprocessed",
            "merge_sources": False,
        })
        st_sep = rr.json()
        check("预览解析导出节点上游三个标注集",
              rr.status_code == 200
              and len(st_sep.get("sources") or []) == 3
              and {s["annotation_set_id"] for s in st_sep.get("sources", [])}
              == {"set_a", "set_b", "set_c"}
              and st_sep.get("preprocess_chain") == ["preprocess_resize", "preprocess_gray"],
              str(st_sep))
        rr = client.get(f"/api/export/preview/{pid}", params={
            "format": "yolo_det", "node_id": "e1", "image_source": "original",
            "merge_sources": True,
        })
        st_merge = rr.json()
        check("合并预览统计上游来源",
              rr.status_code == 200 and st_merge.get("merge_sources") is True
              and len(st_merge.get("sources") or []) == 3
              and st_merge.get("boxes") == 2
              and st_merge.get("images") == 2,
              str(st_merge))

        sep_root = os.path.join(tmp, "export_sep")
        rr = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": sep_root, "format": "yolo_det",
            "node_id": "e1", "merge_sources": False,
            "image_source": "preprocessed", "val_ratio": 0.0, "test_ratio": 0.0,
        })
        sep = rr.json()
        exports = sep.get("exports") or []
        by_src = {e.get("source_set_ids", [""])[0]: e for e in exports}
        check("多来源分别导出到各自来源目录",
              rr.status_code == 200
              and len(exports) == 3
              and by_src.get("set_a", {}).get("exported_images") == 1
              and by_src.get("set_a", {}).get("total_boxes") == 1
              and by_src.get("set_b", {}).get("total_boxes") == 1
              and by_src.get("set_c", {}).get("total_boxes") == 0
              and os.path.normpath(by_src["set_a"]["output_dir"])
              == os.path.normpath(os.path.join(sep_root, "yolo_det", "set_a"))
              and os.path.isfile(os.path.join(sep_root, "yolo_det", "set_b",
                                              "manifest.json")),
              str(sep))
        merged_root = os.path.join(tmp, "export_merge")
        rr = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": merged_root, "format": "yolo_det",
            "node_id": "e1", "merge_sources": True,
            "image_source": "original", "val_ratio": 0.0, "test_ratio": 0.0,
        })
        merged = rr.json()
        mdir = merged.get("output_dir", "")
        mmanifest = {}
        if mdir and os.path.isfile(os.path.join(mdir, "manifest.json")):
            mmanifest = json.load(open(os.path.join(mdir, "manifest.json"), encoding="utf-8"))
        check("合并上游来源导出单个数据集",
              rr.status_code == 200
              and os.path.normpath(mdir) == os.path.normpath(os.path.join(merged_root, "yolo_det"))
              and merged.get("exported_images") == 1
              and merged.get("total_boxes") == 2
              and set(merged.get("classes") or []) == {"cat", "dog"}
              and mmanifest.get("merge_sources") is True
              and set(mmanifest.get("source_set_ids") or []) == {"set_a", "set_b", "set_c"},
              str(merged))

        # 不同预处理链合并导出应拒绝
        nodes_diff = json.loads(json.dumps(nodes))
        nodes_diff.append({
            "id": "p3", "tool_id": "preprocess_brightness",
            "params": {"factor": 1.5}, "level": 2, "order": 1,
        })
        links_diff = [l for l in links if not (l["from"] == "p2" and l["to"] == "m2")]
        links_diff += [{"from": "n1", "to": "p3"}, {"from": "p3", "to": "m2"}]
        rr = client.put(f"/api/projects/{pid}/pipeline", json={
            "schema_version": 3, "nodes": nodes_diff, "links": links_diff,
        })
        check("不同预处理链的流程连接合法", rr.status_code == 200, rr.text)
        rr = client.get(f"/api/export/preview/{pid}", params={
            "format": "yolo_det", "node_id": "e1", "image_source": "preprocessed",
            "merge_sources": True,
        })
        check("不同预处理链合并预览被拒绝",
              rr.status_code == 400 and "预处理链" in rr.text, rr.text)
        rr = client.post("/api/export/dataset", json={
            "project_id": pid, "output_dir": os.path.join(tmp, "export_bad"),
            "format": "yolo_det", "node_id": "e1", "merge_sources": True,
            "image_source": "preprocessed",
        })
        check("不同预处理链合并导出被拒绝",
              rr.status_code == 400 and "预处理链" in rr.text, rr.text)
        client.put(f"/api/projects/{pid}/pipeline", json=pipeline)

        # 前端：流程视图/会话按标注集工作
        from PyQt6.QtWidgets import QApplication
        import frontend.tools_registry as tools_reg
        from frontend.api_client import ApiClient, set_api_client
        from frontend.session import RuntimeSession
        from frontend.ui.common.tool_flow_view import ToolFlowView
        from frontend.ui.tools.merge_page import MergePage  # noqa: F401

        tools_reg._load_defaults()
        app = QApplication.instance() or QApplication([])
        api = ApiClient(BASE)
        set_api_client(api)
        view = ToolFlowView()
        view.set_pipeline(saved)
        p_out = view.pipeline()
        check("前端流程视图保持 schema v3 与标注集参数",
              p_out.get("schema_version") == 3
              and "branches" not in p_out
              and any(n["params"].get("annotation_set_id") == "set_a"
                      for n in p_out["nodes"])
              and len(p_out.get("links") or []) == 9,
              str(p_out))
        new_id = view.add_tool_to_flow("ocr_label", emit=False)
        new_set = view.node_params(new_id).get("annotation_set_id", "")
        check("前端新增标注节点生成独立标注集",
              str(new_set).startswith("set_") and new_set != "set_c", new_set)

        session = RuntimeSession()
        session.api = api
        session.sync_queue._api = api
        session.bind_project(pid, annotation_sets=[
            {"id": "set_a", "name": "人工A", "labels": []},
            {"id": "set_b", "name": "人工B", "labels": []},
            {"id": "set_c", "name": "OCR", "labels": []},
        ], active_annotation_set_id="set_a")
        app.processEvents()
        cur_a = session.current()
        session.ensure_sample_loaded(cur_a)
        check("前端会话按活动标注集加载标注",
              cur_a is not None
              and [a.label for a in cur_a.annotations] == ["cat"]
              and session.has_manual(cur_a) is True,
              str([a.label for a in cur_a.annotations] if cur_a else None))
        session.set_active_annotation_set("set_b")
        app.processEvents()
        cur_b = session.current()
        session.ensure_sample_loaded(cur_b)
        check("切换活动标注集重新加载对应标注",
              cur_b is not None
              and [a.label for a in cur_b.annotations] == ["dog"],
              str([a.label for a in cur_b.annotations] if cur_b else None))
        session.active_node_id = "m2"
        new_ann = session.add_manual(cur_b, "dog", (5, 5, 60, 60))
        session.flush_pending()
        api_b = client.get(f"/api/samples/{sid}/annotations",
                           params={"annotation_set_id": "set_b"}).json()
        check("前端新增标注携带标注集与来源节点",
              new_ann.annotation_set_id == "set_b"
              and new_ann.source_node_id == "m2"
              and any(a["ann_id"] == new_ann.ann_id
                      and a["annotation_set_id"] == "set_b"
                      and a["source_node_id"] == "m2" for a in api_b),
              str(api_b))
        session.reset()
        view.deleteLater()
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
