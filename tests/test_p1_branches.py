"""P1-7 多分支与多标注集测试：分支隔离、预处理链缓存、标注复用、分支导出、前端切换。

运行方式（项目根目录）：
    python tests\\test_p1_branches.py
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
PORT = 8201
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


def _make_image(path: str, color: str = "red") -> None:
    Image.new("RGB", (640, 480), color).save(path)


def _branch_counts(client: httpx.Client, sid: int, branch: str) -> list:
    rr = client.get(f"/api/samples/{sid}/annotations", params={"branch_id": branch})
    return rr.json() if rr.status_code == 200 else []


def test_backend(client: httpx.Client, tmp: str, created: list) -> None:
    def create_project(name: str) -> int:
        rr = client.post("/api/projects", json={
            "name": name, "root_dir": os.path.join(tmp, f"{name}_dir"),
        })
        assert rr.status_code == 201, rr.text
        pid = rr.json()["id"]
        created.append(pid)
        return pid

    pid = create_project("p1_branches_main")
    img_dir = os.path.join(tmp, "branch_imgs")
    os.makedirs(img_dir, exist_ok=True)
    _make_image(os.path.join(img_dir, "a.png"))

    pipeline = {
        "schema_version": 2,
        "branches": [
            {"id": "default", "name": "默认分支", "labels": []},
            {"id": "aug", "name": "增强分支", "labels": ["cat", "dog"]},
        ],
        "nodes": [
            {"id": "n1", "tool_id": "image_loader", "params": {}, "level": 0, "order": 0},
            {"id": "n2", "tool_id": "preprocess_resize",
             "params": {"width": 320, "height": 240, "keep_ratio": False},
             "level": 1, "order": 0, "branch_id": "default"},
            {"id": "n3", "tool_id": "manual_label", "params": {"label": "cat"},
             "level": 2, "order": 0, "branch_id": "default"},
            {"id": "n4", "tool_id": "preprocess_resize",
             "params": {"width": 160, "height": 120, "keep_ratio": False},
             "level": 1, "order": 0, "branch_id": "aug"},
            {"id": "n5", "tool_id": "preprocess_gray", "params": {},
             "level": 2, "order": 0, "branch_id": "aug"},
            {"id": "n6", "tool_id": "manual_label", "params": {"label": "dog"},
             "level": 3, "order": 0, "branch_id": "aug"},
            {"id": "n7", "tool_id": "export_dataset",
             "params": {"format": "yolo_det"}, "level": 4, "order": 0, "branch_id": "aug"},
        ],
    }
    rr = client.put(f"/api/projects/{pid}/pipeline", json=pipeline)
    check("分支流程保存 200", rr.status_code == 200, rr.text)
    saved = rr.json()
    check("流程规范化保留分支与节点归属",
          len(saved.get("branches", [])) == 2
          and {n["id"]: n.get("branch_id") for n in saved.get("nodes", [])}
          == {"n1": "default", "n2": "default", "n3": "default",
              "n4": "aug", "n5": "aug", "n6": "aug", "n7": "aug"},
          str(saved))

    rr = client.post(f"/api/projects/{pid}/samples/scan",
                     params={"folder": img_dir, "recursive": True})
    sid = rr.json()[0]["id"]

    # 分支标注隔离
    r1 = client.post(f"/api/samples/{sid}/annotations", json={
        "label": "cat", "coords": [10, 20, 110, 120], "ann_type": "rect",
        "producer": "manual", "branch_id": "default",
    })
    r2 = client.post(f"/api/samples/{sid}/annotations", json={
        "label": "dog", "coords": [20, 30, 220, 180], "ann_type": "rect",
        "producer": "manual", "branch_id": "aug",
    })
    check("两分支各创建标注成功",
          r1.status_code == 201 and r2.status_code == 201
          and r1.json().get("branch_id") == "default"
          and r2.json().get("branch_id") == "aug"
          and r2.json().get("annotation_set_id") == "aug",
          f"{r1.text} / {r2.text}")
    ann_default = r1.json()["ann_id"]
    check("默认分支只包含默认标注",
          [a["label"] for a in _branch_counts(client, sid, "default")] == ["cat"])
    check("增强分支只包含增强标注",
          [a["label"] for a in _branch_counts(client, sid, "aug")] == ["dog"])
    all_anns = client.get(f"/api/samples/{sid}/annotations", params={"branch_id": "*"}).json()
    check("通配分支查询返回全部标注", len(all_anns) == 2, str(all_anns))

    default_samples = client.get(f"/api/projects/{pid}/samples",
                                 params={"branch_id": "default"}).json()
    aug_samples = client.get(f"/api/projects/{pid}/samples",
                             params={"branch_id": "aug"}).json()
    check("样本轻量列表按分支统计标注数",
          default_samples[0]["annotation_count"] == 1
          and aug_samples[0]["annotation_count"] == 1,
          f"{default_samples} / {aug_samples}")
    detail_default = client.post("/api/samples/details", json={
        "ids": [sid], "branch_id": "default",
    }).json()[0]
    detail_aug = client.post("/api/samples/details", json={
        "ids": [sid], "branch_id": "aug",
    }).json()[0]
    check("批量详情按分支过滤标注",
          [a["label"] for a in detail_default["annotations"]] == ["cat"]
          and [a["label"] for a in detail_aug["annotations"]] == ["dog"])

    stats_default = client.get(f"/api/projects/{pid}/label-stats",
                               params={"branch_id": "default"}).json()
    stats_aug = client.get(f"/api/projects/{pid}/label-stats",
                           params={"branch_id": "aug"}).json()
    check("标签统计按分支隔离",
          stats_default.get("cat") == 1 and stats_default.get("dog") is None
          and stats_aug.get("dog") == 1 and stats_aug.get("cat") is None,
          f"{stats_default} / {stats_aug}")
    labels_aug = client.get(f"/api/projects/{pid}/labels",
                            params={"branch_id": "aug"}).json()
    check("分支标签体系独立返回", labels_aug == ["cat", "dog"], str(labels_aug))

    # 批量同步按分支作用域（用增强分支删除默认标注应不生效）
    rr = client.post(f"/api/samples/{sid}/annotations/batch", json={
        "branch_id": "aug",
        "upsert": [],
        "delete": [ann_default],
    })
    check("批量删除按分支隔离（跨分支不误删）",
          rr.status_code == 200 and len(_branch_counts(client, sid, "default")) == 1)
    batch_aug = client.post(f"/api/samples/{sid}/annotations/batch", json={
        "branch_id": "aug",
        "upsert": [{
            "ann_id": "aug-batch-1", "type": "poly", "label": "cat",
            "coords": [[30, 30], [100, 30], [100, 90], [30, 90]],
            "producer": "manual", "branch_id": "aug",
        }],
        "delete": [],
    })
    check("批量同步写入指定分支",
          batch_aug.status_code == 200
          and any(a["ann_id"] == "aug-batch-1" for a in batch_aug.json())
          and all(a["branch_id"] == "aug" for a in batch_aug.json()),
          batch_aug.text)
    client.delete("/api/annotations/aug-batch-1")

    # 分支预处理链与缓存
    rr = client.post("/api/preprocess/branch", json={
        "project_id": pid, "branch_id": "default", "sample_ids": [sid],
    })
    pre_default = rr.json()
    r_def = (pre_default.get("results") or [{}])[0]
    check("默认分支预处理链生成派生图",
          rr.status_code == 200 and pre_default.get("ops") == ["preprocess_resize"]
          and r_def.get("width") == 320 and r_def.get("height") == 240
          and r_def.get("cached") is False and os.path.isfile(r_def.get("derived_path", "")),
          str(pre_default))
    rr2 = client.post("/api/preprocess/branch", json={
        "project_id": pid, "branch_id": "default", "sample_ids": [sid],
    })
    r_def2 = rr2.json()["results"][0]
    check("同链再次生成命中缓存",
          r_def2.get("cached") is True
          and r_def2.get("derived_path") == r_def.get("derived_path")
          and r_def2.get("chain_hash") == r_def.get("chain_hash"),
          str(r_def2))

    rr = client.post("/api/preprocess/branch", json={
        "project_id": pid, "branch_id": "aug", "sample_ids": [sid],
    })
    pre_aug = rr.json()
    r_aug = pre_aug["results"][0]
    check("增强分支独立预处理链（缩放+灰度）",
          pre_aug.get("ops") == ["preprocess_resize", "preprocess_gray"]
          and r_aug.get("width") == 160 and r_aug.get("height") == 120
          and len(r_aug.get("steps") or []) == 2
          and r_aug.get("derived_path") != r_def.get("derived_path"),
          str(pre_aug))
    with Image.open(r_aug["derived_path"]) as im:
        check("增强分支派生图尺寸为 160x120", im.size == (160, 120), str(im.size))

    # 修改默认分支预处理参数 → 链哈希变化重新生成
    pipeline_v2 = json.loads(json.dumps(pipeline))
    for node in pipeline_v2["nodes"]:
        if node["id"] == "n2":
            node["params"] = {"width": 640, "height": 480, "keep_ratio": False}
    client.put(f"/api/projects/{pid}/pipeline", json=pipeline_v2)
    rr3 = client.post("/api/preprocess/branch", json={
        "project_id": pid, "branch_id": "default", "sample_ids": [sid],
    })
    r_def3 = rr3.json()["results"][0]
    check("预处理链参数变化触发重新生成",
          r_def3.get("cached") is False
          and r_def3.get("chain_hash") != r_def.get("chain_hash")
          and r_def3.get("width") == 640 and r_def3.get("height") == 480,
          str(r_def3))
    client.put(f"/api/projects/{pid}/pipeline", json=pipeline)

    # 分支管理与标注复用
    rr = client.post(f"/api/projects/{pid}/branches", json={
        "name": "复用分支", "labels": ["cat"],
    })
    check("创建分支 201", rr.status_code == 201, rr.text)
    branch2 = rr.json()["id"]
    rr = client.post(f"/api/projects/{pid}/branches/{branch2}/copy-annotations", json={
        "source_branch_id": "default", "include_auto": False,
    })
    copy_res = rr.json()
    check("从默认分支复制人工标注到新分支",
          rr.status_code == 200 and copy_res.get("copied") == 1, str(copy_res))
    b2_anns = _branch_counts(client, sid, branch2)
    check("复制标注归属目标分支且 ann_id 独立",
          len(b2_anns) == 1 and b2_anns[0]["label"] == "cat"
          and b2_anns[0]["branch_id"] == branch2
          and b2_anns[0]["ann_id"] != ann_default
          and b2_anns[0]["coords"] == [10, 20, 110, 120]
          and b2_anns[0]["meta"].get("copied_from_branch") == "default",
          str(b2_anns))
    check("复制标注不影响源分支",
          len(_branch_counts(client, sid, "default")) == 1)
    rr = client.post(f"/api/projects/{pid}/branches/{branch2}/copy-annotations", json={
        "source_branch_id": "default",
    })
    check("重复复制自动跳过已存在样本",
          rr.json().get("copied") == 0 and rr.json().get("skipped_samples") == 1,
          rr.text)
    rr = client.post(f"/api/projects/{pid}/branches/{branch2}/copy-annotations", json={
        "source_branch_id": "default", "overwrite": True,
    })
    check("覆盖复制不产生重复标注",
          rr.json().get("copied") == 1
          and len(_branch_counts(client, sid, branch2)) == 1,
          rr.text)

    branches_info = client.get(f"/api/projects/{pid}/branches").json().get("branches", [])
    by_bid = {b["id"]: b for b in branches_info}
    check("分支列表返回节点与标注统计",
          by_bid.get("aug", {}).get("node_count") == 4
          and by_bid.get("aug", {}).get("annotation_count") == 1
          and by_bid.get(branch2, {}).get("labels") == ["cat"],
          str(branches_info))
    rr = client.put(f"/api/projects/{pid}/branches/{branch2}", json={
        "name": "复用副本", "labels": ["cat", "bird"],
    })
    check("重命名分支与更新标签体系",
          rr.status_code == 200 and rr.json().get("name") == "复用副本"
          and rr.json().get("labels") == ["cat", "bird"], rr.text)

    # 多分支导出：默认分支（原图）与增强分支（预处理图）互不污染
    export_root = os.path.join(tmp, "branch_exports")
    rr = client.post("/api/export/dataset", json={
        "project_id": pid, "output_dir": export_root,
        "format": "yolo_det", "branch_id": "default",
        "image_source": "original", "val_ratio": 0.0, "test_ratio": 0.0,
    })
    exp_default = rr.json()
    check("多分支导出默认分支使用分支子目录",
          rr.status_code == 200
          and os.path.normpath(exp_default["output_dir"])
          == os.path.normpath(os.path.join(export_root, "yolo_det", "default"))
          and exp_default.get("exported_images") == 1
          and exp_default.get("total_boxes") == 1
          and exp_default.get("branch_id") == "default",
          str(exp_default))
    manifest_path = os.path.join(exp_default["output_dir"], "manifest.json")
    manifest = json.load(open(manifest_path, encoding="utf-8")) if os.path.isfile(manifest_path) else {}
    check("分支导出 manifest 记录 branch_id 与多分支标记",
          manifest.get("branch_id") == "default" and manifest.get("multi_branch") is True,
          str(manifest))
    lbl_train = os.path.join(exp_default["output_dir"], "labels", "train")
    lbl_lines = []
    if os.path.isdir(lbl_train):
        for fn in os.listdir(lbl_train):
            lbl_lines.extend(open(os.path.join(lbl_train, fn), encoding="utf-8").read().splitlines())
    check("默认分支导出只包含默认分支标注",
          len(lbl_lines) == 1 and len(lbl_lines[0].split()) == 5, str(lbl_lines))

    rr = client.post("/api/export/dataset", json={
        "project_id": pid, "output_dir": export_root,
        "format": "yolo_det", "branch_id": "aug",
        "image_source": "preprocessed", "val_ratio": 0.0, "test_ratio": 0.0,
    })
    exp_aug = rr.json()
    check("增强分支导出到独立分支目录且使用预处理图",
          rr.status_code == 200
          and os.path.normpath(exp_aug["output_dir"])
          == os.path.normpath(os.path.join(export_root, "yolo_det", "aug"))
          and exp_aug.get("image_source") == "preprocessed"
          and exp_aug.get("exported_images") == 1
          and exp_aug.get("total_boxes") == 1,
          str(exp_aug))
    img_train = os.path.join(exp_aug["output_dir"], "images", "train")
    imgs = os.listdir(img_train) if os.path.isdir(img_train) else []
    if imgs:
        with Image.open(os.path.join(img_train, imgs[0])) as im:
            check("增强分支导出图片为 160x120 预处理结果", im.size == (160, 120), str(im.size))
    else:
        check("增强分支导出图片为 160x120 预处理结果", False, "no image")
    lbl_aug_dir = os.path.join(exp_aug["output_dir"], "labels", "train")
    aug_lines = []
    if os.path.isdir(lbl_aug_dir):
        for fn in os.listdir(lbl_aug_dir):
            aug_lines.extend(open(os.path.join(lbl_aug_dir, fn), encoding="utf-8").read().splitlines())
    # 原图矩形 [20,30,220,180] 缩放 0.25 → 处理后 [5,7.5,55,45] on 160x120
    vals = [float(v) for v in aug_lines[0].split()[1:]] if aug_lines else []
    ok_coords = (
        len(vals) == 4
        and abs(vals[0] - (30.0 / 160.0)) < 1e-3
        and abs(vals[1] - (26.25 / 120.0)) < 1e-3
        and abs(vals[2] - (50.0 / 160.0)) < 1e-3
        and abs(vals[3] - (37.5 / 120.0)) < 1e-3
    )
    check("增强分支导出坐标按分支预处理链映射", ok_coords, str(aug_lines))

    # 合并分支勾选：预览与导出汇总全部分支标注到单个数据集
    rr = client.get(f"/api/export/preview/{pid}", params={
        "format": "yolo_det", "branch_id": "default",
        "image_source": "original", "merge_branches": True,
    })
    st_merge = rr.json()
    check("合并分支预览汇总全部分支标注",
          rr.status_code == 200
          and st_merge.get("merge_branches") is True
          and st_merge.get("branch_id") == "merged"
          and st_merge.get("images") == 1
          and st_merge.get("boxes") == 3,
          str(st_merge))
    rr = client.post("/api/export/dataset", json={
        "project_id": pid, "output_dir": export_root,
        "format": "yolo_det", "branch_id": "default",
        "merge_branches": True,
        "image_source": "original", "val_ratio": 0.0, "test_ratio": 0.0,
    })
    exp_merge = rr.json()
    merge_dir = os.path.join(export_root, "yolo_det")
    merge_lbl_dir = os.path.join(merge_dir, "labels", "train")
    merge_lines = []
    if os.path.isdir(merge_lbl_dir):
        for fn in os.listdir(merge_lbl_dir):
            merge_lines.extend(
                open(os.path.join(merge_lbl_dir, fn), encoding="utf-8").read().splitlines()
            )
    check("勾选合并分支后导出到单个数据集目录",
          rr.status_code == 200
          and os.path.normpath(exp_merge["output_dir"]) == os.path.normpath(merge_dir)
          and exp_merge.get("branch_id") == "merged"
          and exp_merge.get("merge_branches") is True
          and exp_merge.get("exported_images") == 1
          and exp_merge.get("total_boxes") == 3
          and len(merge_lines) == 3,
          f"{exp_merge} / {merge_lines}")
    merge_manifest_path = os.path.join(merge_dir, "manifest.json")
    merge_manifest = (
        json.load(open(merge_manifest_path, encoding="utf-8"))
        if os.path.isfile(merge_manifest_path) else {}
    )
    check("合并导出 manifest 记录合并标记",
          merge_manifest.get("branch_id") == "merged"
          and merge_manifest.get("merge_branches") is True
          and merge_manifest.get("multi_branch") is False,
          str(merge_manifest))

    # 推理分支隔离 + 预处理图推理坐标回映射
    rr = client.post("/api/detection/run", json={
        "tool_id": "model_infer", "node_id": "detnode",
        "task": "detect", "model": "yolov8n", "conf": 0.0,
        "sample_ids": [sid], "branch_id": "aug", "image_source": "preprocessed",
    })
    det_aug = rr.json()
    check("增强分支推理成功返回结果",
          rr.status_code == 200 and det_aug and det_aug[0].get("count", 0) > 0,
          rr.text)
    aug_auto = [a for a in _branch_counts(client, sid, "aug")
                if a["producer"].startswith("auto:model_infer:detnode:")]
    check("推理结果写入指定分支",
          len(aug_auto) == det_aug[0]["count"]
          and all(a["branch_id"] == "aug" for a in aug_auto),
          str(len(aug_auto)))
    coords_ok = True
    for a in aug_auto:
        cs = a["coords"]
        if a["type"] == "rect":
            if len(cs) != 4 or not all(
                -0.01 <= float(v) <= (640.01 if i % 2 == 0 else 480.01)
                for i, v in enumerate(cs)
            ):
                coords_ok = False
                break
            continue
        for v in cs:
            if not (isinstance(v, (list, tuple)) and len(v) == 2):
                coords_ok = False
                break
            if not (-0.01 <= float(v[0]) <= 640.01 and -0.01 <= float(v[1]) <= 480.01):
                coords_ok = False
                break
    check("预处理图推理结果坐标映射回原图范围", coords_ok, str(aug_auto[:1]))
    check("增强分支推理不污染默认分支 auto 标注",
          not [a for a in _branch_counts(client, sid, "default")
               if a["producer"].startswith("auto:model_infer:detnode:")])

    rr = client.post("/api/detection/run", json={
        "tool_id": "model_infer", "node_id": "detnode",
        "task": "detect", "model": "yolov8n", "conf": 0.0,
        "sample_ids": [sid], "branch_id": "default",
    })
    check("默认分支推理成功", rr.status_code == 200 and rr.json()[0].get("count", 0) > 0)
    rr = client.post("/api/detection/clear", params={
        "sample_id": sid, "producer": "auto:model_infer:detnode:",
        "branch_id": "aug",
    })
    check("清除推理结果只清指定分支",
          rr.json().get("cleared", 0) > 0
          and not [a for a in _branch_counts(client, sid, "aug")
                   if a["producer"].startswith("auto:model_infer:detnode:")]
          and bool([a for a in _branch_counts(client, sid, "default")
                    if a["producer"].startswith("auto:model_infer:detnode:")]),
          rr.text)

    # 单分支项目导出保持旧目录结构
    pid_single = create_project("p1_branches_single")
    single_pipeline = {
        "nodes": [
            {"id": "n1", "tool_id": "image_loader", "params": {}, "level": 0},
            {"id": "n2", "tool_id": "manual_label", "params": {}, "level": 1},
        ],
    }
    client.put(f"/api/projects/{pid_single}/pipeline", json=single_pipeline)
    rr = client.post(f"/api/projects/{pid_single}/samples/scan",
                     params={"folder": img_dir, "recursive": True})
    sid_single = rr.json()[0]["id"]
    client.post(f"/api/samples/{sid_single}/annotations", json={
        "label": "object", "coords": [10, 10, 200, 200], "ann_type": "rect",
        "producer": "manual",
    })
    rr = client.post("/api/export/dataset", json={
        "project_id": pid_single, "output_dir": os.path.join(tmp, "single_export"),
        "format": "yolo_det", "val_ratio": 0.0, "test_ratio": 0.0,
    })
    exp_single = rr.json()
    check("单分支项目导出兼容旧结构（无分支子目录）",
          rr.status_code == 200
          and os.path.normpath(exp_single["output_dir"])
          == os.path.normpath(os.path.join(tmp, "single_export", "yolo_det"))
          and exp_single.get("exported_images") == 1,
          str(exp_single))

    # 删除分支：清除该分支标注且默认分支不可删
    rr = client.delete(f"/api/projects/{pid}/branches/{branch2}")
    check("删除分支清除其标注并保留其他分支",
          rr.status_code == 200 and rr.json().get("removed_annotations") == 1
          and len(_branch_counts(client, sid, branch2)) == 0
          and len(_branch_counts(client, sid, "default")) >= 1,
          rr.text)
    rr = client.delete(f"/api/projects/{pid}/branches/default")
    check("默认分支不可删除", rr.status_code == 400, rr.text)

    # 前端会话：分支切换与按分支加载/同步
    from frontend.api_client import ApiClient
    from frontend.session import RuntimeSession

    api = ApiClient(BASE)
    pid_ui = create_project("p1_branches_ui")
    api.update_pipeline(pid_ui, pipeline)
    api.scan_folder(pid_ui, img_dir, recursive=True)
    session = RuntimeSession()
    session.api = api
    session.sync_queue._api = api
    branches = [
        {"id": "default", "name": "默认分支", "labels": []},
        {"id": "aug", "name": "增强分支", "labels": ["cat", "dog"]},
    ]
    session.bind_project(pid_ui, branches=branches, active_branch="default")
    check("会话绑定分支与默认激活分支",
          len(session.branches) == 2 and session.active_branch == "default"
          and session.branch_name() == "默认分支")
    check("会话加载轻量样本", len(session.samples) == 1)
    cur = session.current()
    check("默认分支初始无标注", cur is not None and len(cur.annotations) == 0)
    session.add_manual(cur, "cat", (10, 10, 100, 100))
    session.flush_pending()
    check("默认分支标注已同步",
          len(_branch_counts(client, session.samples[0].db_id, "default")) == 1)

    changed = session.switch_branch("aug")
    check("切换分支成功且名称正确",
          changed is True and session.active_branch == "aug"
          and session.branch_name() == "增强分支")
    cur_aug = session.current()
    check("增强分支初始不显示默认分支标注",
          cur_aug is not None and len(cur_aug.annotations) == 0)
    session.add_manual(cur_aug, "dog", (20, 20, 80, 80))
    session.flush_pending()
    ui_sid = session.samples[0].db_id
    aug_labels = [a["label"] for a in _branch_counts(client, ui_sid, "aug")]
    default_labels = [a["label"] for a in _branch_counts(client, ui_sid, "default")]
    check("前端分支标注同步互不污染",
          aug_labels == ["dog"] and default_labels == ["cat"],
          f"{aug_labels} / {default_labels}")
    check("同步标注携带 branch_id",
          session.sync_queue._api is api
          and all(a["branch_id"] == "aug" for a in _branch_counts(client, ui_sid, "aug")))

    session.switch_branch("default")
    cur_back = session.current()
    session.ensure_sample_loaded(cur_back)
    check("切回默认分支恢复默认分支标注",
          [a.label for a in cur_back.annotations] == ["cat"],
          str([a.label for a in cur_back.annotations]))
    session.reset()

    # 前端流程视图分支切换与工具添加
    from PyQt6.QtWidgets import QApplication
    import frontend.tools_registry as tools_reg
    from frontend.ui.common.tool_flow_view import ToolFlowView

    tools_reg._load_defaults()
    app = QApplication.instance() or QApplication([])
    view = ToolFlowView()
    view.set_pipeline(pipeline)
    check("流程视图加载全部分支与当前分支节点",
          [b["id"] for b in view.branches()] == ["default", "aug"]
          and view.active_branch() == "default"
          and view.tool_ids() == ["image_loader", "preprocess_resize", "manual_label"],
          f"{view.branches()} / {view.tool_ids()}")
    view.set_active_branch("aug", emit=False)
    check("流程视图切换到增强分支只显示该分支节点",
          view.active_branch() == "aug"
          and view.tool_ids() == ["preprocess_resize", "preprocess_gray",
                                  "manual_label", "export_dataset"],
          str(view.tool_ids()))
    new_branch = view.add_branch("新分支")
    check("流程视图新建分支生成唯一 id", bool(new_branch.get("id")), str(new_branch))
    view.set_active_branch(new_branch["id"], emit=False)
    new_node = view.add_tool_to_flow("manual_label", emit=False)
    p_out = view.pipeline()
    nodes_by_branch: dict = {}
    for n in p_out["nodes"]:
        nodes_by_branch.setdefault(n["branch_id"], []).append(n["tool_id"])
    check("流程导出保留各分支节点与新增分支节点",
          len(p_out.get("branches", [])) == 3
          and len(nodes_by_branch.get("default", [])) == 3
          and len(nodes_by_branch.get("aug", [])) == 4
          and nodes_by_branch.get(new_branch["id"]) == ["manual_label"]
          and bool(new_node),
          str(nodes_by_branch))
    check("流程视图分支删除保护默认分支",
          view.remove_branch("default") is False
          and view.remove_branch(new_branch["id"]) is True
          and len(view.branches()) == 2,
          str(view.branches()))

    # 前端叠加层：预处理图预览仿射变换与只读
    from frontend.schema import Annotation, Sample
    from frontend.ui.tools.view_common import build_overlays

    sample = Sample(path="x.png", db_id=1, annotations=[
        Annotation.new(label="cat", coords=[10, 20, 110, 120], ann_type="rect"),
    ], annotations_loaded=True)
    overlays = build_overlays(
        sample, affine=[0.5, 0.0, 0.0, 0.0, 0.5, 0.0], editable=False
    )
    ov = overlays[0] if overlays else None
    check("叠加层支持仿射映射到预处理图坐标",
          ov is not None
          and abs(ov.rect.x() - 5.0) < 1e-6 and abs(ov.rect.y() - 10.0) < 1e-6
          and abs(ov.rect.width() - 50.0) < 1e-6
          and abs(ov.rect.height() - 50.0) < 1e-6,
          str(ov.rect) if ov else "no overlay")
    check("预处理图预览叠加层强制只读", ov is not None and ov.locked is True)
    app.processEvents()


def main() -> int:
    server = subprocess.Popen(
        [sys.executable, "-m", "backend.main", "--host", HOST, "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = httpx.Client(base_url=BASE, timeout=30.0, trust_env=False)
    tmp = tempfile.mkdtemp(prefix="ailabeling_p1_branches_")
    created: list = []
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
        test_backend(client, tmp, created)
    finally:
        for pid in created:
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
