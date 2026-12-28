"""P0 前端会话测试：按需详情、撤销/重做、批量同步与失败回滚。

运行方式（项目根目录）：
    python tests\\test_p0_frontend.py
"""
from __future__ import annotations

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
ensure_environment("ui")

from PIL import Image
from PyQt6.QtCore import QCoreApplication, QEventLoop, QTimer

from frontend.api_client import ApiClient
from frontend.session import RuntimeSession

HOST = "127.0.0.1"
PORT = 8196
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


def wait_events(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def backend_anns(api: ApiClient, sample_id: int) -> list:
    return api.get_sample(sample_id).get("annotations", [])


def main() -> int:
    os.chdir(_ROOT)
    app = QCoreApplication.instance() or QCoreApplication([])
    server = subprocess.Popen(
        [sys.executable, "-m", "backend.main", "--host", HOST, "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    api = ApiClient(BASE)
    tmp_root = tempfile.mkdtemp(prefix="ailabeling_p0_ui_proj_")
    img_dir = tempfile.mkdtemp(prefix="ailabeling_p0_ui_img_")
    pid = None
    try:
        for _ in range(40):
            try:
                if api._get("/api/health").get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.25)
        else:
            print("backend not ready")
            return 1

        pid = api.create_project("p0_frontend_test")["id"]
        # 覆盖项目根目录为临时目录，避免残留
        api.update_project(pid, root_dir=tmp_root)
        for i, color in enumerate(("red", "green")):
            Image.new("RGB", (640, 480), color).save(
                os.path.join(img_dir, f"f{i}.png")
            )

        session = RuntimeSession()
        session.api = api
        session.sync_queue._api = api
        statuses: list = []
        errors: list = []
        reloads: list = []
        session.sig_save_status.connect(statuses.append)
        session.sig_sync_error.connect(errors.append)
        session.sig_reloaded.connect(lambda: reloads.append(1))

        session.bind_project(pid, source_folder=img_dir, root_dir=tmp_root)
        session.load_folder(img_dir)
        check("会话加载 2 个轻量样本", len(session.samples) == 2)
        check("首屏未加载标注详情",
              all(not sm.annotations_loaded and sm.annotation_count == 0
                  for sm in session.samples))
        check("初始无人工标注", all(not session.has_manual(sm) for sm in session.samples))

        cur = session.current()
        check("当前样本按需加载详情",
              cur is not None and cur.annotations_loaded and cur.db_id > 0)
        check("初始撤销栈为空", not session.can_undo(cur))

        # 1. 连续新增两条人工标注 → 防抖后自动批量同步
        ann1 = session.add_manual(cur, "cat", (10, 10, 100, 100))
        ann2 = session.add_manual_annotation(cur, "dog", [20, 20, 120, 120], "rect")
        check("本地即时新增 2 条", len(cur.annotations) == 2 and cur.status == "labeled")
        check("标签用量本地更新",
              session.label_usage("cat") == 1 and session.label_usage("dog") == 1)
        check("同步状态为保存中", "保存中…" in statuses, str(statuses))
        check("存在待同步增量", session.has_pending_sync())
        wait_events(500)
        saved = backend_anns(api, cur.db_id)
        check("防抖同步后后端 2 条", len(saved) == 2, str(saved))
        check("同步完成状态提示",
              any(s.startswith("已保存") for s in statuses), str(statuses))
        check("待同步队列清空", not session.has_pending_sync())
        server_ids = {a["ann_id"] for a in saved}
        check("幂等 ann_id 写入后端",
              {ann1.ann_id, ann2.ann_id} <= server_ids, str(server_ids))

        # 2. 删除后立即撤销：删除与 upsert 在队列中合并
        ok = session.delete_annotation(cur, ann2)
        check("删除人工标注", ok and len(cur.annotations) == 1)
        label = session.undo()
        check("撤销删除并恢复标注",
              label is not None and len(cur.annotations) == 2
              and any(a.ann_id == ann2.ann_id for a in cur.annotations), str(label))
        check("撤销后可重做", session.can_redo(cur))
        wait_events(500)
        saved = backend_anns(api, cur.db_id)
        check("合并同步后后端保留 2 条",
              len(saved) == 2 and ann2.ann_id in {a["ann_id"] for a in saved}, str(saved))

        # 3. 重做 → 同步删除；再撤销恢复
        label = session.redo()
        check("重做删除标注",
              label is not None and len(cur.annotations) == 1, str(label))
        wait_events(500)
        saved = backend_anns(api, cur.db_id)
        check("重做删除回写后端",
              len(saved) == 1 and saved[0]["ann_id"] == ann1.ann_id, str(saved))
        label = session.undo()
        check("再次撤销恢复 2 条", label is not None and len(cur.annotations) == 2)
        wait_events(500)
        check("再次撤销回写后端", len(backend_anns(api, cur.db_id)) == 2)

        # 3.1 编辑人工标注坐标（移动/缩放）→ 同步、撤销/重做
        target = next(a for a in cur.annotations if a.ann_id == ann1.ann_id)
        ok = session.update_annotation(cur, target, [15, 15, 105, 105])
        edited = next(a for a in cur.annotations if a.ann_id == ann1.ann_id)
        check("编辑标注坐标成功", ok and edited.coords == [15, 15, 105, 105], str(edited.coords))
        wait_events(500)
        saved = backend_anns(api, cur.db_id)
        saved_target = next((a for a in saved if a["ann_id"] == ann1.ann_id), None)
        check("编辑坐标同步后端",
              saved_target is not None and saved_target["coords"] == [15, 15, 105, 105],
              str(saved_target))
        label = session.undo()
        edited = next(a for a in cur.annotations if a.ann_id == ann1.ann_id)
        check("撤销编辑恢复原坐标",
              label is not None and edited.coords == [10, 10, 100, 100], str(edited.coords))
        label = session.redo()
        edited = next(a for a in cur.annotations if a.ann_id == ann1.ann_id)
        check("重做编辑恢复新坐标",
              label is not None and edited.coords == [15, 15, 105, 105], str(edited.coords))
        wait_events(500)

        # 4. 标签索引过滤走轻量列表接口
        indices = session.indices_with_label("cat")
        check("按标签筛选样本索引", indices == [0], str(indices))

        # 5. 按页按需加载详情
        other = session.samples[1]
        check("第二张样本初始未加载详情", not other.annotations_loaded)
        session.ensure_indices_loaded([1])
        check("按需加载后详情已就绪", other.annotations_loaded)

        # 6. 同步失败：回滚本地状态、提示错误并清理撤销栈
        original_batch = api.batch_annotations

        def failing_batch(*_args, **_kwargs):
            raise RuntimeError("mock sync failure")

        api.batch_annotations = failing_batch
        try:
            session.add_manual(cur, "bird", (30, 30, 80, 80))
            check("失败前本地有 3 条", len(cur.annotations) == 3)
            session.flush_pending()
        finally:
            api.batch_annotations = original_batch
        check("同步失败回滚到后端 2 条", len(cur.annotations) == 2, str(len(cur.annotations)))
        check("失败后撤销栈清空", not session.can_undo(cur))
        check("失败触发错误信号并提示回滚",
              bool(errors) and "保存失败，已回滚" in statuses,
              f"errors={errors}, statuses={statuses}")
        check("失败触发界面刷新信号", len(reloads) >= 1)
        check("失败后标签统计与后端一致",
              session.label_usage("bird") == 0 and session.label_usage("cat") == 1,
              str(session.label_usages()))
        check("失败未污染后端", len(backend_anns(api, cur.db_id)) == 2)

        session.reset()
    finally:
        if pid is not None:
            try:
                api.delete_project(pid, delete_files=False)
            except Exception:
                pass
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
