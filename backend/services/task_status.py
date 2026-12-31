"""统一任务状态约定（训练池 / 后续推理、导出、预处理任务共用）。"""
from __future__ import annotations

STATUS_IDLE = "idle"
STATUS_PENDING = "pending"   # 已入队（queued）
STATUS_RUNNING = "running"
STATUS_SUCCESS = "success"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"

ACTIVE_STATUSES = (STATUS_PENDING, STATUS_RUNNING)
TERMINAL_STATUSES = (STATUS_SUCCESS, STATUS_FAILED, STATUS_CANCELLED)

STATUS_LABELS = {
    STATUS_IDLE: "空闲",
    STATUS_PENDING: "排队中",
    STATUS_RUNNING: "运行中",
    STATUS_SUCCESS: "已完成",
    STATUS_FAILED: "失败",
    STATUS_CANCELLED: "已取消",
}


class TaskCancelled(Exception):
    """后台任务在检查点检测到取消请求。"""


def normalize_status(value: str) -> str:
    """兼容旧状态别名（done/queued/succeeded）。"""
    text = str(value or "").strip().lower()
    aliases = {
        "done": STATUS_SUCCESS,
        "succeeded": STATUS_SUCCESS,
        "success": STATUS_SUCCESS,
        "queued": STATUS_PENDING,
        "pending": STATUS_PENDING,
        "running": STATUS_RUNNING,
        "failed": STATUS_FAILED,
        "error": STATUS_FAILED,
        "cancelled": STATUS_CANCELLED,
        "canceled": STATUS_CANCELLED,
        "idle": STATUS_IDLE,
    }
    return aliases.get(text, text)


def is_terminal(status: str) -> bool:
    return normalize_status(status) in TERMINAL_STATUSES


def is_active(status: str) -> bool:
    return normalize_status(status) in ACTIVE_STATUSES
