"""底部样本缩略图条（分页懒加载，可折叠面板）。

只加载当前界面能显示的缩略图（按可视宽度计算每页数量），其余样本只记录
图片名/路径；翻页或切换到下一张时再按名称加载对应缩略图与原图。
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Set

from PyQt6.QtCore import QPoint, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QIcon, QImageReader, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from frontend.ui.common.fa_icons import fa_icon
from frontend.ui.tools.view_common import label_color

_THUMB = 136        # 缩略图显示宽度
_THUMB_H = 70     # 缩略图显示高度（居中裁剪填满，避免全景图留下空白）
_GRID_W = _THUMB + 16   # 网格单元宽度（与 setGridSize 一致）
_GRID_H = _THUMB_H + 28
_BTN_H = _THUMB_H + 20
_EXPAND_H = 142     # 展开时面板高度
_COLLAPSE_H = 34    # 折叠时面板高度（仅折叠按钮）
_THUMB_CACHE_MAX = 128   # 所有样本条共享缩略图缓存上限

_THUMB_CACHE: "OrderedDict[str, QIcon]" = OrderedDict()

_ROLE_INDEX = Qt.ItemDataRole.UserRole
_ROLE_PATH = Qt.ItemDataRole.UserRole + 1
_ROLE_FAILED = Qt.ItemDataRole.UserRole + 2
_ROLE_LOADING = Qt.ItemDataRole.UserRole + 3

_STATUS_FILTER_OPTIONS = [
    ("all", "全部状态"),
    ("pending", "待标注"),
    ("labeled", "已标注"),
    ("skipped", "已跳过"),
]
_STATUS_SHORT = {
    "all": "全部",
    "pending": "待标注",
    "labeled": "已标注",
    "skipped": "已跳过",
}


def _load_thumb_pixmap(path: str) -> QPixmap:
    """按目标尺寸解码缩略图，避免把整张大图完整解码后再缩放。"""
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid() and size.width() > 0 and size.height() > 0:
        scale = max(_THUMB / size.width(), _THUMB_H / size.height())
        reader.setScaledSize(QSize(
            max(1, round(size.width() * scale)),
            max(1, round(size.height() * scale)),
        ))
        image = reader.read()
        if not image.isNull():
            return QPixmap.fromImage(image)
    return QPixmap(path)


def _cover_crop(pm: QPixmap, w: int, h: int) -> QPixmap:
    """居中裁剪填满 w×h（cover），保证缩略图填满单元格高度，无留白。"""
    if pm.width() == 0 or pm.height() == 0:
        return QPixmap()
    scaled = pm.scaled(
        w, h,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    x = max(0, (scaled.width() - w) // 2)
    y = max(0, (scaled.height() - h) // 2)
    return scaled.copy(x, y, w, h)


_STYLE = """
SampleStrip { background: #FFFFFF; border-top: 1px solid #E6EAF2; }
QListWidget { border: none; background: transparent; outline: none;
  font-size: 11px; color: #475569; }
QListWidget::item { border: 2px solid transparent; border-radius: 10px;
  background: #F8FAFC; margin-right: 8px; padding: 2px; color: #475569; }
QListWidget::item:hover { border: 2px solid #CBD5E1; background: #FFFFFF; }
QListWidget::item:selected { border: 2px solid #2563EB; background: #EFF6FF;
  color: #1D4ED8; }

/* 左侧「标签筛选 / 添加图片」按钮（与缩略图同尺寸） */
QPushButton#cellbtn { border: 1px solid #D5DDE9; border-radius: 10px;
  background: #F8FAFC; font-size: 12px; font-weight: 600; color: #334155;
  padding: 0 6px; }
QPushButton#cellbtn:hover { background: #EFF6FF; border-color: #BFDBFE; color: #1D4ED8; }
QPushButton#cellbtn:focus { outline: none; }
QPushButton#celladd { border: 1px dashed #CBD5E1; border-radius: 10px;
  background: #F8FAFC; padding: 0; }
QPushButton#celladd:hover { background: #EFF6FF; border-color: #93C5FD; }
QPushButton#celladd:focus { outline: none; }

/* 顶部中央折叠按钮（悬浮，覆盖在条的上缘） */
QPushButton#fold { border: none; background: transparent; padding: 0;
  border-radius: 6px; }
QPushButton#fold:hover { background: #EEF2F7; }

/* 分页器 */
QPushButton#pager { border: 1px solid #E2E8F0; border-radius: 7px; background: #FFFFFF;
  color: #475569; padding: 0; }
QPushButton#pager:hover { background: #F1F5F9; border-color: #CBD5E1; }
QPushButton#pager:disabled { background: #F8FAFC; border-color: #EEF2F7; }
QLabel#pagerlab { color: #64748B; font-size: 11px; font-weight: 600;
  background: transparent; }
QStackedWidget { background: transparent; }
"""


class SampleStrip(QWidget):
    """横向样本缩略图条（标签筛选 + 添加图片 + 缩略图，可折叠）。"""

    # 用户点选了某个样本 → 上报其在 session.samples 中的索引
    sample_activated = pyqtSignal(int)

    def __init__(self, ws, parent=None) -> None:
        super().__init__(parent)
        self.ws = ws
        self.session = ws.session
        # 标签筛选（"" = 不过滤/全部）与状态筛选（all/pending/labeled/skipped）
        self.filter_label: str = ""
        self.filter_status: str = "all"
        # 当前可见项对应的 session 索引（过滤后，跨页）
        self._visible_idx: List[int] = []
        self._page = 0
        self._page_size = 8
        self._page_count = 1
        self._thumb_cache = _THUMB_CACHE
        self._failed_thumbs: Set[str] = set()
        self._expanded = True
        self._filter_panel: QFrame | None = None
        self._filter_tree: QTreeWidget | None = None
        self._status_tree: QTreeWidget | None = None
        self._build_ui()
        self.refresh()

    # ------------------------------------------------------------------ #
    # UI
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        self.setStyleSheet(_STYLE)
        self.setFixedHeight(_EXPAND_H)

        root = QHBoxLayout(self)
        root.setContentsMargins(45, 10, 6, 10)
        root.setSpacing(8)

        # 内容容器：筛选按钮 + 添加按钮 + 缩略图列表
        self._content = QWidget()
        row = QHBoxLayout(self._content)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        # 标签筛选按钮（打开筛选面板）
        self.btn_filter = QPushButton()
        self.btn_filter.setObjectName("cellbtn")
        self.btn_filter.setFixedSize(_THUMB, _BTN_H)
        self.btn_filter.setIcon(
            fa_icon("funnel", normal="#64748B", active="#2563EB", on="#2563EB", size=16)
        )
        self.btn_filter.setIconSize(QSize(16, 16))
        self.btn_filter.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_filter.setToolTip("按标签筛选图片列表")
        self.btn_filter.clicked.connect(self._show_filter_panel)
        row.addWidget(self.btn_filter)

        # 添加图片按钮
        self.btn_add = QPushButton()
        self.btn_add.setObjectName("celladd")
        self.btn_add.setIcon(
            fa_icon("image-plus", normal="#64748B", active="#2563EB", size=24)
        )
        self.btn_add.setIconSize(QSize(24, 24))
        self.btn_add.setFixedSize(_THUMB, _BTN_H)
        self.btn_add.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add.setToolTip("向样本池添加图片")
        self.btn_add.clicked.connect(self.ws.add_samples_dialog)
        row.addWidget(self.btn_add)

        # 中：横向缩略图（无样本时切换为空态引导页）
        self._stack = QStackedWidget()

        self.list = QListWidget()
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        self.list.setFlow(QListWidget.Flow.LeftToRight)
        self.list.setWrapping(False)
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.setMovement(QListWidget.Movement.Static)
        self.list.setSpacing(0)
        self.list.setIconSize(QSize(_THUMB, _THUMB_H))
        self.list.setGridSize(QSize(_GRID_W, _GRID_H))
        self.list.setWordWrap(False)
        self.list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.list.setHorizontalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(self._on_row)
        self._stack.addWidget(self.list)

        empty = QWidget()
        ev = QVBoxLayout(empty)
        ev.setContentsMargins(16, 0, 16, 0)
        ev.setSpacing(4)
        empty_icon = QLabel()
        empty_icon.setPixmap(fa_icon("images", normal="#94A3B8", size=22).pixmap(22, 22))
        empty_icon.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        ev.addWidget(empty_icon)
        self.empty_label = QLabel(
            "尚无样本 —— 点击左侧「添加图片」按钮，"
            "或先在左侧流程运行「加载图片」选择文件夹"
        )
        self.empty_label.setWordWrap(True)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.empty_label.setStyleSheet("font-size: 12px; color: #94A3B8;")
        ev.addWidget(self.empty_label, 0, Qt.AlignmentFlag.AlignVCenter)
        self._stack.addWidget(empty)

        row.addWidget(self._stack, 1)

        # 右侧分页器（每页数量按当前可视宽度计算）
        pager = QWidget()
        pv = QVBoxLayout(pager)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.setSpacing(3)
        self.btn_page_prev = QPushButton()
        self.btn_page_prev.setObjectName("pager")
        self.btn_page_prev.setIcon(
            fa_icon("chevron-left", normal="#475569", active="#0F172A", disabled="#CBD5E1", size=14)
        )
        self.btn_page_prev.setIconSize(QSize(14, 14))
        self.btn_page_prev.setFixedSize(28, 24)
        self.btn_page_prev.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_page_prev.setToolTip("上一页（按名称加载对应缩略图）")
        self.btn_page_prev.clicked.connect(self._prev_page)
        pv.addWidget(self.btn_page_prev)
        self.page_label = QLabel("1/1")
        self.page_label.setObjectName("pagerlab")
        self.page_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pv.addWidget(self.page_label)
        self.btn_page_next = QPushButton()
        self.btn_page_next.setObjectName("pager")
        self.btn_page_next.setIcon(
            fa_icon("chevron-right", normal="#475569", active="#0F172A", disabled="#CBD5E1", size=14)
        )
        self.btn_page_next.setIconSize(QSize(14, 14))
        self.btn_page_next.setFixedSize(28, 24)
        self.btn_page_next.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_page_next.setToolTip("下一页（按名称加载对应缩略图）")
        self.btn_page_next.clicked.connect(self._next_page)
        pv.addWidget(self.btn_page_next)
        pv.addStretch()
        row.addWidget(pager)

        root.addWidget(self._content, 1)

        # 折叠 / 展开按钮：覆盖在缩略图列表上方中央（不入布局，手动定位）
        self.btn_fold = QPushButton(self)
        self.btn_fold.setObjectName("fold")
        self.btn_fold.setIcon(
            fa_icon("chevron-up", normal="#94A3B8", active="#0F172A", size=14)
        )
        self.btn_fold.setIconSize(QSize(14, 14))
        self.btn_fold.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_fold.setToolTip("折叠 / 展开图片面板")
        self.btn_fold.setFixedSize(34, 18)
        self.btn_fold.clicked.connect(self._toggle_fold)
        QTimer.singleShot(0, self._reposition_fold)

    # ------------------------------------------------------------------ #
    # 数据刷新（分页懒加载）
    # ------------------------------------------------------------------ #
    def _calc_page_size(self) -> int:
        """按当前缩略图区域可视宽度计算每页可显示数量。"""
        width = self.list.viewport().width() if hasattr(self, "list") else 0
        if width < _GRID_W and hasattr(self, "_stack"):
            width = self._stack.width()
        if width < _GRID_W:
            return 8
        return max(1, width // _GRID_W)

    def _thumb_icon(self, path: str) -> Optional[QIcon]:
        if path in self._thumb_cache:
            icon = self._thumb_cache.pop(path)
            self._thumb_cache[path] = icon
            return icon
        pm = _load_thumb_pixmap(path)
        if pm.isNull():
            return None
        icon = QIcon(_cover_crop(pm, _THUMB, _THUMB_H))
        self._thumb_cache[path] = icon
        while len(self._thumb_cache) > _THUMB_CACHE_MAX:
            self._thumb_cache.popitem(last=False)
        return icon

    @staticmethod
    def _placeholder_icon(text: str, color: str, bg: str) -> QIcon:
        pm = QPixmap(_THUMB, _THUMB_H)
        pm.fill(QColor(bg))
        painter = QPainter(pm)
        painter.setPen(QColor(color))
        font = QFont("Microsoft YaHei", 9)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, text)
        painter.end()
        return QIcon(pm)

    def _set_loading_state(self, item: QListWidgetItem, sm) -> None:
        item.setData(_ROLE_LOADING, True)
        item.setData(_ROLE_FAILED, False)
        item.setIcon(self._placeholder_icon("加载中…", "#64748B", "#F1F5F9"))
        item.setText(f"{sm.name} · 加载中…")
        item.setToolTip(f"{sm.path}\n缩略图加载中…")

    def _set_failed_state(self, item: QListWidgetItem, sm) -> None:
        self._failed_thumbs.add(sm.path)
        item.setData(_ROLE_LOADING, False)
        item.setData(_ROLE_FAILED, True)
        item.setIcon(self._placeholder_icon("加载失败", "#DC2626", "#FEF2F2"))
        item.setText(f"{sm.name} · 加载失败")
        item.setToolTip(
            f"{sm.path}\n缩略图加载失败，点击缩略图重试；若仍失败请检查文件是否存在"
        )

    def _load_thumb_for_row(self, row: int, path: str, sample_index: int) -> None:
        if row < 0 or row >= self.list.count():
            return
        item = self.list.item(row)
        if item is None or item.data(_ROLE_PATH) != path:
            return
        s = self.session
        if sample_index < 0 or sample_index >= len(s.samples):
            return
        sm = s.samples[sample_index]
        if path in self._failed_thumbs:
            self._set_failed_state(item, sm)
            return
        icon = self._thumb_icon(path)
        if icon is None:
            self._set_failed_state(item, sm)
            return
        self._failed_thumbs.discard(path)
        item.setData(_ROLE_LOADING, False)
        item.setData(_ROLE_FAILED, False)
        item.setIcon(icon)
        self._apply_item_text(item, sm)

    def retry_thumbnail(self, row: int) -> bool:
        """重试指定行的缩略图加载（清空失败记录并异步重新读取）。"""
        item = self.list.item(row)
        if item is None:
            return False
        path = str(item.data(_ROLE_PATH) or "")
        sample_index = item.data(_ROLE_INDEX)
        if not path or sample_index is None:
            return False
        try:
            sample_index = int(sample_index)
        except (TypeError, ValueError):
            return False
        if sample_index < 0 or sample_index >= len(self.session.samples):
            return False
        sm = self.session.samples[sample_index]
        self._failed_thumbs.discard(path)
        self._set_loading_state(item, sm)
        QTimer.singleShot(
            0,
            lambda r=row, p=path, i=sample_index: self._load_thumb_for_row(r, p, i),
        )
        return True

    def _filtered_indices(self) -> List[int]:
        """仅记录图片名/索引（不加载全部标注），供分页取用。"""
        s = self.session
        filter_lb = (self.filter_label or "").strip()
        if filter_lb:
            indices = s.indices_with_label(filter_lb)
        else:
            indices = list(range(len(s.samples)))
        status = str(self.filter_status or "all")
        if status != "all":
            indices = [
                i for i in indices
                if str(getattr(s.samples[i], "status", "pending") or "pending") == status
            ]
        return indices

    def set_status_filter(self, status: str) -> None:
        valid = {key for key, _label in _STATUS_FILTER_OPTIONS}
        self.filter_status = status if status in valid else "all"
        self.refresh()

    def set_label_filter(self, label: str) -> None:
        self.filter_label = str(label or "").strip()
        self.refresh()

    def _load_page(self) -> None:
        """只加载当前页可见数量的缩略图（异步按需读取，先显示占位）。"""
        s = self.session
        self.list.blockSignals(True)
        self.list.clear()
        start = self._page * self._page_size
        end = min(start + self._page_size, len(self._visible_idx))
        page_indices = self._visible_idx[start:end]
        try:
            s.ensure_indices_loaded(page_indices)
        except Exception:  # noqa: BLE001
            pass
        pending: List[tuple] = []
        for row, i in enumerate(page_indices):
            sm = s.samples[i]
            item = QListWidgetItem()
            item.setData(_ROLE_INDEX, i)
            item.setData(_ROLE_PATH, sm.path)
            item.setData(_ROLE_FAILED, False)
            item.setData(_ROLE_LOADING, False)
            self.list.addItem(item)
            if sm.path in self._failed_thumbs:
                self._set_failed_state(item, sm)
                continue
            if sm.path in self._thumb_cache:
                icon = self._thumb_icon(sm.path)
                if icon is not None:
                    item.setIcon(icon)
                    self._apply_item_text(item, sm)
                    continue
            self._set_loading_state(item, sm)
            pending.append((row, sm.path, i))
        self.list.blockSignals(False)
        for row, path, i in pending:
            QTimer.singleShot(
                0,
                lambda r=row, p=path, idx=i: self._load_thumb_for_row(r, p, idx),
            )
        self._update_pager()
        self._highlight_current()
        QTimer.singleShot(0, self._align_list_with_buttons)

    @staticmethod
    def _apply_item_text(item: QListWidgetItem, sm) -> None:
        if sm.annotations_loaded:
            manual = len(sm.manual_annotations())
            auto = len(sm.auto_annotations())
            badge = f"· {manual}" if manual else (f"· AI{auto}" if auto else "")
            item.setText(f"{sm.name} {badge}" if badge else sm.name)
            item.setToolTip(
                f"{sm.path}\n人工 {manual} · AI {auto} · 状态 {sm.status}"
            )
            return
        manual = sm.manual_hint
        auto = sm.auto_hint
        badge = "·" if manual else (f"· AI{auto}" if auto else "")
        item.setText(f"{sm.name} {badge}" if badge else sm.name)
        item.setToolTip(
            f"{sm.path}\n状态 {sm.status} · 标注 {sm.annotation_count} 条（按需加载）"
        )

    def _update_page_texts(self) -> None:
        s = self.session
        start = self._page * self._page_size
        end = min(start + self._page_size, len(self._visible_idx))
        for row, pos in enumerate(range(start, end)):
            item = self.list.item(row)
            if item is None:
                continue
            if item.data(_ROLE_FAILED) or item.data(_ROLE_LOADING):
                continue
            self._apply_item_text(item, s.samples[self._visible_idx[pos]])

    def _highlight_current(self) -> None:
        """仅高亮当前页内的当前样本，不主动翻页。"""
        s = self.session
        row = -1
        if s.current_index in self._visible_idx:
            pos = self._visible_idx.index(s.current_index)
            if pos // max(1, self._page_size) == self._page:
                row = pos - self._page * self._page_size
        self.list.blockSignals(True)
        if row >= 0:
            self.list.setCurrentRow(row)
        else:
            if self.list.currentRow() >= 0:
                self.list.clearSelection()
                self.list.setCurrentRow(-1)
        self.list.blockSignals(False)

    def _update_pager(self) -> None:
        if self._visible_idx:
            self.page_label.setText(f"{self._page + 1}/{self._page_count}")
        else:
            self.page_label.setText("0/0")
        self.btn_page_prev.setEnabled(bool(self._visible_idx) and self._page > 0)
        self.btn_page_next.setEnabled(
            bool(self._visible_idx) and self._page < self._page_count - 1
        )

    def refresh(self) -> None:
        """按图片名重建索引；同一页内容未变时只更新高亮/文字，不重建列表。"""
        s = self.session
        filter_lb = (self.filter_label or "").strip()
        # 若当前筛选标签已被删除 → 回落到「全部」
        if filter_lb and filter_lb not in s.labels:
            self.filter_label = ""
            filter_lb = ""

        old_visible = self._visible_idx
        old_page = self._page
        old_page_size = self._page_size
        new_visible = self._filtered_indices()
        new_page_size = self._calc_page_size()

        if new_visible:
            new_page_count = max(
                1, (len(new_visible) + new_page_size - 1) // new_page_size
            )
            target_page = self._page
            if s.current_index in new_visible:
                pos = new_visible.index(s.current_index)
                target_page = pos // new_page_size
            target_page = max(0, min(target_page, new_page_count - 1))
        else:
            new_page_count = 1
            target_page = 0

        start = target_page * new_page_size
        expected_items = (
            min(start + new_page_size, len(new_visible)) - start
            if new_visible else 0
        )
        unchanged = (
            new_visible == old_visible
            and new_page_size == old_page_size
            and target_page == old_page
            and self.list.count() == expected_items
            and self._stack.currentIndex() == (0 if new_visible else 1)
        )

        self._visible_idx = new_visible
        self._page_size = new_page_size
        self._page_count = new_page_count
        self._page = target_page

        # 空态提示区分“无样本”与“筛选无结果”
        if getattr(s, "samples", None):
            self.empty_label.setText(
                "当前筛选条件下没有匹配的样本\n"
                "请调整状态/类别筛选，或点击筛选面板中的「清除」"
            )
        else:
            self.empty_label.setText(
                "尚无样本 —— 点击左侧「添加图片」按钮，"
                "或先在左侧流程运行「加载图片」选择文件夹"
            )

        # 有样本 → 缩略图页；无样本 → 空态引导页（列表区域仍可见）
        self._stack.setCurrentIndex(0 if new_visible else 1)
        if unchanged:
            self._update_page_texts()
            self._update_pager()
            self._highlight_current()
        else:
            self._load_page()
        self._refresh_filter_button()
        if self._filter_panel is not None and self._filter_panel.isVisible():
            self._refresh_filter_panel()

    def _refresh_filter_button(self) -> None:
        """刷新筛选按钮文字与图标。"""
        parts = []
        if self.filter_label:
            parts.append(self.filter_label)
        status = str(self.filter_status or "all")
        if status != "all":
            parts.append(_STATUS_SHORT.get(status, status))
        text = " · ".join(parts) if parts else "所有类别"
        if len(text) > 9:
            text = text[:8] + "…"
        self.btn_filter.setText(text)
        active = bool(self.filter_label) or status != "all"
        if active:
            desc = []
            if self.filter_label:
                desc.append(f"类别：{self.filter_label}")
            if status != "all":
                desc.append(f"状态：{_STATUS_SHORT.get(status, status)}")
            self.btn_filter.setToolTip("当前筛选：" + "；".join(desc))
        else:
            self.btn_filter.setToolTip("按标签与状态筛选图片列表")
        self.btn_filter.setIcon(
            fa_icon(
                "funnel",
                normal="#2563EB" if active else "#64748B",
                active="#2563EB",
                on="#2563EB",
                size=16,
            )
        )

    def _prev_page(self) -> None:
        if self._page > 0:
            self._page -= 1
            self._load_page()

    def _next_page(self) -> None:
        if self._page < self._page_count - 1:
            self._page += 1
            self._load_page()

    def set_current_index(self, index: int) -> None:
        """按 session 索引高亮当前样本；跨页时自动切换到所在页并按名称加载。"""
        if index in self._visible_idx:
            pos = self._visible_idx.index(index)
            target_page = pos // max(1, self._page_size)
            if target_page != self._page:
                self._page = target_page
                self._load_page()
                return
            row = pos - self._page * self._page_size
            self.list.blockSignals(True)
            self.list.setCurrentRow(row)
            self.list.blockSignals(False)
        else:
            self.list.blockSignals(True)
            if self.list.currentRow() >= 0:
                self.list.clearSelection()
                self.list.setCurrentRow(-1)
            self.list.blockSignals(False)

    # ------------------------------------------------------------------ #
    # 折叠 / 展开
    # ------------------------------------------------------------------ #
    def _toggle_fold(self) -> None:
        self._expanded = not self._expanded
        self._content.setVisible(self._expanded)
        self.btn_fold.setIcon(
            fa_icon(
                "chevron-up" if self._expanded else "chevron-down",
                normal="#94A3B8",
                active="#0F172A",
                size=14,
            )
        )
        self.btn_fold.setToolTip("折叠 / 展开图片面板")
        self.setFixedHeight(_EXPAND_H if self._expanded else _COLLAPSE_H)
        QTimer.singleShot(0, self._reposition_fold)
        QTimer.singleShot(0, self._align_list_with_buttons)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        # 布局变更在 resize 之后才生效，延迟到本帧结束再定位
        QTimer.singleShot(0, self._reposition_fold)
        QTimer.singleShot(0, self._align_list_with_buttons)
        QTimer.singleShot(0, self._on_resize_page)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        QTimer.singleShot(0, self._align_list_with_buttons)
        QTimer.singleShot(0, self._on_resize_page)

    def _align_list_with_buttons(self) -> None:
        """让缩略图卡片底边与「所有类别 / 添加图片」按钮底边对齐。"""
        if not self._expanded or not self.list.isVisible():
            return
        item = self.list.item(0)
        item_rect = self.list.visualItemRect(item) if item is not None else None
        if item_rect is not None and item_rect.height() > 0:
            bottom_offset = item_rect.y() + item_rect.height()
        else:
            bottom_offset = _THUMB_H + 22
        btn_bottom = self.btn_filter.mapTo(
            self._content, QPoint(0, self.btn_filter.height())
        ).y()
        list_top = self.list.mapTo(self._content, QPoint(0, 0)).y()
        margin = max(0, btn_bottom - list_top - bottom_offset)
        if self.list.viewportMargins().top() != margin:
            self.list.setViewportMargins(0, margin, 0, 0)

    def _on_resize_page(self) -> None:
        """可视宽度变化后重新计算每页数量，重新居中当前页。"""
        new_size = self._calc_page_size()
        if new_size == self._page_size:
            return
        self._page_size = new_size
        self.refresh()

    def _reposition_fold(self) -> None:
        """把折叠按钮置于缩略图列表上方中央（折叠时居中于整条）。"""
        if self.btn_fold is None:
            return
        w = self.btn_fold.width()
        if self._expanded:
            tg = self._stack.mapTo(self, QPoint(0, 0))
            left, span = tg.x(), self._stack.width()
        else:
            left, span = 0, self.width()
        self.btn_fold.move(max(4, left + span // 2 - w // 2), 0)
        self.btn_fold.raise_()

    # ------------------------------------------------------------------ #
    # 标签筛选弹出面板
    # ------------------------------------------------------------------ #
    def _show_filter_panel(self) -> None:
        if self._filter_panel is None:
            self._filter_panel = self._build_filter_panel()
        self._refresh_filter_panel()
        self._filter_panel.adjustSize()
        h = self._filter_panel.height()
        pos = self.btn_filter.mapToGlobal(QPoint(0, -h - 8))
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            pos.setX(max(geo.left() + 8, pos.x()))
        self._filter_panel.move(pos)
        self._filter_panel.show()

    def _build_filter_panel(self) -> QFrame:
        """构建弹出筛选面板（类别名称 + 图片数量），Qt.Popup 点击外部自动关闭。"""
        panel = QFrame()
        panel.setWindowFlag(Qt.WindowType.Popup)
        panel.setStyleSheet(
            "QFrame { background: #FFFFFF; border: 1px solid #E2E8F0;"
            " border-radius: 12px; }"
            "QLabel#ftitle { font-size: 12px; font-weight: 700; color: #0F172A; }"
            "QLabel#fsection { font-size: 11px; font-weight: 700; color: #64748B;"
            " padding-top: 2px; }"
            "QPushButton#fclear { border: none; background: transparent;"
            " color: #2563EB; font-size: 12px; font-weight: 600; padding: 2px 6px; }"
            "QPushButton#fclear:hover { color: #1D4ED8; background: #EFF6FF;"
            " border-radius: 6px; }"
            "QTreeWidget { border: none; background: transparent;"
            " outline: none; font-size: 12px; color: #334155; }"
            "QTreeWidget::item { height: 28px; padding: 0 6px; border-radius: 6px; }"
            "QTreeWidget::item:hover { background: #F1F5F9; }"
            "QTreeWidget::item:selected { background: #EFF6FF; color: #1D4ED8; }"
            "QHeaderView::section { border: none; border-bottom: 1px solid #EEF2F7;"
            " background: #FFFFFF; color: #94A3B8; font-size: 11px; font-weight: 600;"
            " padding: 4px 6px; }"
        )
        v = QVBoxLayout(panel)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(6)
        title = QLabel("筛选样本")
        title.setObjectName("ftitle")
        head.addWidget(title)
        head.addStretch()
        clear = QPushButton("清除")
        clear.setObjectName("fclear")
        clear.setCursor(Qt.CursorShape.PointingHandCursor)
        clear.setToolTip("清除状态与类别筛选（显示全部样本）")
        clear.clicked.connect(self._clear_filter)
        head.addWidget(clear)
        v.addLayout(head)

        status_title = QLabel("状态筛选")
        status_title.setObjectName("fsection")
        v.addWidget(status_title)
        status_tree = QTreeWidget()
        status_tree.setColumnCount(2)
        status_tree.setHeaderLabels(["状态", "样本数量"])
        status_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        status_tree.header().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents)
        status_tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        status_tree.setRootIsDecorated(False)
        status_tree.setIndentation(0)
        status_tree.setFixedWidth(210)
        status_tree.setFixedHeight(136)
        status_tree.itemClicked.connect(self._on_status_filter_item)
        self._status_tree = status_tree
        v.addWidget(status_tree)

        cat_title = QLabel("类别筛选")
        cat_title.setObjectName("fsection")
        v.addWidget(cat_title)
        tree = QTreeWidget()
        tree.setColumnCount(2)
        tree.setHeaderLabels(["类别名称", "图片数量"])
        tree.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        tree.header().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents)
        tree.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        tree.setRootIsDecorated(False)
        tree.setIndentation(0)
        tree.setFixedWidth(210)
        tree.setFixedHeight(170)
        tree.itemClicked.connect(self._on_filter_item)
        self._filter_tree = tree
        v.addWidget(tree)

        return panel

    def _refresh_filter_panel(self) -> None:
        """重建筛选面板中的状态与标签行（名称 + 数量 + 选中态）。"""
        samples = list(self.session.samples)
        if self._status_tree is not None:
            self._status_tree.clear()
            counts: Dict[str, int] = {"pending": 0, "labeled": 0, "skipped": 0}
            for sm in samples:
                st = str(getattr(sm, "status", "pending") or "pending")
                if st in counts:
                    counts[st] += 1
            for key, label in _STATUS_FILTER_OPTIONS:
                count = len(samples) if key == "all" else counts.get(key, 0)
                item = QTreeWidgetItem([label, str(count)])
                item.setData(0, Qt.ItemDataRole.UserRole, key)
                self._status_tree.addTopLevelItem(item)
            for i in range(self._status_tree.topLevelItemCount()):
                it = self._status_tree.topLevelItem(i)
                if (it.data(0, Qt.ItemDataRole.UserRole) or "all") == self.filter_status:
                    self._status_tree.setCurrentItem(it)
                    break

        if self._filter_tree is None:
            return
        self._filter_tree.clear()
        all_item = QTreeWidgetItem(["全部类别", str(len(samples))])
        all_item.setData(0, Qt.ItemDataRole.UserRole, "")
        self._filter_tree.addTopLevelItem(all_item)

        for lb in self.session.labels:
            usage = self.session.label_usage(lb)
            item = QTreeWidgetItem([lb, str(usage)])
            color = label_color(lb)
            item.setForeground(
                0, color if self.filter_label == lb else Qt.GlobalColor.black)
            item.setData(0, Qt.ItemDataRole.UserRole, lb)
            self._filter_tree.addTopLevelItem(item)

        # 标记当前选中
        for i in range(self._filter_tree.topLevelItemCount()):
            it = self._filter_tree.topLevelItem(i)
            if (it.data(0, Qt.ItemDataRole.UserRole) or "") == self.filter_label:
                self._filter_tree.setCurrentItem(it)
                break

    def _on_status_filter_item(self, item: QTreeWidgetItem, _col: int) -> None:
        status = str(item.data(0, Qt.ItemDataRole.UserRole) or "all")
        self.filter_status = status if status in _STATUS_SHORT else "all"
        self._close_filter_panel()
        self.refresh()

    def _on_filter_item(self, item: QTreeWidgetItem, _col: int) -> None:
        self.filter_label = item.data(0, Qt.ItemDataRole.UserRole) or ""
        self._close_filter_panel()
        self.refresh()

    def _clear_filter(self) -> None:
        self.filter_label = ""
        self.filter_status = "all"
        self._close_filter_panel()
        self.refresh()

    def _close_filter_panel(self) -> None:
        if self._filter_panel is not None:
            self._filter_panel.hide()

    # ------------------------------------------------------------------ #
    def _on_row(self, row: int) -> None:
        if 0 <= row < self.list.count():
            item = self.list.item(row)
            if item is not None and item.data(_ROLE_FAILED):
                self.retry_thumbnail(row)
            pos = self._page * self._page_size + row
            if 0 <= pos < len(self._visible_idx):
                self.sample_activated.emit(self._visible_idx[pos])