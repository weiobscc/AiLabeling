"""全局主题：现代简洁的浅色 Web 风格设计令牌与 QSS。

统一入口 ``apply_theme(app)``，供 ``frontend.main`` 与 ``MainWindow`` 调用。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict

from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import QApplication, QWidget

RESOURCES_ROOT = Path(__file__).resolve().parents[1] / "resources"
UI_ICON_DIR = RESOURCES_ROOT / "icons" / "ui"

# ---------------------------------------------------------------- 颜色令牌
BG = "#F6F7FB"
SURFACE = "#FFFFFF"
SURFACE_ALT = "#F8FAFC"
SURFACE_HOVER = "#F1F5F9"
BORDER = "#E6EAF2"
BORDER_STRONG = "#D5DDE9"
TEXT = "#0F172A"
TEXT_SECONDARY = "#475569"
TEXT_MUTED = "#64748B"
TEXT_FAINT = "#94A3B8"
PRIMARY = "#2563EB"
PRIMARY_HOVER = "#1D4ED8"
PRIMARY_SOFT = "#EFF6FF"
PRIMARY_BORDER = "#BFDBFE"
SUCCESS = "#10B981"
SUCCESS_DARK = "#059669"
WARNING = "#F59E0B"
DANGER = "#DC2626"
VIOLET = "#8B5CF6"
CYAN = "#06B6D4"
INDIGO = "#6366F1"

GROUP_COLORS: Dict[str, str] = {
    "通用工具": "#0EA5E9",
    "预处理工具": "#8B5CF6",
    "YOLO工具": "#F59E0B",
    "Paddle工具": "#10B981",
    "系统": "#64748B",
}

CATEGORY_COLORS: Dict[str, str] = {
    "基础标注": PRIMARY,
    "辅助标注": "#0EA5E9",
    "视图工具": "#64748B",
    "推理": "#F59E0B",
    "检测": "#F59E0B",
    "分割": VIOLET,
    "分类": "#EC4899",
    "关键点": CYAN,
    "OCR": SUCCESS,
    "训练": SUCCESS_DARK,
    "导出": INDIGO,
    "数据源": "#0EA5E9",
    "数据集": "#0891B2",
    "几何变换": "#0EA5E9",
    "颜色变换": "#F59E0B",
    "滤波": VIOLET,
    "引擎": "#F59E0B",
    "基座": "#64748B",
}

KIND_COLORS: Dict[str, str] = {
    "source": "#0EA5E9",
    "process": "#64748B",
    "preprocess": VIOLET,
    "annotate": PRIMARY,
    "infer": "#F59E0B",
    "export": INDIGO,
    "train": SUCCESS_DARK,
}


def tool_color(
    tool_id: str = "",
    category: str = "",
    kind: str = "",
    group: str = "",
) -> str:
    """工具主题色：优先分类，其次分组，其次类别（kind）。"""
    return (
        CATEGORY_COLORS.get(category or "")
        or GROUP_COLORS.get(group or "")
        or KIND_COLORS.get(kind or "")
        or "#0EA5E9"
    )


def color_with_alpha(hex_color: str, alpha: float) -> QColor:
    c = QColor(hex_color)
    c.setAlphaF(alpha)
    return c


def _url(rel: str) -> str:
    return (UI_ICON_DIR / rel).as_posix()


@lru_cache(maxsize=1)
def build_stylesheet() -> str:
    chevron_down = _url("chevron-down.png")
    chevron_up = _url("chevron-up.png")
    chevron_right = _url("chevron-right.png")
    check_svg = _url("check.png")
    return f"""
/* ---------- 基础 ---------- */
QWidget {{
    font-family: "Microsoft YaHei", "Segoe UI", "PingFang SC", sans-serif;
    font-size: 13px;
    color: {TEXT_SECONDARY};
}}
QMainWindow, QDialog {{
    background: {BG};
}}
QWidget#startupPage {{
    background: {BG};
}}
QLabel {{
    background: transparent;
}}
QToolTip {{
    background: {TEXT};
    color: #F8FAFC;
    border: none;
    padding: 5px 8px;
}}

/* ---------- 菜单栏 / 菜单 / 状态栏 ---------- */
QMenuBar {{
    background: {SURFACE};
    border-bottom: 1px solid {BORDER};
    padding: 3px 10px;
    spacing: 2px;
}}
QMenuBar::item {{
    background: transparent;
    color: {TEXT_SECONDARY};
    padding: 7px 12px;
    border-radius: 8px;
    font-weight: 500;
}}
QMenuBar::item:selected {{
    background: {SURFACE_HOVER};
    color: {TEXT};
}}
QMenuBar::item:pressed {{
    background: {PRIMARY_SOFT};
    color: {PRIMARY};
}}
QMenu {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 6px;
}}
QMenu::item {{
    padding: 8px 28px 8px 14px;
    border-radius: 7px;
    color: #334155;
    background: transparent;
}}
QMenu::item:selected {{
    background: {PRIMARY_SOFT};
    color: {PRIMARY_HOVER};
}}
QMenu::item:disabled {{
    color: #CBD5E1;
}}
QMenu::separator {{
    height: 1px;
    background: #EEF2F7;
    margin: 5px 8px;
}}
QStatusBar {{
    background: {SURFACE};
    border-top: 1px solid {BORDER};
    color: {TEXT_MUTED};
}}
QStatusBar::item {{
    border: none;
}}
QStatusBar QLabel {{
    color: {TEXT_MUTED};
    padding: 0 6px;
}}

/* ---------- 按钮 ---------- */
QPushButton {{
    background: {SURFACE};
    color: #334155;
    border: 1px solid {BORDER_STRONG};
    border-radius: 9px;
    padding: 7px 14px;
    font-size: 13px;
    font-weight: 500;
}}
QPushButton:hover {{
    background: {SURFACE_ALT};
    border-color: #C3CEDF;
    color: {TEXT};
}}
QPushButton:pressed {{
    background: #EEF2F7;
}}
QPushButton:focus {{
    outline: none;
}}
QPushButton:disabled {{
    background: #F8FAFC;
    border-color: #E9EEF5;
    color: #B6C2D2;
}}
QPushButton[variant="primary"] {{
    background: {PRIMARY};
    border-color: {PRIMARY};
    color: #FFFFFF;
}}
QPushButton[variant="primary"]:hover {{
    background: {PRIMARY_HOVER};
    border-color: {PRIMARY_HOVER};
    color: #FFFFFF;
}}
QPushButton[variant="primary"]:pressed {{
    background: #1E40AF;
}}
QPushButton[variant="primary"]:disabled {{
    background: #BFDBFE;
    border-color: #BFDBFE;
    color: #FFFFFF;
}}
QPushButton[variant="success"] {{
    background: {SUCCESS};
    border-color: {SUCCESS};
    color: #FFFFFF;
}}
QPushButton[variant="success"]:hover {{
    background: {SUCCESS_DARK};
    border-color: {SUCCESS_DARK};
    color: #FFFFFF;
}}
QPushButton[variant="success"]:pressed {{
    background: #047857;
}}
QPushButton[variant="success"]:disabled {{
    background: #A7F3D0;
    border-color: #A7F3D0;
    color: #FFFFFF;
}}
QPushButton[variant="warning"] {{
    background: {WARNING};
    border-color: {WARNING};
    color: #FFFFFF;
}}
QPushButton[variant="warning"]:hover {{
    background: #D97706;
    border-color: #D97706;
    color: #FFFFFF;
}}
QPushButton[variant="warning"]:disabled {{
    background: #FDE68A;
    border-color: #FDE68A;
    color: #FFFFFF;
}}
QPushButton[variant="soft"] {{
    background: {PRIMARY_SOFT};
    border-color: {PRIMARY_BORDER};
    color: {PRIMARY_HOVER};
}}
QPushButton[variant="soft"]:hover {{
    background: #DBEAFE;
    border-color: #93C5FD;
    color: {PRIMARY_HOVER};
}}
QPushButton[variant="soft"]:disabled {{
    background: #F8FAFC;
    border-color: #E9EEF5;
    color: #B6C2D2;
}}
QPushButton[variant="ghost"] {{
    background: transparent;
    border-color: transparent;
    color: {TEXT_SECONDARY};
}}
QPushButton[variant="ghost"]:hover {{
    background: {SURFACE_HOVER};
    border-color: transparent;
    color: {TEXT};
}}
QPushButton[variant="danger"] {{
    background: {SURFACE};
    border-color: #FECACA;
    color: {DANGER};
}}
QPushButton[variant="danger"]:hover {{
    background: #FEF2F2;
    border-color: #FCA5A5;
    color: #B91C1C;
}}
QPushButton[variant="dark"] {{
    background: {TEXT};
    border-color: {TEXT};
    color: #FFFFFF;
}}
QPushButton[variant="dark"]:hover {{
    background: #1E293B;
    border-color: #1E293B;
    color: #FFFFFF;
}}
QPushButton[variant="sm"] {{
    padding: 4px 10px;
    font-size: 12px;
    border-radius: 7px;
}}
QPushButton[variant="xs"] {{
    padding: 2px 7px;
    font-size: 12px;
    border-radius: 6px;
}}
QPushButton[variant="icon"] {{
    padding: 6px;
    border-radius: 8px;
}}
QPushButton[variant="icon"]:hover {{
    background: {SURFACE_HOVER};
    border-color: transparent;
}}
QPushButton[variant="tab"] {{
    background: transparent;
    border: none;
    border-radius: 8px;
    padding: 7px 12px;
    color: {TEXT_MUTED};
    font-weight: 600;
}}
QPushButton[variant="tab"]:hover {{
    background: {SURFACE_HOVER};
    color: {TEXT};
}}
QPushButton[variant="tab"]:checked {{
    background: {PRIMARY_SOFT};
    color: {PRIMARY_HOVER};
}}

/* ---------- 输入控件 ---------- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {SURFACE};
    border: 1px solid {BORDER_STRONG};
    border-radius: 8px;
    padding: 6px 10px;
    color: {TEXT};
    selection-background-color: {PRIMARY_BORDER};
    selection-color: #1E3A8A;
    min-height: 20px;
}}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
    border-color: #C3CEDF;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: #60A5FA;
    background: {SURFACE};
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background: {SURFACE_ALT};
    color: #94A3B8;
    border-color: #E9EEF5;
}}
QLineEdit[invalid="true"] {{
    border-color: {DANGER};
}}
QComboBox {{
    padding-right: 28px;
    combobox-popup: 0;
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 26px;
    border: none;
    background: transparent;
}}
QComboBox::down-arrow {{
    image: url({chevron_down});
    width: 12px;
    height: 12px;
}}
QComboBox QAbstractItemView {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 4px;
    outline: 0;
    color: #334155;
    selection-background-color: {PRIMARY_SOFT};
    selection-color: {PRIMARY_HOVER};
}}
QComboBox QAbstractItemView::item {{
    min-height: 26px;
    padding: 4px 8px;
    border-radius: 6px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 18px;
    border: none;
    border-left: 1px solid #EEF2F7;
    border-top-right-radius: 7px;
    background: transparent;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 18px;
    border: none;
    border-left: 1px solid #EEF2F7;
    border-bottom-right-radius: 7px;
    background: transparent;
}}
QSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{
    background: {SURFACE_HOVER};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url({chevron_up});
    width: 10px;
    height: 10px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url({chevron_down});
    width: 10px;
    height: 10px;
}}
QSpinBox::up-arrow:disabled, QSpinBox::up-arrow:off,
QDoubleSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:off {{
    image: none;
}}
QSpinBox::down-arrow:disabled, QSpinBox::down-arrow:off,
QDoubleSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:off {{
    image: none;
}}
QPlainTextEdit, QTextEdit {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 8px;
    color: #334155;
    selection-background-color: {PRIMARY_BORDER};
    selection-color: #1E3A8A;
}}
QPlainTextEdit:focus, QTextEdit:focus {{
    border-color: #60A5FA;
}}

/* ---------- 勾选控件 ---------- */
QCheckBox, QRadioButton {{
    spacing: 7px;
    color: {TEXT_SECONDARY};
    background: transparent;
}}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 16px;
    height: 16px;
}}
QCheckBox::indicator {{
    border: 1.5px solid #CBD5E1;
    border-radius: 5px;
    background: {SURFACE};
}}
QCheckBox::indicator:hover {{
    border-color: #93C5FD;
}}
QCheckBox::indicator:checked {{
    background: {PRIMARY};
    border-color: {PRIMARY};
    image: url({check_svg});
}}
QCheckBox::indicator:checked:hover {{
    background: {PRIMARY_HOVER};
    border-color: {PRIMARY_HOVER};
}}
QCheckBox::indicator:disabled {{
    background: #F1F5F9;
    border-color: #E2E8F0;
}}
QRadioButton::indicator {{
    border: 1.5px solid #CBD5E1;
    border-radius: 8px;
    background: {SURFACE};
}}
QRadioButton::indicator:checked {{
    border: 5px solid {PRIMARY};
    background: {SURFACE};
}}

/* ---------- 分组 / 卡片 ---------- */
QGroupBox {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    margin-top: 11px;
    padding: 14px 14px 12px 14px;
    font-weight: 600;
    color: #334155;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    padding: 0 6px;
    background: {SURFACE};
    color: #334155;
}}
QFrame#card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 14px;
}}
QFrame#softCard {{
    background: {SURFACE_ALT};
    border: 1px solid #EEF2F7;
    border-radius: 12px;
}}

/* ---------- 列表 / 树 / 表格 ---------- */
QListWidget, QTreeWidget, QTableWidget, QListView, QTreeView, QTableView {{
    background: transparent;
    border: none;
    outline: 0;
    color: #334155;
    selection-background-color: {PRIMARY_SOFT};
    selection-color: {PRIMARY_HOVER};
}}
QListWidget::item, QTreeWidget::item {{
    border-radius: 8px;
    padding: 3px;
}}
QListWidget::item:hover, QTreeWidget::item:hover {{
    background: {SURFACE_HOVER};
}}
QListWidget::item:selected, QTreeWidget::item:selected {{
    background: {PRIMARY_SOFT};
    color: {PRIMARY_HOVER};
}}
QTreeWidget::branch {{
    background: transparent;
    border-image: none;
    image: none;
}}
QTreeWidget::branch:has-children:!has-siblings:closed,
QTreeWidget::branch:closed:has-children:has-siblings {{
    image: url({chevron_right});
}}
QTreeWidget::branch:open:has-children:!has-siblings,
QTreeWidget::branch:open:has-children:has-siblings {{
    image: url({chevron_down});
}}
QTableWidget {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    gridline-color: #EEF2F7;
    alternate-background-color: {SURFACE_ALT};
}}
QTableWidget::item {{
    padding: 6px 8px;
    border: none;
}}
QTableWidget::item:selected {{
    background: {PRIMARY_SOFT};
    color: {PRIMARY_HOVER};
}}
QHeaderView::section {{
    background: {SURFACE_ALT};
    color: {TEXT_MUTED};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 8px 10px;
    font-weight: 600;
}}
QTableCornerButton::section {{
    background: {SURFACE_ALT};
    border: none;
}}

/* ---------- 滚动条 ---------- */
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px 2px 2px 0;
}}
QScrollBar::handle:vertical {{
    background: #CBD5E1;
    border-radius: 4px;
    min-height: 32px;
}}
QScrollBar::handle:vertical:hover {{
    background: #94A3B8;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 0 2px 2px 2px;
}}
QScrollBar::handle:horizontal {{
    background: #CBD5E1;
    border-radius: 4px;
    min-width: 32px;
}}
QScrollBar::handle:horizontal:hover {{
    background: #94A3B8;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0;
    height: 0;
    background: none;
    border: none;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}
QAbstractScrollArea::corner {{
    background: transparent;
}}

/* ---------- 停靠面板 / 分隔条 ---------- */
QDockWidget {{
    background: {SURFACE};
    border: none;
    color: {TEXT};
}}
QMainWindow::separator {{
    width: 6px;
    height: 6px;
    background: transparent;
}}
QMainWindow::separator:hover {{
    background: #CBD5E1;
}}
QMainWindow::separator:pressed {{
    background: #94A3B8;
}}
QSplitter::handle {{
    background: {BORDER};
}}

/* ---------- 对话框按钮尺寸 ---------- */
QMessageBox QPushButton, QDialogButtonBox QPushButton {{
    min-width: 72px;
}}
"""


def apply_theme(app: QApplication | None = None) -> None:
    """应用全局调色板、字体与 QSS。"""
    app = app or QApplication.instance()
    if app is None:
        return
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BG))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Base, QColor(SURFACE))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(SURFACE_ALT))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Button, QColor(SURFACE))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#1E293B"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#F8FAFC"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(PRIMARY))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(TEXT_FAINT))
    palette.setColor(QPalette.ColorRole.Link, QColor(PRIMARY))
    palette.setColor(QPalette.ColorRole.Mid, QColor("#E2E8F0"))
    palette.setColor(QPalette.ColorRole.Dark, QColor("#CBD5E1"))
    palette.setColor(QPalette.ColorRole.Light, QColor(SURFACE))
    palette.setColor(QPalette.ColorRole.Midlight, QColor("#EEF2F7"))
    disabled = QPalette.ColorGroup.Disabled
    palette.setColor(disabled, QPalette.ColorRole.WindowText, QColor(TEXT_FAINT))
    palette.setColor(disabled, QPalette.ColorRole.Text, QColor(TEXT_FAINT))
    palette.setColor(disabled, QPalette.ColorRole.ButtonText, QColor("#B6C2D2"))
    palette.setColor(disabled, QPalette.ColorRole.Base, QColor(SURFACE_ALT))
    app.setPalette(palette)

    font = QFont("Microsoft YaHei", 9)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    app.setFont(font)
    app.setStyleSheet(build_stylesheet())


def set_variant(widget: QWidget, variant: str) -> None:
    """设置 QSS 动态属性 ``variant`` 并刷新样式。"""
    widget.setProperty("variant", variant)
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()
