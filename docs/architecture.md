# AiLabeling 架构文档

## 1. 项目概述

AiLabeling 是一个**前后端分离**的图片标注工具，用于 YOLO 目标检测数据集的半自动标注与导出。

- **后端**：FastAPI REST API + SQLite 持久化
- **前端**：PyQt6 桌面客户端
- **通信**：HTTP (httpx)，`http://127.0.0.1:8100`

---

## 2. 目录结构

```
AiLabeling/
│
├── backend/                          # FastAPI 后端
│   ├── main.py                       # 入口：创建 FastAPI app，挂载路由
│   ├── database.py                   # SQLAlchemy 引擎 + SessionLocal
│   ├── models.py                     # ORM 模型（5 张表）
│   ├── schemas.py                    # Pydantic 请求/响应模型
│   ├── tools_registry.py             # ★ 工具定义 —— 单一数据源
│   ├── routers/
│   │   ├── projects.py               # 项目 CRUD + 标签 + 工具配置
│   │   ├── samples.py                # 样本扫描/列表/更新/删除
│   │   ├── detection.py             # YOLO 推理 API
│   │   ├── export.py                 # YOLO 数据集导出
│   │   └── tools.py                  # 工具注册表 API
│   └── services/                     # 业务逻辑层（预留）
│
├── frontend/                         # PyQt6 前端
│   ├── main.py                       # 入口：QApplication + MainWindow
│   ├── api_client.py                 # ★ httpx HTTP 客户端
│   ├── schema.py                     # Python dataclass（Sample, Annotation）
│   ├── session.py                    # ★ RuntimeSession（缓存 + API 代理）
│   ├── project_manager.py            # 项目 CRUD 代理
│   ├── tools_registry.py             # 工具缓存（启动时从后端同步）
│   ├── ui/
│   │   ├── main/
│   │   │   ├── main_window.py        # ★ 主窗口：菜单、流程编排
│   │   │   ├── project_menu.py       # 项目菜单栏
│   │   │   └── project_dialog.py     # 新建/选择项目对话框
│   │   ├── parts/
│   │   │   └── flow_workspace.py     # ★ 工作台：管理工具页切换
│   │   ├── common/
│   │   │   ├── tool_panel.py         # 工具选择面板（网格视图）
│   │   │   ├── tool_flow_view.py     # 流程节点视图
│   │   │   └── tool_base_window.py   # 工具页基类
│   │   └── tools/
│   │       ├── image_canvas.py       # 图片画布（QGraphicsView）
│   │       ├── sample_strip.py       # 缩略图导航条
│   │       ├── view_common.py        # 预览公共组件
│   │       ├── workbench.py          # 工作台基类
│   │       ├── annotate_page.py      # ★ 矩形框标注页
│   │       ├── detect_page.py        # YOLO 检测页
│   │       └── export_page.py        # 导出页
│
├── envmanger/                        # 依赖环境管理
│   ├── envmanger.py                  # 统一入口：解析/检查/安装依赖环境
│   ├── common/                       # 公共环境（后端基础依赖）
│   ├── ui/                           # 界面环境（PyQt6 界面依赖）
│   ├── cuda/                         # CUDA 环境（GPU 运行时）
│   └── others/                       # 其他工具环境（yolo / paddleocr，仅含公共依赖外的部分）
│
├── tests/
│   └── test_e2e.py                   # 端到端自动测试（68 条用例）
│
├── docs/
│   └── architecture.md               # 本文档
```

---

## 3. 数据库设计

### 3.1 ER 关系

```
┌──────────────┐
│   projects   │
│  id (PK)     │
│  name        │
│  source_folder│
│  settings_json│
└──────┬───────┘
       │
       │ 1──n ┌──────────────┐
       ├─────│    tools     │   工具流程配置
       │     │  tool_id     │
       │     │  position    │
       │     └──────────────┘
       │
       │ 1──n ┌──────────────┐
       ├─────│   labels     │   标签类别
       │     │  name        │
       │     └──────────────┘
       │
       │ 1──n ┌──────────────┐
       └─────│   samples    │   每个图片
             │  sample_id   │
             │  path        │
             │  width/height│
             │  status      │
             └──────┬───────┘
                    │ 1──n
                    │  ┌────────────────┐
                    └──│  annotations   │
                       │  ann_id (UK)   │
                       │  type          │  rect / poly / obb
                       │  label         │  类别名
                       │  coords_json   │  JSON 坐标数组
                       │  producer      │  manual / auto:yolo_detect
                       │  confidence    │  置信度
                       │  locked        │  是否锁定
                       └────────────────┘
```

### 3.2 关键字段说明

| 字段 | 说明 |
|------|------|
| `annotations.producer` | 标注来源：`"manual"` = 人工，`"auto:yolo_detect"` = YOLO 检测 |
| `annotations.locked` | 自动标注锁定标记，防止误删 |
| `samples.status` | `pending` / `labeled` / `reviewed` |
| `tools.position` | 工具在流程面板中的排序位置 |

---

## 4. 核心设计原则

| 原则 | 实现 |
|------|------|
| **单一数据源** | 工具定义仅在 `backend/tools_registry.py`，前端通过 API 同步，内置 fallback |
| **数据持久化** | 所有数据落库 SQLite，前后端通过 HTTP API 交换，不共享内存 |
| **离线降级** | 前端 `tools_registry.py` 含完整默认数据，后端离线时仍可启动 |
| **标注溯源** | `Annotation.producer` 区分来源，可批量清除自动标注 |
| **缓存层** | `RuntimeSession` 维护 `List[Sample]` 内存副本，关键写操作同时更新缓存和后端 |

---

## 5. API 路由表

### 5.1 健康检查

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/health` | 返回 `{"status":"ok"}` |

### 5.2 项目管理

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/projects` | 列出所有项目 |
| POST | `/api/projects` | 创建项目 `{"name":"..."}` |
| GET | `/api/projects/{id}` | 获取项目详情 |
| PUT | `/api/projects/{id}` | 更新项目 `{name, tools, settings}` |
| DELETE | `/api/projects/{id}` | 删除项目（级联） |
| GET | `/api/projects/{id}/labels` | 获取项目标签列表 |
| POST | `/api/projects/{id}/labels` | 添加标签 |

### 5.3 样本管理

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/projects/{id}/samples` | 列出样本（支持 ?status= 过滤） |
| POST | `/api/projects/{id}/samples/scan` | 扫描文件夹入库 |
| POST | `/api/projects/{id}/samples/batch` | 批量添加样本 |
| GET | `/api/samples/{id}` | 获取单个样本（含标注） |
| PUT | `/api/samples/{id}` | 更新样本 `{width, height, status}` |
| DELETE | `/api/samples/{id}` | 删除样本 |

### 5.4 标注管理

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/samples/{id}/annotations` | 列出样本的标注 |
| POST | `/api/samples/{id}/annotations` | 创建标注 `{label, coords, type}` |
| DELETE | `/api/annotations/{ann_id}` | 删除单个标注 |
| DELETE | `/api/samples/{id}/annotations/clear` | 清空样本标注（支持 ?producer=） |

### 5.5 检测

| 方法 | 路由 | 说明 |
|------|------|------|
| POST | `/api/detection/run` | 运行检测 `{tool_id, model, conf, sample_ids}` |
| POST | `/api/detection/clear` | 清除检测结果 |

### 5.6 导出

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/export/preview/{project_id}` | 预览导出统计 |
| POST | `/api/export/yolo` | 导出 YOLO 格式 `{project_id, output_dir, include_auto, copy_images}` |

### 5.7 工具注册表

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/tools/groups` | 获取工具分组列表 |
| GET | `/api/tools/registry` | 获取完整工具注册表 |
| GET | `/api/tools/{tool_id}` | 获取单个工具定义 |

---

## 6. 前后端交互流程

```
前端 (PyQt6)                         后端 (FastAPI)                     SQLite
     │                                    │                               │
     │  tools_registry.init_from_api()    │                               │
     │ ─────────────────────────────────> │                               │
     │ <──── 工具注册表 JSON ───────────── │                               │
     │                                    │                               │
     │  ProjectManager.create_project()   │                               │
     │ ─────────────────────────────────> │                               │
     │                                    │ ── INSERT INTO projects      │
     │ <──── 项目对象 ─────────────────── │                               │
     │                                    │                               │
     │  session.load_folder(folder)       │                               │
     │ ─────────────────────────────────> │                               │
     │                                    │ ── 扫描目录                   │
     │                                    │ ── INSERT INTO samples        │
     │ <──── 样本列表 ─────────────────── │                               │
     │                                    │                               │
     │  session.add_manual(rect)          │                               │
     │ ─────────────────────────────────> │                               │
     │                                    │ ── INSERT INTO annotations    │
     │                                    │ ── UPDATE samples.status      │
     │ <──── 标注对象 ─────────────────── │                               │
     │                                    │                               │
     │  session.delete_annotation(id)     │                               │
     │ ─────────────────────────────────> │                               │
     │                                    │ ── DELETE FROM annotations    │
     │                                    │ ── UPDATE samples.status      │
     │ <──── 确认 ─────────────────────── │                               │
     │                                    │                               │
     │  api.run_detection(...)            │                               │
     │ ─────────────────────────────────> │                               │
     │                                    │ ── mock YOLO 推理             │
     │                                    │ ── INSERT INTO annotations    │
     │ <──── 检测结果 ─────────────────── │                               │
     │                                    │                               │
     │  api.export_yolo(...)              │                               │
     │ ─────────────────────────────────> │                               │
     │                                    │ ── SELECT samples + annotations│
     │                                    │ ── 写入 .txt + data.yaml      │
     │ <──── 导出状态 ─────────────────── │                               │
```

---

## 7. 工具注册表结构

每个工具定义包含以下字段：

```json
{
  "id": "rect_label",
  "name": "矩形框标注",
  "group": "通用工具",
  "category": "基础标注",
  "kind": "annotate",
  "description": "拖拽绘制矩形标注框"
}
```

**kind 分类**：
| kind | 含义 | 典型工具 |
|------|------|---------|
| `source` | 数据源 | image_loader |
| `annotate` | 人工标注 | rect_label, polygon_label |
| `infer` | AI 推理 | yolo_detect, yolo_segment |
| `export` | 导出 | export_yolo |
| `process` | 基础框架 | tool_base, yolo_engine |

---

## 8. RuntimeSession 数据流

```
┌─────────────────────────────────────────────┐
│              RuntimeSession                   │
│                                               │
│  ┌─────────────────────────────────┐         │
│  │      samples: List[Sample]      │ ← 内存缓存│
│  │      _index_by_path: dict      │ ← path→下标│
│  │      _db_id_to_index: dict     │ ← db_id→下标│
│  └──────────────┬──────────────────┘         │
│                 │                              │
│  ┌──────────────▼──────────────────┐         │
│  │  add_manual()                    │         │
│  │  delete_annotation()             │         │
│  │    ├── 1. 更新内存缓存            │         │
│  │    └── 2. 调用 API 写后端        │         │
│  └─────────────────────────────────┘         │
│                                               │
│  ┌─────────────────────────────────┐         │
│  │  add_auto()                     │         │
│  │    └── 直接写入内存缓存           │         │
│  │     (后端已在 detection 时写入)   │         │
│  └─────────────────────────────────┘         │
└─────────────────────────────────────────────┘
```

---

## 9. 启动与运行

### 9.1 依赖安装（统一由 envmanger 管理）

后端启动时调用 `ensure_environment("common")`，前端启动时调用 `ensure_environment(["common", "ui"])`。每个环境子文件夹各自维护独立的 `site-packages/` 目录：依赖通过 `pip install --target <环境目录>/site-packages` 安装，互不覆盖，避免版本冲突；启动时由 `envmanger.py` 把对应目录加入 `sys.path`。缺失依赖会自动安装（可设 `ENVMANGER_AUTO_INSTALL=0` 关闭）。

```powershell
cd d:\Projects\AiLabeling
python -m envmanger list                 # 查看所有环境
python -m envmanger check common ui      # 检查依赖
python -m envmanger install others/yolo  # 安装 YOLO 工具依赖
```

> 不需要项目级 `.venv`，直接使用 Python 3.14 解释器即可（依赖包按 3.14 编译安装在各环境目录中）。

### 9.2 启动后端

```powershell
python -m backend.main --host 127.0.0.1 --port 8100 --reload
```

### 9.3 启动前端

```powershell
python -m frontend.main
```

### 9.4 运行端到端测试

```powershell
python tests\test_e2e.py
```

---

## 10. 完整使用流程

```
步骤1: 启动后端
  python -m backend.main --host 127.0.0.1 --port 8100 --reload

步骤2: 启动前端
  python -m frontend.main

步骤3: 新建项目
  对话框 → "新建项目" → 输入名称 → 选择图片文件夹
  → 后端扫描文件夹，每个图片入库为一条 Sample

步骤4: 添加工具到流程
  点击 "+" → ToolPanel 弹出 → 选择工具
  "矩形框标注" | "目标检测" | "生成数据集"
  → 工具以节点形式添加到右侧流程面板

步骤5: 人工标注
  点击 "矩形框标注" 节点 → 进入 AnnotatePage
  → 在图片上拖拽画矩形框
  → 每次松手触发 session.add_manual() → POST API 写入后端

步骤6: 自动检测
  点击 "目标检测" 节点 → 设置模型/置信度 → "运行检测"
  → 后端 mock YOLO 生成自动标注（producer=auto:yolo_detect:mock）
  → 前端刷新显示检测框

步骤7: 导出数据集
  点击 "生成数据集" 节点 → 预览标注统计 → "导出"
  → 生成 YOLO 格式：
      output/
      ├── images/
      ├── labels/*.txt     (<cls_id> <cx> <cy> <w> <h>)
      └── data.yaml
```