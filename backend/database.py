"""SQLite 数据库连接与会话管理。"""
from __future__ import annotations

import os

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BACKEND_DIR, "data", "ailabeling.db")

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _migrate_columns() -> None:
    """为旧版本数据库补充新增字段（SQLite 轻量迁移）。"""
    additions = {
        "projects": {
            "root_dir": "VARCHAR(1024) DEFAULT ''",
            "task_type": "VARCHAR(50) DEFAULT 'yolo_detect'",
            "pipeline_json": "TEXT DEFAULT '{\"nodes\": []}'",
        },
        "annotations": {
            "text": "VARCHAR(4096) DEFAULT ''",
            "branch_id": "VARCHAR(100) DEFAULT 'default'",
            "annotation_set_id": "VARCHAR(100) DEFAULT 'default'",
        },
        "jobs": {
            "log_json": "TEXT DEFAULT '[]'",
            "result_json": "TEXT DEFAULT '{}'",
        },
    }
    with engine.begin() as conn:
        insp = inspect(conn)
        tables = set(insp.get_table_names())
        for table, cols in additions.items():
            if table not in tables:
                continue
            existing = {c["name"] for c in insp.get_columns(table)}
            for name, ddl in cols.items():
                if name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))


def _migrate_indexes() -> None:
    """补齐大数据集查询所需索引（含 ann_id 唯一索引）。"""
    with engine.begin() as conn:
        insp = inspect(conn)
        tables = set(insp.get_table_names())
        if "samples" in tables:
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_samples_project_id ON samples (project_id)"
            ))
        if "annotations" in tables:
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_annotations_sample_id ON annotations (sample_id)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_annotations_branch_id ON annotations (branch_id)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_annotations_annotation_set_id"
                " ON annotations (annotation_set_id)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_annotations_sample_branch"
                " ON annotations (sample_id, branch_id)"
            ))
            indexes = {ix["name"]: ix for ix in insp.get_indexes("annotations")}
            existing = indexes.get("ix_annotations_ann_id")
            if existing is not None and not existing.get("unique"):
                conn.execute(text("DROP INDEX ix_annotations_ann_id"))
                existing = None
            if existing is None:
                try:
                    conn.execute(text(
                        "CREATE UNIQUE INDEX IF NOT EXISTS ix_annotations_ann_id"
                        " ON annotations (ann_id)"
                    ))
                except Exception:  # noqa: BLE001 - 旧库存在重复 ann_id 时去重后再建
                    conn.execute(text(
                        "UPDATE annotations SET ann_id = ann_id || '-' || id"
                        " WHERE id NOT IN (SELECT MIN(id) FROM annotations GROUP BY ann_id)"
                    ))
                    conn.execute(text(
                        "CREATE UNIQUE INDEX IF NOT EXISTS ix_annotations_ann_id"
                        " ON annotations (ann_id)"
                    ))


def init_db():
    Base.metadata.create_all(bind=engine)
    _migrate_columns()
    _migrate_indexes()
