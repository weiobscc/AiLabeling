"""SQLAlchemy ORM 模型 —— 对应 SQLite 数据库表结构。"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, relationship

from backend.database import Base


class ProjectModel(Base):
    __tablename__ = "projects"

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = Column(String(255), unique=True, nullable=False, index=True)
    created_at: Mapped[str] = Column(String(30), default="")
    updated_at: Mapped[str] = Column(String(30), default="")
    source_folder: Mapped[str] = Column(String(1024), default="")
    settings_json: Mapped[str] = Column(Text, default="{}")

    labels: Mapped[List["LabelModel"]] = relationship(
        "LabelModel", back_populates="project", cascade="all, delete-orphan"
    )
    tools: Mapped[List["ToolModel"]] = relationship(
        "ToolModel", back_populates="project", cascade="all, delete-orphan"
    )
    samples: Mapped[List["SampleModel"]] = relationship(
        "SampleModel", back_populates="project", cascade="all, delete-orphan"
    )


class LabelModel(Base):
    __tablename__ = "labels"

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = Column(String(255), nullable=False)
    project_id: Mapped[int] = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)

    project: Mapped[ProjectModel] = relationship("ProjectModel", back_populates="labels")


class ToolModel(Base):
    __tablename__ = "tools"

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    tool_id: Mapped[str] = Column(String(100), nullable=False)
    position: Mapped[int] = Column(Integer, default=0)
    project_id: Mapped[int] = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)

    project: Mapped[ProjectModel] = relationship("ProjectModel", back_populates="tools")


class SampleModel(Base):
    __tablename__ = "samples"

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    sample_id: Mapped[str] = Column(String(1024), nullable=False, index=True)
    path: Mapped[str] = Column(String(1024), nullable=False)
    width: Mapped[int] = Column(Integer, default=0)
    height: Mapped[int] = Column(Integer, default=0)
    parent_id: Mapped[str] = Column(String(1024), default="")
    status: Mapped[str] = Column(String(50), default="pending")
    meta_json: Mapped[str] = Column(Text, default="{}")
    project_id: Mapped[int] = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)

    project: Mapped[ProjectModel] = relationship("ProjectModel", back_populates="samples")
    annotations: Mapped[List["AnnotationModel"]] = relationship(
        "AnnotationModel", back_populates="sample", cascade="all, delete-orphan"
    )


class AnnotationModel(Base):
    __tablename__ = "annotations"

    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)
    ann_id: Mapped[str] = Column(String(100), nullable=False, index=True)
    type: Mapped[str] = Column(String(50), default="rect")
    label: Mapped[str] = Column(String(255), default="object")
    coords_json: Mapped[str] = Column(Text, default="[]")
    producer: Mapped[str] = Column(String(255), default="manual")
    confidence: Mapped[Optional[float]] = Column(Float, nullable=True)
    locked: Mapped[bool] = Column(Integer, default=False)
    meta_json: Mapped[str] = Column(Text, default="{}")
    sample_id: Mapped[int] = Column(Integer, ForeignKey("samples.id"), nullable=False, index=True)

    sample: Mapped[SampleModel] = relationship("SampleModel", back_populates="annotations")