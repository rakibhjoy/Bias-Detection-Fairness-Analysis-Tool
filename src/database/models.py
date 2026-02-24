"""
Database models and session management.
Uses SQLAlchemy with async support for PostgreSQL/SQLite.
"""

import os
from datetime import datetime
from typing import AsyncGenerator

from sqlalchemy import (
    Column, Integer, String, Float, Boolean, Text,
    DateTime, JSON, ForeignKey, create_engine,
)
from sqlalchemy.ext.asyncio import (
    AsyncSession, create_async_engine, async_sessionmaker,
)
from sqlalchemy.orm import DeclarativeBase, relationship

from ..config import settings


# =============================================================================
# Base Model
# =============================================================================

class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""
    pass


# =============================================================================
# Models
# =============================================================================

class User(Base):
    """User account model."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    email = Column(String(100), unique=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(100), nullable=True)
    is_active = Column(Boolean, default=True)
    is_admin = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    analyses = relationship("AnalysisRecord", back_populates="user")


class AnalysisRecord(Base):
    """Stores analysis history."""
    __tablename__ = "analysis_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    input_text = Column(Text, nullable=False)
    bias_score = Column(Float, nullable=False)
    fairness_score = Column(Float, nullable=False)
    toxicity_score = Column(Float, nullable=False)
    stereotype_strength = Column(Float, nullable=False)
    bias_counts = Column(JSON, nullable=True)
    category_scores = Column(JSON, nullable=True)
    detection_methods = Column(JSON, nullable=True)
    word_count = Column(Integer, default=0)
    sentence_count = Column(Integer, default=0)
    processing_time_ms = Column(Float, default=0.0)
    fairness_grade = Column(String(2), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    user = relationship("User", back_populates="analyses")
    bias_instances = relationship("BiasInstanceRecord", back_populates="analysis")


class BiasInstanceRecord(Base):
    """Individual bias instance records."""
    __tablename__ = "bias_instances"

    id = Column(Integer, primary_key=True, autoincrement=True)
    analysis_id = Column(Integer, ForeignKey("analysis_records.id"), nullable=False)
    text_span = Column(String(500), nullable=False)
    bias_type = Column(String(50), nullable=False)
    severity = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False)
    start_pos = Column(Integer, default=0)
    end_pos = Column(Integer, default=0)
    explanation = Column(Text, nullable=True)
    neutral_alternative = Column(String(500), nullable=True)
    detection_method = Column(String(50), nullable=True)

    # Relationships
    analysis = relationship("AnalysisRecord", back_populates="bias_instances")


# =============================================================================
# Database Engine & Session
# =============================================================================

engine = create_async_engine(
    settings.database_url,
    echo=settings.debug,
    future=True,
)

async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Dependency for FastAPI to get a database session."""
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_database():
    """Create all tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def drop_database():
    """Drop all tables (for testing)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
