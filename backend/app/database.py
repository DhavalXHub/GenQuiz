"""
database.py — Async SQLite engine and session factory for GenQuiz FastAPI backend.

Uses SQLAlchemy 2.0 async API with aiosqlite driver. WAL mode is enabled for
concurrent reads during active inference. Tables are created on startup.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from .config import settings


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""
    pass


_connect_args = {}
if settings.database_url.startswith("sqlite"):
    _connect_args = {
        "check_same_thread": False,
        # Enable WAL mode for concurrent reads alongside active writes.
        "timeout": 20,
    }

# Single async engine — reused across the application lifetime.
_engine = create_async_engine(
    settings.database_url,
    echo=False,
    connect_args=_connect_args,
)

# Session factory — yields short-lived sessions per request.
AsyncSessionLocal = async_sessionmaker(
    bind=_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
    autocommit=False,
)


async def enable_wal_mode() -> None:
    """Runs PRAGMA journal_mode=WAL on SQLite; no-op on PostgreSQL/MySQL."""
    if not settings.database_url.startswith("sqlite"):
        return
    from sqlalchemy import text
    async with _engine.begin() as conn:
        await conn.execute(text("PRAGMA journal_mode=WAL"))
        await conn.execute(text("PRAGMA foreign_keys=ON"))


async def create_tables() -> None:
    """Creates all tables defined in ORM models (idempotent)."""
    # Import models here so they register on Base.metadata before create_all.
    from . import models  # noqa: F401
    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db() -> AsyncSession:  # type: ignore[misc]
    """FastAPI dependency — yields a database session per request."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
