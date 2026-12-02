"""Scan history: every analysis is saved, so a visitor can come back to it.

    Database  - SQLAlchemy 2.0 ORM. SQLite by default (a file in data/); set
                LABELLENS_DATABASE_URL to use another database, e.g.
                postgresql+psycopg://user:pass@host/labellens. Nothing below is
                SQLite-specific except the connection argument noted there.
    Ownership - there are no user accounts yet. The browser makes a random
                anonymous id once and sends it as the X-Client-Id header; each
                scan belongs to the id that made it, and every query filters
                by it, so one visitor can never see another's scans.
    Privacy   - photos are not stored, only the text read from them and the
                result.

The functions at the bottom are the only code that touches the database (a
"repository"): the HTTP layer calls them and never builds queries itself.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from labellens.utils import REPO_ROOT

DEFAULT_URL = f"sqlite:///{(REPO_ROOT / 'data' / 'labellens.db').as_posix()}"


class Base(DeclarativeBase):
    pass


class Scan(Base):
    __tablename__ = "scans"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    client_id: Mapped[str] = mapped_column(String(36), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True,
                                                 default=lambda: datetime.now(timezone.utc))
    kind: Mapped[str] = mapped_column(String(10))               # "photo" or "text"
    name: Mapped[str | None] = mapped_column(String(120))        # optional, set by the visitor
    status: Mapped[str] = mapped_column(String(20))              # "ok" or "could_not_read"
    nova_group: Mapped[int | None] = mapped_column(Integer)
    nutriscore_grade: Mapped[str | None] = mapped_column(String(1))
    ingredients_text: Mapped[str] = mapped_column(Text, default="")
    # The full API response, so a past scan can be shown exactly as it was.
    result_json: Mapped[str] = mapped_column(Text)
    nova_confidence: Mapped[float | None] = mapped_column(Float)


def make_engine(url: str | None = None) -> Engine:
    url = url or os.environ.get("LABELLENS_DATABASE_URL", DEFAULT_URL)
    if url.startswith("sqlite"):
        if url == "sqlite://":  # in-memory, for tests: one shared connection, or each would see an empty DB
            return create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
        path = url.removeprefix("sqlite:///")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # FastAPI runs plain `def` endpoints in a thread pool; SQLite's default
        # is to refuse a connection used from another thread.
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url, pool_pre_ping=True)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    # Tables are created if missing. A real deployment with schema changes
    # would use migrations (Alembic) instead; with one table this is enough.
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


# --- repository -----------------------------------------------------------------


def save_scan(session: Session, client_id: str, kind: str, result: dict) -> Scan:
    nova, nutri = result.get("nova") or {}, result.get("nutriscore") or {}
    scan = Scan(client_id=client_id, kind=kind, status=result["status"],
                nova_group=nova.get("group"), nova_confidence=nova.get("confidence"),
                nutriscore_grade=nutri.get("grade"), ingredients_text=result.get("ingredients_text") or "",
                result_json=json.dumps(result))
    session.add(scan)
    session.commit()
    return scan


def list_scans(session: Session, client_id: str, limit: int, offset: int) -> tuple[list[Scan], int]:
    """Newest first, one page at a time, plus the total for the pager."""
    mine = select(Scan).where(Scan.client_id == client_id)
    total = session.scalar(select(func.count()).select_from(mine.subquery())) or 0
    page = session.scalars(mine.order_by(Scan.created_at.desc(), Scan.id).limit(limit).offset(offset)).all()
    return list(page), total


def get_scan(session: Session, client_id: str, scan_id: str) -> Scan | None:
    """None if it does not exist OR belongs to someone else: the caller answers
    404 either way, so ids of other people's scans cannot be probed."""
    return session.scalar(select(Scan).where(Scan.id == scan_id, Scan.client_id == client_id))


def rename_scan(session: Session, scan: Scan, name: str | None) -> Scan:
    scan.name = name
    session.commit()
    return scan


def delete_scan(session: Session, scan: Scan) -> None:
    session.delete(scan)
    session.commit()
