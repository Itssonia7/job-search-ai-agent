"""Shared pytest fixtures for Careerly AI tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import database


@pytest.fixture

def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point database operations at a fresh, initialized temporary SQLite DB.

    The fixture patches the module-level DB_NAME used by the current SQLite
    persistence layer. The real jobs_tracker.db is never opened or modified.
    """
    database_path = tmp_path / "careerly_test.db"
    monkeypatch.setattr(database, "DB_NAME", str(database_path))

    initialized = database.initialize_database()
    assert initialized is True, "Could not initialize the temporary test database"

    return database_path
