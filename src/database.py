"""SQLite persistence layer for Careerly AI.

This module deliberately has no Streamlit dependency and performs no database
work at import time. Call ``initialize_database()`` from the application
startup sequence before using the CRUD functions.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

# Can be overridden for local development and isolated tests.
DB_NAME = os.getenv("CAREERLY_DB_PATH", "jobs_tracker.db")


def get_connection(db_path: str | os.PathLike[str] | None = None) -> sqlite3.Connection | None:
    """Open a SQLite connection.

    ``db_path`` is optional so callers can use the configured default while
    tests can point operations at a temporary database. Returns ``None`` on
    connection failure, preserving the existing module's return convention.
    """
    selected_path = str(db_path if db_path is not None else DB_NAME)

    try:
        if selected_path != ":memory:":
            Path(selected_path).expanduser().parent.mkdir(parents=True, exist_ok=True)

        connection = sqlite3.connect(selected_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection
    except (OSError, sqlite3.Error):
        logger.exception("Database connection failed for %s", selected_path)
        return None


def _create_applications_schema(cursor: sqlite3.Cursor) -> None:
    """Create the applications table and migrate older schemas safely."""
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS applications (
            job_id TEXT PRIMARY KEY,
            job_title TEXT NOT NULL,
            employer_name TEXT NOT NULL,
            job_city TEXT,
            job_apply_link TEXT,
            status TEXT NOT NULL,
            date_added TEXT,
            date_updated TEXT,
            job_description TEXT
        )
        """
    )

    # Older database files may predate the job_description field.
    columns = {
        row["name"]
        for row in cursor.execute("PRAGMA table_info(applications)").fetchall()
    }
    if "job_description" not in columns:
        cursor.execute("ALTER TABLE applications ADD COLUMN job_description TEXT")


def _create_profile_schema(cursor: sqlite3.Cursor) -> None:
    """Create the current single-profile table, retaining its existing schema."""
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS user_profile (
            id INTEGER PRIMARY KEY DEFAULT 1,
            name TEXT,
            email TEXT,
            phone TEXT,
            preferred_role TEXT,
            preferred_location TEXT,
            remote_preference TEXT,
            experience_level TEXT,
            notice_period TEXT,
            skills TEXT,
            preferred_salary TEXT,
            education TEXT,
            CHECK (id = 1)
        )
        """
    )


def _initialize_schema(
    *,
    db_path: str | os.PathLike[str] | None = None,
    applications: bool = True,
    profile: bool = True,
) -> bool:
    """Initialize selected tables in one transaction."""
    connection = get_connection(db_path)
    if connection is None:
        return False

    try:
        cursor = connection.cursor()
        if applications:
            _create_applications_schema(cursor)
        if profile:
            _create_profile_schema(cursor)
        connection.commit()
        return True
    except sqlite3.Error:
        connection.rollback()
        logger.exception("Database schema initialization failed")
        return False
    finally:
        connection.close()


def init_db(db_path: str | os.PathLike[str] | None = None) -> bool:
    """Create or migrate the applications table."""
    return _initialize_schema(db_path=db_path, applications=True, profile=False)


def init_profile_db(db_path: str | os.PathLike[str] | None = None) -> bool:
    """Create the user profile table."""
    return _initialize_schema(db_path=db_path, applications=False, profile=True)


def initialize_database(db_path: str | os.PathLike[str] | None = None) -> bool:
    """Create or migrate all tables required by the current application.

    This function is intentionally explicit and safe to call more than once.
    """
    return _initialize_schema(db_path=db_path, applications=True, profile=True)


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def save_job(
    job_id: str,
    title: str,
    employer: str,
    city: str | None,
    link: str | None,
    status: str = "Saved",
    description: str | None = None,
) -> bool:
    """Save a job, or refresh its details without overwriting its status."""
    connection = get_connection()
    if connection is None:
        return False

    try:
        cursor = connection.cursor()
        cursor.execute("SELECT 1 FROM applications WHERE job_id = ?", (job_id,))
        exists = cursor.fetchone() is not None
        now = _timestamp()

        if exists:
            cursor.execute(
                """
                UPDATE applications
                SET job_title = ?, employer_name = ?, job_city = ?,
                    job_apply_link = ?, job_description = ?, date_updated = ?
                WHERE job_id = ?
                """,
                (title, employer, city, link, description, now, job_id),
            )
        else:
            cursor.execute(
                """
                INSERT INTO applications (
                    job_id, job_title, employer_name, job_city, job_apply_link,
                    status, job_description, date_added, date_updated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, title, employer, city, link, status, description, now, now),
            )

        connection.commit()
        return True
    except sqlite3.Error:
        logger.exception("Failed to save job %s", job_id)
        return False
    finally:
        connection.close()


def get_all_applications() -> list[dict[str, Any]]:
    """Return all tracked applications, newest update first."""
    connection = get_connection()
    if connection is None:
        return []

    try:
        cursor = connection.cursor()
        cursor.execute("SELECT * FROM applications ORDER BY date_updated DESC")
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error:
        logger.exception("Failed to retrieve applications")
        return []
    finally:
        connection.close()


def update_application_status(job_id: str, new_status: str) -> bool:
    """Update an application's status and modification timestamp."""
    connection = get_connection()
    if connection is None:
        return False

    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            UPDATE applications
            SET status = ?, date_updated = ?
            WHERE job_id = ?
            """,
            (new_status, _timestamp(), job_id),
        )
        connection.commit()
        return True
    except sqlite3.Error:
        logger.exception("Failed to update application status for %s", job_id)
        return False
    finally:
        connection.close()


def delete_application(job_id: str) -> bool:
    """Delete a tracked application."""
    connection = get_connection()
    if connection is None:
        return False

    try:
        cursor = connection.cursor()
        cursor.execute("DELETE FROM applications WHERE job_id = ?", (job_id,))
        connection.commit()
        return True
    except sqlite3.Error:
        logger.exception("Failed to delete application %s", job_id)
        return False
    finally:
        connection.close()


def get_user_profile() -> dict[str, Any]:
    """Return the current application's profile, or an empty mapping."""
    connection = get_connection()
    if connection is None:
        return {}

    try:
        cursor = connection.cursor()
        cursor.execute("SELECT * FROM user_profile WHERE id = 1")
        row = cursor.fetchone()
        return dict(row) if row is not None else {}
    except sqlite3.Error:
        logger.exception("Failed to retrieve user profile")
        return {}
    finally:
        connection.close()


def save_user_profile(profile: Mapping[str, Any]) -> bool:
    """Insert or update the single profile supported by the current app."""
    connection = get_connection()
    if connection is None:
        return False

    values = (
        profile.get("name"),
        profile.get("email"),
        profile.get("phone"),
        profile.get("preferred_role"),
        profile.get("preferred_location"),
        profile.get("remote_preference"),
        profile.get("experience_level"),
        profile.get("notice_period"),
        profile.get("skills"),
        profile.get("preferred_salary"),
        profile.get("education"),
    )

    try:
        cursor = connection.cursor()
        cursor.execute("SELECT 1 FROM user_profile WHERE id = 1")
        exists = cursor.fetchone() is not None

        if exists:
            cursor.execute(
                """
                UPDATE user_profile SET
                    name = ?, email = ?, phone = ?, preferred_role = ?,
                    preferred_location = ?, remote_preference = ?,
                    experience_level = ?, notice_period = ?, skills = ?,
                    preferred_salary = ?, education = ?
                WHERE id = 1
                """,
                values,
            )
        else:
            cursor.execute(
                """
                INSERT INTO user_profile (
                    id, name, email, phone, preferred_role, preferred_location,
                    remote_preference, experience_level, notice_period, skills,
                    preferred_salary, education
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )

        connection.commit()
        return True
    except sqlite3.Error:
        logger.exception("Failed to save user profile")
        return False
    finally:
        connection.close()
