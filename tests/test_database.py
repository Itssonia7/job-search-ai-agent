"""Tests for Careerly AI's SQLite persistence layer."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from src import database


@pytest.mark.parametrize("initializer", [database.init_db, database.init_profile_db, database.initialize_database])
def test_schema_initializers_are_repeatable(tmp_path: Path, initializer) -> None:
    """Running a schema initializer more than once should be safe."""
    database_path = tmp_path / "repeatable.db"

    assert initializer(database_path) is True
    assert initializer(database_path) is True


def test_initialize_database_creates_required_tables(tmp_path: Path) -> None:
    database_path = tmp_path / "schema.db"

    assert database.initialize_database(database_path) is True

    with sqlite3.connect(database_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }

    assert {"applications", "user_profile"}.issubset(tables)


def test_init_db_adds_job_description_to_legacy_schema(tmp_path: Path) -> None:
    """Existing databases should be migrated without losing the old table."""
    database_path = tmp_path / "legacy.db"

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE applications (
                job_id TEXT PRIMARY KEY,
                job_title TEXT NOT NULL,
                employer_name TEXT NOT NULL,
                job_city TEXT,
                job_apply_link TEXT,
                status TEXT NOT NULL,
                date_added TEXT,
                date_updated TEXT
            )
            """
        )
        connection.execute(
            """
            INSERT INTO applications (
                job_id, job_title, employer_name, status
            ) VALUES (?, ?, ?, ?)
            """,
            ("legacy-job", "Backend Engineer", "Example Labs", "Saved"),
        )

    assert database.init_db(database_path) is True

    with sqlite3.connect(database_path) as connection:
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(applications)").fetchall()
        }
        existing_job = connection.execute(
            "SELECT job_title FROM applications WHERE job_id = ?",
            ("legacy-job",),
        ).fetchone()

    assert "job_description" in columns
    assert existing_job == ("Backend Engineer",)


def test_importing_database_module_has_no_filesystem_side_effect(tmp_path: Path) -> None:
    """A fresh import must not create the configured SQLite database."""
    project_root = Path(__file__).resolve().parents[1]
    database_path = tmp_path / "must_not_be_created.db"

    environment = os.environ.copy()
    environment["CAREERLY_DB_PATH"] = str(database_path)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(project_root), environment.get("PYTHONPATH", "")])
    )

    subprocess.run(
        [sys.executable, "-c", "import src.database"],
        cwd=project_root,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    assert not database_path.exists()


def test_get_user_profile_returns_empty_mapping_for_new_database(isolated_database: Path) -> None:
    assert database.get_user_profile() == {}


def test_save_and_retrieve_job(isolated_database: Path) -> None:
    result = database.save_job(
        job_id="test-job-001",
        title="Software Engineer",
        employer="Example Labs",
        city="Pune",
        link="https://example.com/jobs/1",
        status="Saved",
        description="Python, FastAPI and PostgreSQL experience required.",
    )

    assert result is True

    applications = database.get_all_applications()
    assert len(applications) == 1
    assert applications[0]["job_id"] == "test-job-001"
    assert applications[0]["job_title"] == "Software Engineer"
    assert applications[0]["employer_name"] == "Example Labs"
    assert applications[0]["job_description"] == (
        "Python, FastAPI and PostgreSQL experience required."
    )
    assert applications[0]["status"] == "Saved"


def test_saving_existing_job_refreshes_details_without_resetting_status(
    isolated_database: Path,
) -> None:
    assert database.save_job(
        "test-job-002", "Junior Developer", "First Co", "Mumbai",
        "https://example.com/old", status="Applied", description="Old description"
    )

    assert database.save_job(
        "test-job-002", "Backend Developer", "Second Co", "Pune",
        "https://example.com/new", status="Saved", description="New description"
    )

    applications = database.get_all_applications()
    assert len(applications) == 1
    assert applications[0]["job_title"] == "Backend Developer"
    assert applications[0]["employer_name"] == "Second Co"
    assert applications[0]["job_apply_link"] == "https://example.com/new"
    assert applications[0]["job_description"] == "New description"
    # Refreshing job details must not reset an application already marked Applied.
    assert applications[0]["status"] == "Applied"


def test_update_application_status(isolated_database: Path) -> None:
    assert database.save_job(
        "test-job-003", "Data Analyst", "Data Co", "Remote",
        "https://example.com/data", status="Saved"
    )

    assert database.update_application_status("test-job-003", "Interview") is True

    applications = database.get_all_applications()
    assert applications[0]["status"] == "Interview"
    assert applications[0]["date_updated"]


def test_delete_application(isolated_database: Path) -> None:
    assert database.save_job(
        "test-job-004", "QA Engineer", "Quality Co", "Pune",
        "https://example.com/qa"
    )
    assert database.delete_application("test-job-004") is True
    assert database.get_all_applications() == []


def test_save_and_retrieve_user_profile(isolated_database: Path) -> None:
    profile = {
        "name": "Test Candidate",
        "email": "candidate@example.com",
        "phone": "9999999999",
        "preferred_role": "Backend Engineer",
        "preferred_location": "Pune",
        "remote_preference": "Hybrid",
        "experience_level": "Entry",
        "notice_period": "30 days",
        "skills": "Python, FastAPI, PostgreSQL",
        "preferred_salary": "8 LPA",
        "education": "B.Tech Computer Science",
    }

    assert database.save_user_profile(profile) is True

    saved_profile = database.get_user_profile()
    assert saved_profile["name"] == "Test Candidate"
    assert saved_profile["email"] == "candidate@example.com"
    assert saved_profile["notice_period"] == "30 days"
    assert saved_profile["skills"] == "Python, FastAPI, PostgreSQL"


def test_saving_profile_updates_existing_profile(isolated_database: Path) -> None:
    assert database.save_user_profile({"name": "First Name", "preferred_role": "Developer"})
    assert database.save_user_profile({"name": "Updated Name", "preferred_role": "Backend Engineer"})

    saved_profile = database.get_user_profile()
    assert saved_profile["name"] == "Updated Name"
    assert saved_profile["preferred_role"] == "Backend Engineer"

    with sqlite3.connect(isolated_database) as connection:
        row_count = connection.execute("SELECT COUNT(*) FROM user_profile").fetchone()[0]

    assert row_count == 1
