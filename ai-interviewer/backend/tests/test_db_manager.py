"""Unit tests for database/db_manager.py using its file-based fallback.

MongoClient is replaced so the constructor fails fast and takes the documented
fallback path. Storage paths are relative to the working directory, so every
test runs inside tmp_path.
"""
import pytest

from database import db_manager


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def no_mongo(*a, **k):
        raise ConnectionError("no MongoDB in unit tests")
    monkeypatch.setattr(db_manager, "MongoClient", no_mongo)
    return db_manager.DatabaseManager()


def test_falls_back_to_files_when_mongo_is_unavailable(db, tmp_path):
    assert db.client is None
    for d in ("sessions", "metrics", "answers"):
        assert (tmp_path / "data" / d).is_dir()


def test_session_round_trip(db):
    db.save_session("s1", {"session_id": "s1", "status": "active"})
    assert db.get_session_data("s1") == {"session_id": "s1", "status": "active"}


def test_missing_session_returns_none(db):
    assert db.get_session_data("nope") is None


def test_update_merges_into_existing_session(db):
    db.save_session("s1", {"session_id": "s1", "status": "active", "type": "hr"})
    db.update_session("s1", {"status": "completed"})
    assert db.get_session_data("s1") == {"session_id": "s1", "status": "completed", "type": "hr"}


def test_metrics_and_answers_are_appended_and_tagged(db):
    db.save_frame_metrics("s1", {"smile_intensity": 0.1})
    db.save_frame_metrics("s1", {"smile_intensity": 0.2})
    db.save_answer("s1", {"question_id": 0, "answer": "x"})
    metrics = db.get_session_metrics("s1")
    assert [m["smile_intensity"] for m in metrics] == [0.1, 0.2]
    assert all(m["session_id"] == "s1" and "timestamp" in m for m in metrics)
    assert db.get_session_answers("s1") == [{"question_id": 0, "answer": "x", "session_id": "s1"}]


def test_reads_for_unknown_session_are_empty(db):
    assert db.get_session_metrics("x") == [] and db.get_session_answers("x") == []
