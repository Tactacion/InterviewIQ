"""Unit tests for modules/interview_manager.py.

The manager is built without its constructor (which connects to MongoDB and
starts the camera-based behaviour analyser). A file-backed DatabaseManager and a
stub question generator are injected instead, so the session lifecycle and
answer scoring run for real.
"""
from datetime import datetime

import pytest

from database import db_manager
from modules import interview_manager as im_mod
from modules.interview_manager import InterviewManager

QUESTIONS = ["Explain how database indexing improves query speed",
             "Describe a time you resolved a team conflict"]


class StubQuestions:
    def generate_questions(self, interview_type):
        return list(QUESTIONS)


@pytest.fixture
def mgr(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(db_manager, "MongoClient", lambda *a, **k: (_ for _ in ()).throw(ConnectionError()))
    m = InterviewManager.__new__(InterviewManager)
    m.db = db_manager.DatabaseManager()
    m.question_generator = StubQuestions()
    m.active_sessions = {}
    return m


# --- answer scoring ----------------------------------------------------------------------

@pytest.mark.parametrize("words, score", [(1, 0.3), (9, 0.3), (10, 0.6), (29, 0.6), (30, 0.9)])
def test_completeness_by_word_count(mgr, words, score):
    assert mgr._calculate_completeness(" ".join(["w"] * words)) == score


def test_relevance_is_share_of_question_words_used(mgr):
    """Question words {why, use, indexes}; the answer uses 'use' and 'indexes' -> 2/3."""
    assert mgr._calculate_relevance("we use indexes", "Why use indexes") == pytest.approx(2 / 3)


@pytest.mark.xfail(strict=True, raises=ZeroDivisionError, reason="BUG: an empty question divides by zero")
def test_relevance_with_empty_question(mgr):
    mgr._calculate_relevance("anything", "")


def test_clarity_bands(mgr):
    assert mgr._calculate_clarity(" ".join(["w"] * 30)) == 0.5          # one 30-word sentence
    assert mgr._calculate_clarity("Short one") == 0.6                    # 2 words
    assert mgr._calculate_clarity(" ".join(["w"] * 12)) == 0.9


@pytest.mark.xfail(strict=True, reason="BUG: answer.split('.') leaves an empty string after the final "
                   "period, which counts as a sentence and drags the average down: two 6-word "
                   "sentences average 4 words and are scored 'too short'")
def test_clarity_ignores_the_empty_piece_after_the_last_period(mgr):
    assert mgr._calculate_clarity("I built the API with Flask. I tested it with pytest daily.") == 0.9


def test_feedback_for_a_strong_answer(mgr):
    """30+ words, ~15 words per sentence (no trailing period) and every question word used."""
    answer = ("Database indexing improves query speed because an index lets the engine find matching rows quickly. "
              "Without one the engine must scan the whole table which gets slow for large tables")
    assert mgr._generate_feedback(answer, "database indexing query speed") == \
        "Good answer! You've addressed the question well."


def test_feedback_lists_every_weakness(mgr):
    fb = mgr._generate_feedback("no", "Explain database indexing")
    assert "more detail" in fb and "focus more directly" in fb and "restructuring" in fb


# --- overall score -------------------------------------------------------------------------

def test_overall_performance_hand_computed(mgr):
    """behaviour 1.0 and answers 0.5 -> 0.4*1.0 + 0.6*0.5 = 0.7 -> 70.0."""
    metrics = {"behavioral": {"smile": 1, "eye_contact": 1, "posture": 1},
               "answers": {"completeness": 0.5, "relevance": 0.5, "clarity": 0.5}}
    assert mgr._calculate_overall_performance(metrics) == 70.0


# --- session lifecycle -----------------------------------------------------------------------

def test_full_session_lifecycle(mgr):
    sid = mgr.create_session("technical")
    assert mgr.active_sessions[sid]["questions"] == QUESTIONS
    mgr.add_frame_metrics(sid, {"smile_intensity": 0.5, "eye_contact": "Maintaining Eye Contact", "posture": "Upright Posture"})
    ev = mgr.evaluate_answer("Indexes let the database find rows quickly.", 0, sid)
    assert set(ev) == {"completeness", "relevance", "clarity", "feedback"}
    summary = mgr.end_session(sid)
    assert summary["answer_metrics"]["questions_answered"] == 1
    assert summary["behavioral_metrics"]["eye_contact_percentage"] == 100.0
    assert sid not in mgr.active_sessions
    assert mgr.db.get_session_data(sid)["status"] == "completed"


def test_completing_a_session_with_zero_answers(mgr):
    """No answers and no frames must give zeros, not a division error."""
    sid = mgr.create_session("hr")
    s = mgr.end_session(sid)
    assert s["answer_metrics"] == {"questions_answered": 0, "average_completeness": 0,
                                   "average_relevance": 0, "average_clarity": 0}
    assert s["overall_performance"] == 0.0


def test_operations_on_unknown_or_ended_sessions_raise(mgr):
    sid = mgr.create_session("hr")
    mgr.end_session(sid)
    for call in (lambda: mgr.end_session(sid), lambda: mgr.add_frame_metrics(sid, {}),
                 lambda: mgr.evaluate_answer("x", 0, sid)):
        with pytest.raises(ValueError, match="not found"):
            call()


@pytest.mark.xfail(strict=True, reason="BUG: session ids are the current time to the second, so two "
                   "sessions started in the same second share an id and the first is overwritten")
def test_two_sessions_in_the_same_second_get_distinct_ids(mgr, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 1, 12, 0, 0)
    monkeypatch.setattr(im_mod, "datetime", Clock)
    assert mgr.create_session("hr") != mgr.create_session("technical")
