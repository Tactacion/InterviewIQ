"""Unit tests for modules/question_generator.py. The Gemini model is replaced by a stub."""
import pytest

from modules.question_generator import QuestionGenerator


class StubModel:
    def __init__(self, text=None, error=None):
        self.text, self.error = text, error

    def generate_content(self, prompt):
        if self.error:
            raise self.error
        return type("R", (), {"text": self.text})()


@pytest.fixture
def qg():
    return QuestionGenerator()


# --- response cleaning ----------------------------------------------------------------

def test_numbering_and_bullets_are_stripped(qg):
    raw = "1. What is a hash map and how does it work?\n- Describe eventual consistency please.\n  3) Why use queues here?"
    assert qg._process_response(raw) == [
        "What is a hash map and how does it work?",
        "Describe eventual consistency please.",
        "Why use queues here?",
    ]


def test_lines_of_ten_characters_or_fewer_are_dropped(qg):
    """Only lines longer than 10 characters count, so headers such as 'Questions:'
    (exactly 10) and leftover numbering are discarded."""
    assert qg._process_response("Questions:\n\n1.\nOK\nExplain consistent hashing.") == ["Explain consistent hashing."]


# --- generation with fallback ------------------------------------------------------------

def test_returns_first_five_generated_questions(qg):
    qg.model = StubModel("\n".join(f"{i}. Generated question number {i}?" for i in range(1, 8)))
    qs = qg.generate_questions("technical")
    assert qs == [f"Generated question number {i}?" for i in range(1, 6)]


def test_too_few_generated_questions_falls_back_to_defaults(qg):
    qg.model = StubModel("1. Only one question here?")
    assert qg.generate_questions("behavioral") == qg.default_questions["behavioral"]


def test_api_error_falls_back_to_defaults(qg):
    qg.model = StubModel(error=RuntimeError("quota"))
    assert qg.generate_questions("hr") == qg.default_questions["behavioral"]


# --- defaults -------------------------------------------------------------------------------

@pytest.mark.parametrize("alias, category", [("tech", "technical"), ("CODING", "technical"),
                                             ("design", "system_design"), ("hr", "behavioral"),
                                             ("unknown", "behavioral")])
def test_aliases_map_to_default_categories(qg, alias, category):
    assert qg._get_default_questions(alias) == qg.default_questions[category]


@pytest.mark.xfail(strict=True, reason="BUG: the alias map has no 'technical' or 'system_design' key, so "
                   "the canonical type names themselves fall through to the behavioral questions")
@pytest.mark.parametrize("name", ["technical", "system_design"])
def test_canonical_type_names_get_their_own_defaults(qg, name):
    assert qg._get_default_questions(name) == qg.default_questions[name]


def test_every_default_category_has_five_distinct_questions(qg):
    for questions in qg.default_questions.values():
        assert len(questions) == 5 == len(set(questions))


def test_prompt_is_type_specific_with_generic_fallback(qg):
    assert "software engineering" in qg._create_prompt("Technical")
    assert qg._create_prompt("sales").endswith("for a sales interview.")
