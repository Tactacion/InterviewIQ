"""Unit tests for the text-similarity scoring in modules/evaluation_module.py.

Importing the module loads a sentence-transformer model, and the import also
configures Gemini. Both happen offline; the whole file is skipped if the model
isn't cached locally.
"""
import pytest

try:
    from modules import evaluation_module as ev
except Exception as exc:  # model not cached / dependency missing
    pytest.skip(f"evaluation_module not importable offline: {exc}", allow_module_level=True)


# --- jaccard --------------------------------------------------------------------------

def test_jaccard_identical_and_disjoint():
    assert ev.jaccard_similarity("a b c", "a b c") == 1.0
    assert ev.jaccard_similarity("a b", "c d") == 0.0


def test_jaccard_is_case_insensitive_and_set_based():
    """'The the' and 'THE' are the same single token."""
    assert ev.jaccard_similarity("The the", "THE") == 1.0


def test_jaccard_hand_computed():
    """{a,b,c} vs {b,c,d}: |{b,c}| / |{a,b,c,d}| = 2/4."""
    assert ev.jaccard_similarity("a b c", "b c d") == 0.5


def test_jaccard_two_empty_strings_is_zero_not_error():
    assert ev.jaccard_similarity("", "") == 0.0


# --- fuzzy / tf-idf / readability / rouge ------------------------------------------------

def test_fuzzy_similarity_range():
    assert ev.fuzzy_similarity("kitten", "kitten") == 1.0
    assert 0.0 <= ev.fuzzy_similarity("kitten", "sitting") < 1.0


def test_tfidf_similarity_and_deviation_sum_to_one():
    sim, dev = ev.compare_tfidf("databases use indexes", "indexes speed up databases")
    assert 0.0 < sim < 1.0
    assert sim + dev == pytest.approx(1.0)


def test_tfidf_identical_answers_score_one():
    sim, dev = ev.compare_tfidf("rest uses http verbs", "rest uses http verbs")
    assert sim == pytest.approx(1.0) and dev == pytest.approx(0.0, abs=1e-9)


def test_readability_difference_is_absolute():
    a, b, diff = ev.readability_scores("The cat sat.", "Notwithstanding considerable organisational heterogeneity.")
    assert diff == pytest.approx(abs(a - b)) and a > b


def test_rouge_identical_text_is_perfect():
    r = ev.rouge_scores("tcp is reliable", "tcp is reliable")
    assert r["rouge1"].fmeasure == pytest.approx(1.0) and r["rougeL"].fmeasure == pytest.approx(1.0)


def test_semantic_similarity_identical_text_is_one():
    assert ev.semantic_similarity("load balancing", "load balancing") == pytest.approx(1.0, abs=1e-5)


# --- improvement tips (thresholds 0.6 and 0.8) ----------------------------------------------

@pytest.mark.parametrize("score, opening", [
    (0.0, "Your response has room"), (0.59, "Your response has room"),
    (0.6, "Your answer is solid"), (0.79, "Your answer is solid"),
    (0.8, "Excellent work"), (1.0, "Excellent work"),
])
def test_tips_band_boundaries(score, opening):
    assert ev.generate_improvement_tips(score).startswith(opening)


# --- behavioural metrics ----------------------------------------------------------------------

def test_behavioral_metrics_from_frames():
    frames = [
        {"smile_intensity": 0.2, "eye_contact": "Maintaining Eye Contact", "posture": "Upright Posture"},
        {"smile_intensity": 0.6, "eye_contact": "Looking Away", "posture": "Upright Posture",
         "fidget_status": "Fidgeting Detected"},
    ]
    m = ev.calculate_behavioral_metrics(frames)
    assert m == {"average_smile_intensity": pytest.approx(0.4), "eye_contact_percentage": 50.0,
                 "posture_percentage": 100.0, "fidgeting_instances": 1}


def test_behavioral_metrics_accepts_a_single_frame_dict():
    m = ev.calculate_behavioral_metrics({"smile_intensity": 0.5, "eye_contact": "Maintaining Eye Contact"})
    assert m["eye_contact_percentage"] == 100.0 and m["posture_percentage"] == 0.0


@pytest.mark.xfail(strict=True, raises=ZeroDivisionError,
                   reason="BUG: an empty frame list divides by len([]) for the smile average")
def test_behavioral_metrics_with_no_frames():
    ev.calculate_behavioral_metrics([])
