"""Retrieval metrics on hand-made results."""

import pytest

from app.helpers.evaluation_helper import (
    answer_end,
    matches,
    nearest_similarity,
    normalize_text,
    score_results,
)

LEAVE = ("handbook.pdf", "Staff get twenty days of annual leave.")
CARRY = ("handbook.pdf", "Up to five unused days carry over to March.")
TRAVEL = ("travel.pdf", "Mileage is paid at the federal rate.")
SICK = ("rules.pdf", "Sick leave needs a doctor's note after three days.")


def test_normalize_ignores_case_spacing_and_typography() -> None:
    assert normalize_text("Doctor\u2019s  NOTE\n\u2013 pre\ufffeand") == (
        "doctor's note - preand"
    )


def test_a_label_matches_only_its_own_file() -> None:
    assert matches(("handbook.pdf", "ANNUAL leave"), LEAVE)
    assert not matches(("rules.pdf", "annual leave"), LEAVE)
    assert not matches(("handbook.pdf", "sick leave"), LEAVE)


def test_relevant_chunk_first_is_a_perfect_score() -> None:
    score = score_results([LEAVE, TRAVEL], [("handbook.pdf", "annual leave")], k=2)

    assert score.hit is True
    assert score.reciprocal_rank == 1.0
    assert score.precision == 0.5
    assert score.recall == 1.0


def test_rank_and_precision_count_the_k_places() -> None:
    labels = [("handbook.pdf", "annual leave"), ("handbook.pdf", "carry over")]

    score = score_results([TRAVEL, SICK, LEAVE, CARRY], labels, k=5)

    assert score.reciprocal_rank == pytest.approx(1 / 3)
    # 2 relevant chunks in 5 places, even though only 4 came back.
    assert score.precision == pytest.approx(2 / 5)
    assert score.recall == 1.0


def test_results_past_k_do_not_count() -> None:
    score = score_results([TRAVEL, SICK, LEAVE], [("handbook.pdf", "annual")], k=2)

    assert score.hit is False
    assert score.reciprocal_rank == 0.0
    assert score.recall == 0.0


def test_recall_divides_by_what_k_places_can_hold() -> None:
    labels = [("handbook.pdf", f"label {n}") for n in range(7)]
    results = [("handbook.pdf", f"label {n}") for n in range(5)]

    assert score_results(results, labels, k=5).recall == 1.0
    assert score_results(results[:2], labels, k=5).recall == pytest.approx(2 / 5)


def test_one_chunk_holding_two_labels_cannot_push_recall_past_one() -> None:
    labels = [("handbook.pdf", "annual leave"), ("handbook.pdf", "twenty days")]

    assert score_results([LEAVE], labels, k=1).recall == 1.0


def test_a_question_without_labels_cannot_be_scored() -> None:
    with pytest.raises(ValueError, match="without labels"):
        score_results([LEAVE], [], k=5)


def test_nearest_similarity_to_others() -> None:
    similarities = nearest_similarity(
        [[1.0, 0.0], [0.0, 2.0]], [[1.0, 1.0], [3.0, 0.0]]
    )

    assert similarities == pytest.approx([1.0, 0.7071], abs=1e-4)


def test_nearest_similarity_within_one_set_skips_itself() -> None:
    similarities = nearest_similarity([[1.0, 0.0], [1.0, 0.1], [0.0, 1.0]])

    assert similarities[0] == pytest.approx(0.995, abs=1e-3)
    assert similarities[2] == pytest.approx(0.0995, abs=1e-3)


def test_a_zero_vector_is_similar_to_nothing() -> None:
    assert nearest_similarity([[0.0, 0.0]], [[1.0, 0.0]]) == [0.0]


def word_pair(query: str, text: str) -> int:
    return len(query.split()) + len(text.split())


def test_answer_end_counts_the_question_and_the_text_up_to_the_phrase() -> None:
    # 2 question words + "staff get twenty days".
    assert answer_end(word_pair, "how long", LEAVE[1], "TWENTY  days") == 6
    assert answer_end(word_pair, "how long", LEAVE[1], "sick leave") is None
