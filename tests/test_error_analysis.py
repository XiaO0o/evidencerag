"""Tests for the automatic part of the error analysis."""

import pytest

from evidencerag import error_analysis as ea


def unit(paragraph_id, text):
    return {"paragraph_id": paragraph_id, "paper_id": "p", "text": text}


def question(gold, text="What is the seed lexicon?", question_id="q"):
    return {
        "question_id": question_id,
        "paper_id": "p",
        "question": text,
        "answers": [{"evidence_paragraph_ids": list(ids)} for ids in gold],
    }


def fixed_order(order):
    """A stand-in retriever that returns the given IDs, in that order."""

    def retriever(units, question, top_k):
        return [{"paragraph_id": pid} for pid in order[:top_k]]

    return retriever


@pytest.fixture
def units():
    return [
        unit("p:abs", "An abstract about the seed lexicon."),
        unit("p:s00:p000", "Short line."),
        unit(
            "p:s00:p001",
            "The seed lexicon consists of positive and negative predicates.",
        ),
        unit("p:s00:p002", "We trained on a large corpus of web text for many days."),
        unit("p:s00:p003", "Results are in the table."),
        unit("p:s00:p004", "Another line."),
        unit(
            "p:s00:p005",
            "Polarity scores come from fifteen positive and negative words.",
        ),
    ]


def test_content_words_drop_function_and_question_words():
    assert ea.content_words("What is the size of the Japanese data?") == {
        "size",
        "japanese",
        "data",
    }
    assert ea.content_words("What is it?") == set()


def test_rank_bucket():
    assert [ea.rank_bucket(r) for r in (1, 5, 6, 10, 11, 20, 21, None)] == [
        "1-5",
        "1-5",
        "6-10",
        "6-10",
        "11-20",
        "11-20",
        "21+",
        "not returned",
    ]


def test_describe_a_hit(units):
    retriever = fixed_order([u["paragraph_id"] for u in units])
    row = ea.describe_question(question([["p:s00:p001"]]), units, retriever)
    assert row["best_gold_rank"] == 3
    assert row["bucket"] == "1-5"
    assert row["hit"] is True
    assert row["shares_content_word"] is True  # "seed", "lexicon"
    assert row["abstract_in_top"] is True
    assert (
        row["short_units_in_top"] == 5
    )  # every unit in the top five is under 20 tokens
    assert row["first_word"] == "what"
    assert row["units_in_paper"] == 7


def test_describe_a_miss_with_no_shared_word(units):
    # Evidence at rank 7, and it shares no content word with the question.
    retriever = fixed_order([u["paragraph_id"] for u in units])
    row = ea.describe_question(question([["p:s00:p005"]]), units, retriever)
    assert row["best_gold_rank"] == 7
    assert row["bucket"] == "6-10"
    assert row["hit"] is False
    assert row["shares_content_word"] is False
    assert row["gold_tokens"] == [9]


def test_best_rank_is_taken_over_all_annotators(units):
    retriever = fixed_order([u["paragraph_id"] for u in units])
    row = ea.describe_question(
        question([["p:s00:p005"], ["p:s00:p002"]]), units, retriever
    )
    assert row["gold"] == ["p:s00:p002", "p:s00:p005"]
    assert row["best_gold_rank"] == 4


def test_evidence_that_is_never_returned(units):
    # BM25 returns only units sharing a term with the question; the rest have no rank.
    retriever = fixed_order(["p:abs", "p:s00:p001"])
    row = ea.describe_question(question([["p:s00:p003"]]), units, retriever)
    assert row["best_gold_rank"] is None
    assert row["bucket"] == "not returned"
    assert row["hit"] is False


def test_retriever_is_asked_for_a_full_ranking(units):
    asked = []

    def spy(units, question, top_k):
        asked.append(top_k)
        return []

    ea.describe_question(question([["p:s00:p001"]]), units, spy)
    assert asked == [len(units)]


def rows_for_summary():
    def row(question_id, bucket, hit, shares, first="what"):
        return {
            "question_id": question_id,
            "paper_id": "p",
            "first_word": first,
            "bucket": bucket,
            "best_gold_rank": None,
            "hit": hit,
            "question_has_content_words": True,
            "shares_content_word": shares,
            "gold_tokens": [40],
            "abstract_in_top": hit,
            "short_units_in_top": 1 if hit else 0,
            "units_in_paper": 10,
        }

    return [
        row("a", "1-5", True, True),
        row("b", "1-5", True, True, first="how"),
        row("c", "6-10", False, True),
        row("d", "21+", False, False, first="how"),
        row("e", "not returned", False, False),
    ]


def test_summary_counts_by_hand():
    summary = ea.summarise(rows_for_summary())
    assert summary["questions"] == 5
    assert summary["buckets"] == {
        "1-5": 2,
        "6-10": 1,
        "11-20": 0,
        "21+": 1,
        "not returned": 1,
    }
    assert summary["hits"]["questions"] == 2
    assert summary["misses"]["questions"] == 3
    assert summary["hits"]["shares_content_word"] == 1
    assert summary["misses"]["shares_content_word"] == pytest.approx(1 / 3)
    assert summary["by_first_word"] == {
        "what": {"questions": 3, "hit": pytest.approx(1 / 3)},
        "how": {"questions": 2, "hit": 0.5},
    }


def test_summary_of_an_empty_side():
    rows = [r for r in rows_for_summary() if not r["hit"]]
    assert ea.summarise(rows)["hits"] == {"questions": 0}


def sample_pool():
    rows = []
    for i in range(30):
        rows.append(
            {
                "question_id": f"near{i:02d}",
                "paper_id": "p",
                "bucket": "6-10",
                "best_gold_rank": 7,
            }
        )
    for i, bucket in enumerate(["11-20", "21+", "not returned"] * 10):
        rows.append(
            {
                "question_id": f"far{i:02d}",
                "paper_id": "p",
                "bucket": bucket,
                "best_gold_rank": None,
            }
        )
    rows.append(
        {"question_id": "hit", "paper_id": "p", "bucket": "1-5", "best_gold_rank": 1}
    )
    return rows


def test_sample_takes_the_requested_number_from_each_group():
    sample = ea.draw_sample(sample_pool(), per_group=5, seed=0)
    groups = [s["group"] for s in sample]
    assert groups.count(ea.NEAR) == 5
    assert groups.count(ea.FAR) == 5
    assert all(
        s["question_id"].startswith("near") for s in sample if s["group"] == ea.NEAR
    )
    assert all(
        s["question_id"].startswith("far") for s in sample if s["group"] == ea.FAR
    )
    assert "hit" not in {s["question_id"] for s in sample}


def test_sample_depends_only_on_the_seed():
    pool = sample_pool()
    first = ea.draw_sample(pool, per_group=5, seed=0)
    assert first == ea.draw_sample(list(reversed(pool)), per_group=5, seed=0)
    assert first != ea.draw_sample(pool, per_group=5, seed=1)


def test_sample_is_capped_by_the_pool():
    near_only = [r for r in sample_pool() if r["bucket"] == "6-10"][:3]
    assert len(ea.draw_sample(near_only, per_group=5, seed=0)) == 3


def test_estimate_weights_groups_by_their_size():
    # Group A has 300 misses, group B 100. Half of A's sample is "x", none of B's.
    labels = {"A": ["x", "y", "x", "y"], "B": ["y", "y", "y", "y"]}
    result = ea.estimate_shares(labels, {"A": 300, "B": 100}, ["x", "y"], samples=200)
    assert result["x"]["estimate"] == pytest.approx(0.75 * 0.5)
    assert result["y"]["estimate"] == pytest.approx(0.75 * 0.5 + 0.25 * 1.0)
    # An unweighted count of the sample would have given 2/8 for "x".
    assert result["x"]["estimate"] != pytest.approx(2 / 8)


def test_estimate_interval_contains_the_estimate_and_is_repeatable():
    labels = {"A": ["x", "y", "y", "x", "z"], "B": ["z", "x", "y"]}
    sizes = {"A": 50, "B": 80}
    first = ea.estimate_shares(labels, sizes, ["x", "y", "z", "w"], samples=300, seed=0)
    assert first == ea.estimate_shares(
        labels, sizes, ["x", "y", "z", "w"], samples=300, seed=0
    )
    for value in first.values():
        low, high = value["ci95"]
        assert low <= value["estimate"] <= high
    # Never labelled: resampling would give [0, 0], so each group's bound is weighted.
    assert first["w"]["estimate"] == 0
    assert first["w"]["ci95"] == [
        0,
        pytest.approx(
            50 / 130 * ea.none_found_bound(5) + 80 / 130 * ea.none_found_bound(3)
        ),
    ]


def test_none_found_bound_is_where_finding_none_has_a_five_percent_chance():
    for n in (1, 20, 30, 300):
        assert (1 - ea.none_found_bound(n)) ** n == pytest.approx(0.05)
    assert ea.none_found_bound(30) == pytest.approx(0.0950, abs=1e-4)
    assert ea.none_found_bound(300) == pytest.approx(3 / 300, rel=0.01)


def test_improved_counts_never_returned_as_worst():
    assert ea.improved(3, 7)
    assert ea.improved(9, None)
    assert not ea.improved(7, 7)
    assert not ea.improved(8, 7)
    assert not ea.improved(None, 7)
    assert not ea.improved(None, None)


def test_track_labelled_misses_by_hand():
    labels = [
        {"number": 1, "question_id": "q1", "category": "x"},
        {"number": 2, "question_id": "q2", "category": "x"},
        {"number": 3, "question_id": "q3", "category": "y"},
    ]
    ranks = {
        "base": {"q1": 8, "q2": None, "q3": 12},
        "new": {"q1": 2, "q2": 30, "q3": 15},
    }
    result = ea.track(labels, ranks, ["x", "y", "z"])
    assert result["questions"][1] == {
        "number": 2,
        "question_id": "q2",
        "category": "x",
        "ranks": {"base": None, "new": 30},
    }
    assert result["by_category"] == {
        "x": {"labelled": 2, "new": {"in_top_5": 1, "rank_improved": 2}},
        "y": {"labelled": 1, "new": {"in_top_5": 0, "rank_improved": 0}},
    }  # "z" has no labelled question and is left out


def outcome_rows(hits):
    return [
        {
            "question_id": qid,
            "paper_id": "p",
            "hit": hit,
            "best_gold_rank": 1 if hit else 9,
        }
        for qid, hit in hits.items()
    ]


def test_outcomes_by_hand():
    a = outcome_rows({"q1": True, "q2": True, "q3": False, "q4": False})
    b = outcome_rows({"q1": True, "q2": False, "q3": True, "q4": False})
    assert ea.outcomes(a, b) == {
        "a only": ["q2"],
        "b only": ["q3"],
        "both": ["q1"],
        "neither": ["q4"],
    }
    with pytest.raises(ValueError, match="same questions"):
        ea.outcomes(a, b[:3])


def test_draw_disagreements_takes_each_side_and_depends_only_on_the_seed():
    hits_a = {f"q{i:02d}": i % 2 == 0 for i in range(40)}
    hits_b = {f"q{i:02d}": i % 4 in (1, 2) for i in range(40)}
    a, b = outcome_rows(hits_a), outcome_rows(hits_b)
    sample = ea.draw_disagreements(a, b, per_side=3, seed=0)
    groups = ea.outcomes(a, b)
    assert [s["side"] for s in sample] == ["a only"] * 3 + ["b only"] * 3
    assert all(s["question_id"] in groups[s["side"]] for s in sample)
    assert sample == ea.draw_disagreements(list(reversed(a)), b, per_side=3, seed=0)
    assert sample != ea.draw_disagreements(a, b, per_side=3, seed=1)
    assert sample[0]["rank_a"] == 1 and sample[0]["rank_b"] == 9


def test_outcomes_under_a_third_run():
    a = outcome_rows({"q1": True, "q2": True, "q3": False, "q4": False})
    b = outcome_rows({"q1": True, "q2": False, "q3": True, "q4": False})
    c = outcome_rows({"q1": False, "q2": True, "q3": True, "q4": True})
    assert ea.outcomes_under(a, b, c) == {
        "a only": {"questions": 1, "hit": 1},
        "b only": {"questions": 1, "hit": 1},
        "both": {"questions": 1, "hit": 0},
        "neither": {"questions": 1, "hit": 1},
    }
    with pytest.raises(ValueError, match="same questions"):
        ea.outcomes_under(a, b, c[:3])
