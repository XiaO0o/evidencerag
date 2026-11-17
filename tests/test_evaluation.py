"""Tests for retrieval evaluation. Every expected value can be worked out by hand."""

import pytest

from evidencerag import evaluation as ev


def answer(ids=(), *, unanswerable=False, kinds=()):
    return {
        "unanswerable": unanswerable,
        "evidence_paragraph_ids": list(ids),
        "evidence": [{"kind": kind} for kind in kinds],
    }


def question(question_id, paper_id, *answers, text="What?"):
    return {
        "question_id": question_id,
        "paper_id": paper_id,
        "question": text,
        "answers": list(answers),
    }


def unit(paragraph_id):
    return {"paragraph_id": paragraph_id, "paper_id": paragraph_id.split(":")[0]}


def in_paper_order(units, question, top_k):
    """A stand-in retriever: the first top_k units of the paper, abstract first."""
    return [{"paragraph_id": u["paragraph_id"]} for u in units[:top_k]]


# --- single evidence set -----------------------------------------------------------


def test_hit_and_recall_by_hand():
    retrieved = ["a", "b", "c", "d", "e"]
    gold = {"c", "x"}
    assert ev.hit_at_k(retrieved, gold, 5) is True
    assert ev.recall_at_k(retrieved, gold, 5) == 0.5  # found c, missed x


def test_only_the_first_k_results_count():
    retrieved = ["a", "b", "c"]
    assert ev.hit_at_k(retrieved, {"c"}, 2) is False
    assert ev.recall_at_k(retrieved, {"c"}, 2) == 0
    assert ev.hit_at_k(retrieved, {"c"}, 3) is True


def test_fewer_results_than_k_is_allowed():
    assert ev.hit_at_k([], {"a"}, 5) is False
    assert ev.recall_at_k(["a"], {"a", "b"}, 5) == 0.5


# --- several annotators ------------------------------------------------------------


def test_best_annotator_is_taken_for_each_metric():
    retrieved = ["a", "c"]
    first = {"a", "x", "y", "z"}  # found 1 of 4
    second = {"c"}  # found 1 of 1, but only at rank 2
    scores = ev.score_question(retrieved, [first, second], ks=(1, 2))
    assert scores["hit@1"] == 1  # a is in the first annotator's evidence
    assert scores["recall@1"] == 0.25  # the second annotator scores 0 at rank 1
    assert scores["recall@2"] == 1.0  # now the second annotator's set is complete


def test_union_of_annotators_would_have_scored_lower():
    # Two annotators chose disjoint evidence; finding one complete set is full recall.
    scores = ev.score_question(["a"], [{"a"}, {"b"}], ks=(1,))
    assert scores["recall@1"] == 1.0
    assert ev.recall_at_k(["a"], {"a", "b"}, 1) == 0.5


def test_hit_is_exactly_best_recall_above_zero():
    cases = [
        (["a", "b"], [{"a"}, {"c", "d"}]),
        (["q"], [{"a"}, {"b"}]),
        (["d", "q"], [{"a", "b"}, {"c", "d", "e"}]),
        ([], [{"a"}]),
    ]
    for retrieved, sets in cases:
        scores = ev.score_question(retrieved, sets, ks=(1, 2))
        for k in (1, 2):
            assert scores[f"hit@{k}"] == float(scores[f"recall@{k}"] > 0)


def test_recall_ceiling():
    eight = {str(i) for i in range(8)}
    assert ev.score_question([], [eight], ks=(5,))["recall_ceiling@5"] == 5 / 8
    # A second annotator with a small set lifts the ceiling to 1.
    assert (
        ev.score_question([], [eight, {"a", "b"}], ks=(5,))["recall_ceiling@5"] == 1.0
    )


def test_gold_size_group_uses_the_smallest_set():
    def sets(*sizes):
        return [{f"{n}-{i}" for i in range(n)} for n in sizes]

    assert ev.gold_size_group(sets(1)) == "1"
    assert ev.gold_size_group(sets(2)) == "2"
    assert ev.gold_size_group(sets(3)) == "3-5"
    assert ev.gold_size_group(sets(5)) == "3-5"
    assert ev.gold_size_group(sets(6)) == "6+"
    assert ev.gold_size_group(sets(7, 2)) == "2"


# --- which questions are scored ----------------------------------------------------


def test_gold_sets_skip_annotators_without_mapped_evidence():
    q = question("q", "p", answer(["p:s00:p000"]), answer(unanswerable=True), answer())
    assert ev.gold_sets(q) == [{"p:s00:p000"}]


def test_not_scored_reason_takes_the_first_that_applies():
    unanswerable = question(
        "q", "p", answer(unanswerable=True), answer(unanswerable=True)
    )
    assert ev.not_scored_reason(unanswerable) == "every annotator said unanswerable"

    disputed_table = question(
        "q",
        "p",
        answer(unanswerable=True),
        answer(kinds=["figure_or_table", "section_name"]),
    )
    assert ev.not_scored_reason(disputed_table) == "only figure/table evidence"

    heading = question("q", "p", answer(kinds=["section_name"]))
    assert ev.not_scored_reason(heading) == "only section names as evidence"

    nothing = question("q", "p", answer())
    assert ev.not_scored_reason(nothing) == "answerable but no evidence given"


# --- the whole evaluation ----------------------------------------------------------


@pytest.fixture
def corpus():
    return {
        "p1": [unit("p1:abs")] + [unit(f"p1:s00:p00{i}") for i in range(5)],
        "p2": [unit("p2:abs"), unit("p2:s00:p000")],
    }


@pytest.fixture
def annotations():
    return [
        question("q1", "p1", answer(["p1:s00:p000"])),
        question("q2", "p1", answer(["p1:s00:p001", "p1:s00:p002"])),
        question("q3", "p2", answer(unanswerable=True)),
        question("q4", "p2", answer(["p2:s00:p000"])),
        question("q5", "p2", answer(kinds=["figure_or_table"])),
    ]


def test_evaluate_scores_only_questions_with_evidence(corpus, annotations):
    records, not_scored = ev.evaluate(annotations, corpus, in_paper_order, ks=(1, 3, 5))
    assert [r["question_id"] for r in records] == ["q1", "q2", "q4"]
    assert not_scored == {
        "every annotator said unanswerable": 1,
        "only figure/table evidence": 1,
        "only section names as evidence": 0,
        "answerable but no evidence given": 0,
    }
    # q1: retrieved = abstract, p000, p001, p002, p003; gold = {p000}
    assert records[0]["scores"]["hit@1"] == 0
    assert records[0]["scores"]["hit@3"] == 1
    assert records[0]["abstract_rank"] == 1
    # q2: gold = {p001, p002}; p001 is at rank 3, p002 at rank 4
    assert records[1]["scores"]["recall@3"] == 0.5
    assert records[1]["scores"]["recall@5"] == 1.0
    assert records[1]["gold_size_group"] == "2"


def test_retriever_gets_the_question_text_and_nothing_else(corpus, annotations):
    calls = []

    def spy(units, question, top_k):
        calls.append((question, top_k))
        return []

    ev.evaluate(annotations, corpus, spy, ks=(1, 3, 5))
    assert calls == [("What?", 5)] * 3  # plain text, asked for max(ks) results


def test_summary_by_hand(corpus, annotations):
    records, not_scored = ev.evaluate(annotations, corpus, in_paper_order, ks=(1, 3, 5))
    summary = ev.summarise(
        records, not_scored, (1, 3, 5), bootstrap_samples=200, bootstrap_seed=0
    )

    assert summary["questions"] == {"total": 5, "scored": 3, "not_scored": not_scored}
    assert summary["papers_scored"] == 2
    metrics = {name: m["value"] for name, m in summary["metrics"].items()}
    assert metrics["hit@1"] == 0  # the abstract is always first
    assert metrics["hit@3"] == 1
    assert metrics["recall@3"] == pytest.approx((1 + 0.5 + 1) / 3)
    assert metrics["recall@5"] == 1
    assert summary["recall_ceiling"]["recall@1"] == pytest.approx((1 + 0.5 + 1) / 3)
    assert summary["by_gold_size"]["1"]["questions"] == 2
    assert summary["by_gold_size"]["2"]["recall@3"] == 0.5
    assert summary["by_gold_size"]["6+"] == {"questions": 0} | dict.fromkeys(metrics)
    assert summary["abstract"] == {"in_top_5": 1.0, "at_rank_1": 1.0}
    # q4's paper has only two units, so two results come back.
    assert summary["returned"] == {"fewer_than_5": pytest.approx(1 / 3), "none": 0}
    for name, m in summary["metrics"].items():
        low, high = m["ci95"]
        assert low <= metrics[name] <= high


def test_summary_is_repeatable(corpus, annotations):
    records, not_scored = ev.evaluate(annotations, corpus, in_paper_order, ks=(1, 3, 5))
    first = ev.summarise(records, not_scored, (1, 3, 5), 200, 0)
    second = ev.summarise(records, not_scored, (1, 3, 5), 200, 0)
    assert first == second


# --- bootstrap ---------------------------------------------------------------------


def test_quantile_by_hand():
    ordered = [0, 1, 2, 3, 4]
    assert ev.quantile(ordered, 0.5) == 2
    assert ev.quantile(ordered, 0.25) == 1
    assert ev.quantile(ordered, 0.1) == pytest.approx(0.4)
    assert ev.quantile(ordered, 0) == 0
    assert ev.quantile(ordered, 1) == 4


def test_paper_totals():
    records = [
        {"paper_id": "b", "scores": {"hit@5": 1.0}},
        {"paper_id": "a", "scores": {"hit@5": 0.0}},
        {"paper_id": "b", "scores": {"hit@5": 1.0}},
    ]
    assert ev.paper_totals(records, ["hit@5"]) == ([1, 2], {"hit@5": [0.0, 2.0]})


def test_bootstrap_resamples_whole_papers():
    # Paper A: 3 questions, all hits. Paper B: 1 question, a miss.
    # Drawing two papers gives AA -> 6/6 = 1, AB -> 3/4, BB -> 0/2 = 0.
    # Resampling single questions could also give 1/4, 2/4, ... which must not appear.
    means = ev.bootstrap_means([3, 1], {"hit@5": [3.0, 0.0]}, samples=500, seed=0)
    assert set(means["hit@5"]) == {1.0, 0.75, 0.0}


def test_bootstrap_depends_only_on_the_seed():
    counts, sums = [2, 1, 4], {"hit@5": [1.0, 1.0, 2.0]}
    assert ev.bootstrap_means(counts, sums, 50, seed=1) == ev.bootstrap_means(
        counts, sums, 50, seed=1
    )
    assert ev.bootstrap_means(counts, sums, 50, seed=1) != ev.bootstrap_means(
        counts, sums, 50, seed=2
    )


def test_interval_of_identical_values_has_no_width():
    assert ev.interval([0.6] * 100) == [0.6, 0.6]


def test_interval_cuts_off_both_tails():
    low, high = ev.interval(list(range(101)))  # 0, 1, ..., 100
    assert low == pytest.approx(2.5)
    assert high == pytest.approx(97.5)


# --- comparing a recorded result with a re-run --------------------------------------


def test_differences():
    recorded = {"metrics": {"hit@5": {"value": 0.5, "ci95": [0.4, 0.6]}}, "n": 10}
    assert ev.differences(recorded, recorded) == []

    close = {"metrics": {"hit@5": {"value": 0.5 + 1e-12, "ci95": [0.4, 0.6]}}, "n": 10}
    assert ev.differences(recorded, close) == []

    changed = {"metrics": {"hit@5": {"value": 0.51, "ci95": [0.4, 0.6]}}, "n": 10}
    assert ev.differences(recorded, changed) == ["metrics.hit@5.value: 0.5 != 0.51"]

    missing = {"metrics": {"hit@5": {"value": 0.5, "ci95": [0.4, 0.6]}}}
    assert ev.differences(recorded, missing) == ["n: present on one side only"]


# --- paired comparison and the keep rule --------------------------------------------


def scored(question_id, paper_id, hit, recall):
    return {
        "question_id": question_id,
        "paper_id": paper_id,
        "scores": {"hit@5": float(hit), "recall@5": recall},
    }


def test_compare_by_hand():
    baseline = [
        scored("q1", "a", 0, 0.0),
        scored("q2", "a", 1, 0.5),
        scored("q3", "b", 1, 1.0),
        scored("q4", "b", 0, 0.0),
    ]
    new = [
        scored("q1", "a", 1, 1.0),  # gained
        scored("q2", "a", 1, 1.0),  # hit in both, recall up
        scored("q3", "b", 0, 0.0),  # lost
        scored("q4", "b", 0, 0.0),  # missed in both
    ]
    result = ev.compare(new, baseline, [5], bootstrap_samples=200, bootstrap_seed=0)
    assert result["metrics"]["hit@5"]["difference"] == 0
    assert result["metrics"]["recall@5"]["difference"] == pytest.approx(0.5 / 4)
    assert result["hit@5_changes"] == {
        "gained": 1,
        "lost": 1,
        "hit_in_both": 1,
        "missed_in_both": 1,
    }


def test_compare_needs_the_same_questions():
    with pytest.raises(ValueError, match="same questions"):
        ev.compare([scored("q1", "a", 1, 1.0)], [scored("q2", "a", 1, 1.0)], [5], 10, 0)


def test_paired_interval_is_that_of_the_difference():
    # Papers differ a lot in difficulty, but in every paper the new run gains exactly
    # one of two questions. Separate intervals are wide; the difference is always 0.5.
    baseline, new = [], []
    for i, base_hits in enumerate([0, 1] * 10):
        paper = f"paper{i:02d}"
        baseline += [
            scored(f"{paper}a", paper, base_hits, 0.0),
            scored(f"{paper}b", paper, 0, 0.0),
        ]
        new += [
            scored(f"{paper}a", paper, base_hits, 0.0),
            scored(f"{paper}b", paper, 1, 0.0),
        ]
    result = ev.compare(new, baseline, [5], bootstrap_samples=300, bootstrap_seed=0)
    assert result["metrics"]["hit@5"]["difference"] == 0.5
    assert result["metrics"]["hit@5"]["ci95"] == [0.5, 0.5]
    counts, sums = ev.paper_totals(baseline, ["hit@5"])
    separate = ev.interval(ev.bootstrap_means(counts, sums, 300, 0)["hit@5"])
    assert separate[1] - separate[0] > 0.1


def metrics(hit_ci, recall_ci):
    return {"hit@5": {"ci95": hit_ci}, "recall@5": {"ci95": recall_ci}}


def test_keep_rule():
    assert ev.meets_keep_rule(metrics([0.01, 0.03], [-0.01, 0.02]))
    assert ev.meets_keep_rule(metrics([0.01, 0.03], [-0.02, 0.0]))  # touches zero
    assert not ev.meets_keep_rule(metrics([0.0, 0.03], [0.01, 0.02]))  # Hit@5 may be 0
    assert not ev.meets_keep_rule(metrics([-0.01, 0.03], [0.01, 0.02]))
    assert not ev.meets_keep_rule(metrics([0.01, 0.03], [-0.03, -0.01]))  # recall worse
