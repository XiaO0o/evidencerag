"""Score answers as the official QASPER evaluator does, and count refusals by group.

The definitions are those of `qasper_evaluator.py --text_evidence_only` (QASPER v0.3),
reimplemented so that every question gets its own scores:

- Each annotation is a reference. An annotator who said unanswerable gives the answer
  "Unanswerable" with no evidence. Otherwise the answer is the extractive spans joined
  by ", ", else the free-form answer, else "Yes" or "No"; the evidence is the
  annotator's evidence strings without those containing "FLOAT SELECTED" (figures and
  tables). Section names stay.
- Answer-F1: F1 over the words shared after SQuAD normalisation, best reference.
- Evidence-F1: F1 between the predicted and the reference evidence strings, best
  reference, taken separately from Answer-F1. Two empty lists score 1.
- Answer-F1 by type: questions grouped by the type of the reference with the best
  Answer-F1, the first one on ties.

A refusal is scored as the answer "Unanswerable" with no evidence. Refusals are
counted in the groups fixed in docs/data_notes.md: unanswerable (every annotator said
so), answerable (no annotator did) and disputed (the rest, left out of the refusal
shares and counted).
"""

import re
import string
from collections import Counter

from evidencerag import evaluation as ev

REFUSAL = "Unanswerable"
FLOAT_MARK = "FLOAT SELECTED"
ANSWER_TYPES = ("extractive", "abstractive", "boolean", "none")
GROUPS = ("answerable", "unanswerable", "disputed")
METRICS = ("answer_f1", "evidence_f1")
# Refusals of answerable questions, by whether annotated evidence was given to the answerer.
CONTEXT_GROUPS = {
    "evidence_in_context": True,
    "evidence_not_in_context": False,
    "no_text_evidence": None,
}
# Every question in one group: answerable ones by the evidence given, then the others.
QUESTION_GROUPS = (*CONTEXT_GROUPS, "unanswerable", "disputed")
_PUNCTUATION = set(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: str) -> str:
    """Lower-case, remove punctuation, then the articles, then extra whitespace (SQuAD)."""
    text = "".join(ch for ch in text.lower() if ch not in _PUNCTUATION)
    return " ".join(_ARTICLES.sub(" ", text).split())


def token_f1(prediction: str, reference: str) -> float:
    """F1 over normalised words, each counted as often as it occurs in both."""
    predicted = normalize_answer(prediction).split()
    gold = normalize_answer(reference).split()
    same = sum((Counter(predicted) & Counter(gold)).values())
    if same == 0:
        return 0.0
    precision = same / len(predicted)
    recall = same / len(gold)
    return 2 * precision * recall / (precision + recall)


def evidence_f1(prediction: list[str], reference: list[str]) -> float:
    """F1 between evidence lists; two empty lists score 1.

    Shared entries are counted once, but precision and recall divide by the lengths of
    the lists as given, so a repeated entry lowers them, as in the official script.
    """
    if not reference and not prediction:
        return 1.0
    same = len(set(reference) & set(prediction))
    if same == 0:
        return 0.0
    precision = same / len(prediction)
    recall = same / len(reference)
    return 2 * precision * recall / (precision + recall)


def reference(answer: dict) -> dict:
    """One annotator's answer (the "answer" object of the released JSON) as a reference."""
    if answer["unanswerable"]:
        return {"answer": REFUSAL, "evidence": [], "type": "none"}
    if answer["extractive_spans"]:
        text, kind = ", ".join(answer["extractive_spans"]), "extractive"
    elif answer["free_form_answer"]:
        text, kind = answer["free_form_answer"], "abstractive"
    elif answer["yes_no"]:
        text, kind = "Yes", "boolean"
    elif answer["yes_no"] is not None:
        text, kind = "No", "boolean"
    else:
        raise ValueError(f"an annotation has no answer: {answer}")
    evidence = [entry for entry in answer["evidence"] if FLOAT_MARK not in entry]
    return {"answer": text, "evidence": evidence, "type": kind}


def references_by_question(split: dict) -> dict[str, list[dict]]:
    """{question ID: one reference per annotation} for a parsed released split file."""
    return {
        qa["question_id"]: [
            reference(annotation["answer"]) for annotation in qa["answers"]
        ]
        for paper in split.values()
        for qa in paper["qas"]
    }


def score(answer: str, evidence: list[str], references: list[dict]) -> dict:
    """Answer-F1 and Evidence-F1 of one prediction, each with its best reference.

    `answer_type` is the type of the reference with the best Answer-F1; on ties the
    first reference wins, as with the official script's stable sort.
    """
    if not references:
        raise ValueError("a question needs at least one reference")
    best_answer, answer_type = -1.0, None
    for ref in references:
        value = token_f1(answer, ref["answer"])
        if value > best_answer:
            best_answer, answer_type = value, ref["type"]
    return {
        "answer_f1": best_answer,
        "evidence_f1": max(
            evidence_f1(evidence, ref["evidence"]) for ref in references
        ),
        "answer_type": answer_type,
    }


def question_group(answers: list[dict]) -> str:
    """Unanswerable if every annotator said so, answerable if none did, else disputed."""
    flags = [answer["unanswerable"] for answer in answers]
    if all(flags):
        return "unanswerable"
    if not any(flags):
        return "answerable"
    return "disputed"


def _share(records: list[dict], samples: int, seed: int) -> dict:
    """Refused share of a group, with a paper-bootstrap interval."""
    if not records:
        return {"questions": 0, "refused": None}
    marked = [
        {"paper_id": r["paper_id"], "scores": {"refused": float(r["refused"])}}
        for r in records
    ]
    counts, sums = ev.paper_totals(marked, ["refused"])
    resampled = ev.bootstrap_means(counts, sums, samples, seed)
    return {
        "questions": len(records),
        "refused": {
            "value": ev.mean([m["scores"]["refused"] for m in marked]),
            "ci95": ev.interval(resampled["refused"]),
        },
    }


def refusals(records: list[dict], samples: int, seed: int, by_group: bool) -> dict:
    """Refused shares by group.

    With `by_group`, every group has its share with an interval: the answerable
    questions by whether their evidence was given, and the disputed ones. Without it,
    the shape train was recorded with: shares without intervals by context, and the
    disputed questions only counted.
    """
    in_group = {g: [r for r in records if r["group"] == g] for g in GROUPS}
    by_context = {}
    for name, flag in CONTEXT_GROUPS.items():
        members = [
            r for r in in_group["answerable"] if r["evidence_in_context"] is flag
        ]
        if by_group:
            by_context[name] = _share(members, samples, seed)
            continue
        by_context[name] = {
            "questions": len(members),
            "refused": ev.mean([float(r["refused"]) for r in members])
            if members
            else None,
        }
    disputed = in_group["disputed"]
    return {
        "all_questions": ev.mean([float(r["refused"]) for r in records]),
        "unanswerable": _share(in_group["unanswerable"], samples, seed),
        "answerable": _share(in_group["answerable"], samples, seed)
        | {"by_context": by_context},
        "disputed": _share(disputed, samples, seed)
        if by_group
        else {"questions": len(disputed)},
    }


def summarise(records: list[dict], samples: int, seed: int, *, split: str) -> dict:
    """Aggregate per-question records into the content of results.json.

    Everything here is a deterministic function of the records, the seed and the split.
    Train keeps the shape of the refusals it was recorded with since week 4; on dev,
    where refusals are analysed (docs/data_notes.md), and on test, every group's
    refused share has an interval (`refusals`).
    """
    counts, sums = ev.paper_totals(records, list(METRICS))
    resampled = ev.bootstrap_means(counts, sums, samples, seed)
    by_type = {
        kind: [r["scores"]["answer_f1"] for r in records if r["answer_type"] == kind]
        for kind in ANSWER_TYPES
    }
    answered = [r for r in records if not r["refused"]]
    groups = Counter(r["group"] for r in records)
    return {
        "questions": {"total": len(records)} | {g: groups.get(g, 0) for g in GROUPS},
        "papers": len(counts),
        "metrics": {
            name: {
                "value": ev.mean([r["scores"][name] for r in records]),
                "ci95": ev.interval(resampled[name]),
            }
            for name in METRICS
        },
        "answer_f1_by_type": {
            kind: {
                "questions": len(values),
                "value": ev.mean(values) if values else None,
            }
            for kind, values in by_type.items()
        },
        "refusals": refusals(records, samples, seed, by_group=split != "train"),
        "answered": {
            "share": len(answered) / len(records),
            "mean_answer_words": ev.mean(
                [len(normalize_answer(r["answer"]).split()) for r in answered]
            )
            if answered
            else None,
            "mean_cited_paragraphs": ev.mean([len(r["evidence"]) for r in answered])
            if answered
            else None,
        },
    }


def compare(records: list[dict], baseline: list[dict], samples: int, seed: int) -> dict:
    """Paired comparison of two answer runs on the same questions.

    Each question contributes the difference of its two scores; papers are resampled
    as in `summarise`, the same papers for both runs.
    """
    if [r["question_id"] for r in records] != [r["question_id"] for r in baseline]:
        raise ValueError("the two runs must score the same questions in the same order")
    paired = [
        {
            "paper_id": new["paper_id"],
            "scores": {
                name: new["scores"][name] - old["scores"][name] for name in METRICS
            },
        }
        for new, old in zip(records, baseline, strict=True)
    ]
    counts, sums = ev.paper_totals(paired, list(METRICS))
    resampled = ev.bootstrap_means(counts, sums, samples, seed)
    answer_changes = [p["scores"]["answer_f1"] for p in paired]
    refused = [
        (old["refused"], new["refused"])
        for new, old in zip(records, baseline, strict=True)
    ]
    return {
        "metrics": {
            name: {
                "difference": ev.mean([p["scores"][name] for p in paired]),
                "ci95": ev.interval(resampled[name]),
            }
            for name in METRICS
        },
        "answer_f1_changes": {
            "higher": sum(change > 0 for change in answer_changes),
            "lower": sum(change < 0 for change in answer_changes),
            "same": sum(change == 0 for change in answer_changes),
        },
        "refusal_changes": {
            "refused_in_both": sum(old and new for old, new in refused),
            "refused_only_here": sum(new and not old for old, new in refused),
            "refused_only_in_baseline": sum(old and not new for old, new in refused),
            "answered_in_both": sum(not old and not new for old, new in refused),
        },
    }


def recorded_comparison(
    records: list[dict], baseline: list[dict], samples: int, seed: int, *, split: str
) -> dict:
    """The paired comparison as results.json records it.

    `compare`, and on dev, where a run only confirms a train one, each metric's
    outcome: confirmed if its paired 95% interval lies above zero, reversed if below,
    not resolved otherwise (evaluation.interval_outcome, the rule of the retrieval
    confirmations). The script that records a run and the scripts that check a record
    against its stored predictions all build the comparison here, so that they agree.
    """
    found = compare(records, baseline, samples, seed)
    if split == "dev":
        found["outcome_on_dev"] = {
            name: ev.interval_outcome(found["metrics"][name]["ci95"])
            for name in METRICS
        }
    return found


def question_group_given(record: dict) -> str:
    """The group of a scored question in QUESTION_GROUPS: its kind and, if answerable,
    whether annotated evidence was among the paragraphs its answerer was given."""
    if record["group"] != "answerable":
        return record["group"]
    flag = record["evidence_in_context"]
    return next(name for name, value in CONTEXT_GROUPS.items() if value is flag)


def compare_by_group(
    records: list[dict], baseline: list[dict], samples: int, seed: int
) -> dict:
    """`compare` within each group of the baseline's questions (QUESTION_GROUPS).

    The groups are those of the baseline, the run compared with, so that a question
    stays in one group whatever this run was given. Each group also holds the mean
    scores of both runs, how many of its questions both runs gave the same paragraphs
    in the same order, and its contribution: the points it adds to the difference over
    all questions. The contributions of the groups sum to that difference. A group
    without questions holds only its count.
    """
    if [r["question_id"] for r in records] != [r["question_id"] for r in baseline]:
        raise ValueError("the two runs must score the same questions in the same order")
    found = {}
    for name in QUESTION_GROUPS:
        pairs = [
            (new, old)
            for new, old in zip(records, baseline, strict=True)
            if question_group_given(old) == name
        ]
        if not pairs:
            found[name] = {"questions": 0}
            continue
        here, there = [new for new, _ in pairs], [old for _, old in pairs]
        compared = compare(here, there, samples, seed)
        found[name] = {
            "questions": len(pairs),
            "same_context": sum(new["context"] == old["context"] for new, old in pairs),
            "values": {
                metric: {
                    "baseline": ev.mean([r["scores"][metric] for r in there]),
                    "here": ev.mean([r["scores"][metric] for r in here]),
                }
                for metric in METRICS
            },
            **compared,
            "contribution": {
                metric: compared["metrics"][metric]["difference"]
                * len(pairs)
                / len(records)
                for metric in METRICS
            },
        }
    return found
