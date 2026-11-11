"""Descriptive statistics of QASPER splits.

Every number in docs/qasper_stats.md is produced by the functions in this module.
A split is the parsed JSON file: a dict mapping paper ID to a paper record.
"""

import math
import re
from collections import Counter

FLOAT_PREFIX = "FLOAT SELECTED"
PLACEHOLDER = re.compile(
    r"\b(BIBREF|INLINEFORM|DISPLAYFORM|TABREF|FIGREF|SECREF|EQREF|UNKREF)\d+"
)
DOLLAR_MATH = re.compile(r"\$[^$\n]{1,80}\$")
ANSWER_TYPES = ("extractive", "free_form", "yes_no", "unanswerable")


def normalise(text: str) -> str:
    """Collapse runs of whitespace and strip the ends."""
    return " ".join(text.split())


def percentile(values: list[int], q: float) -> int:
    """Nearest-rank percentile: the smallest value with at least q% at or below it."""
    if not values:
        raise ValueError("percentile of an empty list")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def summary(values: list[int]) -> dict[str, float]:
    return {
        "mean": sum(values) / len(values),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p99": percentile(values, 99),
        "max": max(values),
    }


def answer_types(answer: dict) -> list[str]:
    """All answer types an annotation carries. v0.3 is meant to have exactly one.

    `yes_no` is tested against None: False is a real "No" answer, not a missing value.
    """
    found = []
    if answer["extractive_spans"]:
        found.append("extractive")
    if answer["free_form_answer"]:
        found.append("free_form")
    if answer["yes_no"] is not None:
        found.append("yes_no")
    if answer["unanswerable"]:
        found.append("unanswerable")
    return found


def paragraphs_of(paper: dict) -> list[str]:
    return [p for section in paper["full_text"] for p in section["paragraphs"]]


def count_basic(split: dict) -> dict[str, int]:
    """Counts that need no paper text. The only statistics taken from the test split."""
    questions = [qa for paper in split.values() for qa in paper["qas"]]
    return {
        "papers": len(split),
        "questions": len(questions),
        "answers": sum(len(qa["answers"]) for qa in questions),
    }


def corpus_stats(split: dict) -> dict:
    sections_per_paper, paragraphs_per_paper, words = [], [], []
    empty = duplicate_nonempty = total = 0
    papers_with_duplicates = 0
    placeholders = Counter()
    papers_with_placeholder = Counter()
    null_names = hierarchical_names = total_sections = 0
    papers_with_hierarchy = abstract_in_body = 0

    for paper in split.values():
        paragraphs = paragraphs_of(paper)
        sections_per_paper.append(len(paper["full_text"]))
        paragraphs_per_paper.append(len(paragraphs))
        total += len(paragraphs)

        nonempty = [p for p in paragraphs if p.strip()]
        empty += len(paragraphs) - len(nonempty)
        words.extend(len(p.split()) for p in nonempty)
        repeats = len(nonempty) - len(set(nonempty))
        duplicate_nonempty += repeats
        papers_with_duplicates += repeats > 0

        seen = set()
        for p in nonempty:
            kinds = [m.group(1) for m in PLACEHOLDER.finditer(p)]
            placeholders.update(kinds)
            seen.update(kinds)
            if DOLLAR_MATH.search(p):
                seen.add("$...$")
        papers_with_placeholder.update(seen)

        names = [section["section_name"] for section in paper["full_text"]]
        total_sections += len(names)
        null_names += sum(name is None for name in names)
        with_sep = sum(" ::: " in (name or "") for name in names)
        hierarchical_names += with_sep
        papers_with_hierarchy += with_sep > 0

        abstract = normalise(paper["abstract"])
        if abstract and abstract in {normalise(p) for p in nonempty}:
            abstract_in_body += 1

    return {
        "sections_per_paper": summary(sections_per_paper),
        "paragraphs_per_paper": summary(paragraphs_per_paper),
        "paragraphs": total,
        "empty_paragraphs": empty,
        "words_per_nonempty_paragraph": summary(words),
        "duplicate_nonempty_paragraphs": duplicate_nonempty,
        "papers_with_duplicate_paragraphs": papers_with_duplicates,
        "placeholder_occurrences": dict(placeholders.most_common()),
        "papers_with_placeholder": dict(papers_with_placeholder.most_common()),
        "sections": total_sections,
        "null_section_names": null_names,
        "hierarchical_section_names": hierarchical_names,
        "papers_with_hierarchical_names": papers_with_hierarchy,
        "papers_with_abstract_as_paragraph": abstract_in_body,
    }


def annotation_stats(split: dict) -> dict:
    answers_per_question = Counter()
    types = Counter()
    multi_type = no_type = 0
    multi_answer_questions = unanswerable_disagreement = 0
    all_unanswerable = any_unanswerable = 0
    evidence_per_answer = Counter()
    evidence_total = evidence_float = 0
    answerable = Counter()
    exact = Counter()
    normalised = Counter()
    rescued_by = Counter()
    questions = questions_with_text_evidence = 0

    for paper in split.values():
        paragraphs = [p for p in paragraphs_of(paper) if p.strip()]
        exact_counts = Counter(paragraphs)
        normalised_counts = Counter(normalise(p) for p in paragraphs)
        abstract = normalise(paper["abstract"])
        captions = {normalise(f["caption"]) for f in paper["figures_and_tables"]}
        section_names = {normalise(s["section_name"] or "") for s in paper["full_text"]}

        for qa in paper["qas"]:
            questions += 1
            answers = [a["answer"] for a in qa["answers"]]
            answers_per_question[len(answers)] += 1

            flags = [a["unanswerable"] for a in answers]
            any_unanswerable += any(flags)
            all_unanswerable += all(flags)
            if len(answers) > 1:
                multi_answer_questions += 1
                unanswerable_disagreement += any(flags) and not all(flags)

            question_has_text_evidence = False
            for answer in answers:
                found = answer_types(answer)
                types.update(found)
                multi_type += len(found) > 1
                no_type += len(found) == 0

                evidence = answer["evidence"]
                evidence_per_answer[min(len(evidence), 5)] += 1
                is_float = [e.startswith(FLOAT_PREFIX) for e in evidence]
                evidence_total += len(evidence)
                evidence_float += sum(is_float)

                if not answer["unanswerable"]:
                    if not evidence:
                        answerable["no evidence"] += 1
                    elif all(is_float):
                        answerable["figure/table only"] += 1
                    elif any(is_float):
                        answerable["text and figure/table"] += 1
                    else:
                        answerable["text only"] += 1

                for text in (
                    e for e, f in zip(evidence, is_float, strict=True) if not f
                ):
                    n_exact = exact_counts.get(text, 0)
                    n_norm = normalised_counts.get(normalise(text), 0)
                    exact[min(n_exact, 2)] += 1
                    normalised[min(n_norm, 2)] += 1
                    if n_norm:
                        question_has_text_evidence = True
                    else:
                        key = normalise(text)
                        if key == abstract:
                            rescued_by["equals the abstract"] += 1
                        elif key in captions:
                            rescued_by["equals a caption"] += 1
                        elif key in section_names:
                            rescued_by["equals a section name"] += 1
                        elif any(key in normalise(p) for p in paragraphs):
                            rescued_by["part of a paragraph"] += 1
                        else:
                            rescued_by["not found"] += 1
            questions_with_text_evidence += question_has_text_evidence

    return {
        "questions": questions,
        "answers_per_question": dict(sorted(answers_per_question.items())),
        "answer_types": {t: types.get(t, 0) for t in ANSWER_TYPES},
        "answers_with_several_types": multi_type,
        "answers_with_no_type": no_type,
        "questions_with_several_answers": multi_answer_questions,
        "questions_disagreeing_on_unanswerable": unanswerable_disagreement,
        "questions_any_unanswerable": any_unanswerable,
        "questions_all_unanswerable": all_unanswerable,
        "evidence_per_answer": dict(sorted(evidence_per_answer.items())),
        "evidence_entries": evidence_total,
        "evidence_entries_float": evidence_float,
        "answerable_answers_by_evidence": dict(answerable.most_common()),
        "text_evidence_exact_matches": dict(sorted(exact.items())),
        "text_evidence_normalised_matches": dict(sorted(normalised.items())),
        "unmatched_text_evidence": dict(rescued_by.most_common()),
        "questions_with_matched_text_evidence": questions_with_text_evidence,
    }


def question_stats(split: dict) -> dict:
    """Per-question view used to decide the evaluation rules.

    A question is scorable for paragraph retrieval if at least one annotator gave
    text evidence that maps to a paragraph. Unscorable questions are sorted by the
    first reason that applies. For questions where two or more annotators gave
    mapped text evidence, their paragraph sets are compared pairwise.
    """
    reasons = Counter()
    agreement = Counter()

    for paper in split.values():
        paragraphs = {normalise(p) for p in paragraphs_of(paper) if p.strip()}
        for qa in paper["qas"]:
            answers = [a["answer"] for a in qa["answers"]]
            mapped_sets = []
            kinds = set()
            for answer in answers:
                mapped = set()
                for entry in answer["evidence"]:
                    if entry.startswith(FLOAT_PREFIX):
                        kinds.add("float")
                    elif normalise(entry) in paragraphs:
                        mapped.add(normalise(entry))
                    else:
                        kinds.add("heading")
                if mapped:
                    mapped_sets.append(mapped)

            if mapped_sets:
                reasons["scorable"] += 1
            elif all(a["unanswerable"] for a in answers):
                reasons["every annotator said unanswerable"] += 1
            elif "float" in kinds:
                reasons["only figure/table evidence"] += 1
            elif "heading" in kinds:
                reasons["only section names as evidence"] += 1
            else:
                reasons["answerable but no evidence given"] += 1

            if len(mapped_sets) >= 2:
                pairs = [
                    (a, b)
                    for i, a in enumerate(mapped_sets)
                    for b in mapped_sets[i + 1 :]
                ]
                if all(a == b for a, b in pairs):
                    agreement["identical paragraph sets"] += 1
                elif all(a & b for a, b in pairs):
                    agreement["overlapping but different"] += 1
                else:
                    agreement["at least one pair with nothing in common"] += 1

    return {
        "scorability": dict(reasons.most_common()),
        "annotator_evidence_agreement": dict(agreement.most_common()),
    }


def split_overlap(ids_by_split: dict[str, set[str]]) -> dict[str, int]:
    names = sorted(ids_by_split)
    return {
        f"{a} & {b}": len(ids_by_split[a] & ids_by_split[b])
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    }
