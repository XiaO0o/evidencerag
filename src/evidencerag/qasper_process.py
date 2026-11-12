"""Turn raw QASPER papers into a retrievable corpus and, separately, annotations.

The corpus holds paragraphs with stable IDs and nothing else. The annotations hold
questions, answers and the paragraph IDs their evidence maps to. Retrieval code reads
only the corpus, so gold answers and evidence cannot leak into what is retrieved.

Paragraph IDs are positions in the raw file, never derived from text:

    <paper_id>:s<section index>:p<paragraph index>    e.g. 1909.00694:s08:p002
    <paper_id>:abs                                    the abstract

Both indices start at 0, so `s08:p002` is `full_text[8]["paragraphs"][2]`.
Empty paragraphs keep their index but are not written to the corpus.
"""

from evidencerag.qasper_stats import FLOAT_PREFIX, answer_types, normalise

ABSTRACT_SECTION_NAME = "Abstract"


def paragraph_id(paper_id: str, section_index: int, paragraph_index: int) -> str:
    return f"{paper_id}:s{section_index:02d}:p{paragraph_index:03d}"


def abstract_id(paper_id: str) -> str:
    return f"{paper_id}:abs"


def build_corpus(paper_id: str, paper: dict) -> list[dict]:
    """Retrievable units of one paper: the abstract, then every non-empty paragraph."""
    units = []
    if paper["abstract"].strip():
        units.append(
            {
                "paragraph_id": abstract_id(paper_id),
                "paper_id": paper_id,
                "section_index": None,
                "paragraph_index": None,
                "section_name": ABSTRACT_SECTION_NAME,
                "text": paper["abstract"],
            }
        )
    for s, section in enumerate(paper["full_text"]):
        for p, text in enumerate(section["paragraphs"]):
            if not text.strip():
                continue
            units.append(
                {
                    "paragraph_id": paragraph_id(paper_id, s, p),
                    "paper_id": paper_id,
                    "section_index": s,
                    "paragraph_index": p,
                    "section_name": section["section_name"],
                    "text": text,
                }
            )
    return units


def _body_index(paper_id: str, paper: dict) -> dict[str, list[str]]:
    """Whitespace-normalised paragraph text -> IDs of the body paragraphs with that text."""
    index: dict[str, list[str]] = {}
    for unit in build_corpus(paper_id, paper):
        if unit["section_index"] is not None:
            index.setdefault(normalise(unit["text"]), []).append(unit["paragraph_id"])
    return index


def map_evidence(entry: str, body_index: dict, section_names: set[str]) -> dict:
    """Classify one evidence string and map it to paragraph IDs where possible.

    Only `paragraph` entries carry IDs. The other kinds are kept so that excluded
    evidence can be counted, but they never become retrieval targets.
    """
    if entry.startswith(FLOAT_PREFIX):
        return {"kind": "figure_or_table", "text": entry, "paragraph_ids": []}
    key = normalise(entry)
    if key in body_index:
        return {"kind": "paragraph", "text": entry, "paragraph_ids": body_index[key]}
    if key in section_names:
        return {"kind": "section_name", "text": entry, "paragraph_ids": []}
    return {"kind": "unmatched", "text": entry, "paragraph_ids": []}


def build_annotations(paper_id: str, paper: dict) -> list[dict]:
    """Questions of one paper with every annotator's answer and mapped evidence."""
    body_index = _body_index(paper_id, paper)
    section_names = {normalise(s["section_name"] or "") for s in paper["full_text"]}
    questions = []
    for qa in paper["qas"]:
        answers = []
        for annotation in qa["answers"]:
            answer = annotation["answer"]
            evidence = [
                map_evidence(e, body_index, section_names) for e in answer["evidence"]
            ]
            types = answer_types(answer)
            answers.append(
                {
                    "annotation_id": annotation["annotation_id"],
                    "answer_type": types[0] if len(types) == 1 else None,
                    "unanswerable": answer["unanswerable"],
                    "extractive_spans": answer["extractive_spans"],
                    "yes_no": answer["yes_no"],
                    "free_form_answer": answer["free_form_answer"],
                    "evidence": evidence,
                    "evidence_paragraph_ids": sorted(
                        {pid for e in evidence for pid in e["paragraph_ids"]}
                    ),
                    "highlighted_evidence": answer["highlighted_evidence"],
                }
            )
        questions.append(
            {
                "question_id": qa["question_id"],
                "paper_id": paper_id,
                "question": qa["question"],
                "answers": answers,
            }
        )
    return questions


def process_split(split: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (papers, corpus, annotations) for a parsed split file."""
    papers, corpus, annotations = [], [], []
    for paper_id, paper in split.items():
        units = build_corpus(paper_id, paper)
        corpus.extend(units)
        annotations.extend(build_annotations(paper_id, paper))
        papers.append(
            {"paper_id": paper_id, "title": paper["title"], "units": len(units)}
        )
    return papers, corpus, annotations


def summarise(split: dict, corpus: list[dict], annotations: list[dict]) -> dict:
    raw_paragraphs = sum(
        len(s["paragraphs"]) for p in split.values() for s in p["full_text"]
    )
    body = sum(u["section_index"] is not None for u in corpus)
    kinds = {"paragraph": 0, "figure_or_table": 0, "section_name": 0, "unmatched": 0}
    several = 0
    for q in annotations:
        for a in q["answers"]:
            for e in a["evidence"]:
                kinds[e["kind"]] += 1
                several += len(e["paragraph_ids"]) > 1
    answers = [a for q in annotations for a in q["answers"]]
    return {
        "papers": len(split),
        "raw_paragraphs": raw_paragraphs,
        "empty_paragraphs_skipped": raw_paragraphs - body,
        "body_paragraphs": body,
        "abstracts": len(corpus) - body,
        "corpus_units": len(corpus),
        "questions": len(annotations),
        "answers": len(answers),
        "answers_without_single_type": sum(a["answer_type"] is None for a in answers),
        "evidence_by_kind": kinds,
        "evidence_mapped_to_several_paragraphs": several,
        "scorable_questions": sum(
            any(a["evidence_paragraph_ids"] for a in q["answers"]) for q in annotations
        ),
    }
