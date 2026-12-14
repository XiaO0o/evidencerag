"""Check the database POST /ask reads against the files and the recorded rankings.

Usage:
    python scripts/check_db.py experiments/2026-12-11_answers-opus-v1-k10

The experiment is the answer experiment the API serves. The database comes from
--database-url, else DATABASE_URL, else the local server. Nothing calls the Claude API.
Writes db_check.json to the experiment folder, with IDs, scores and counts and no paper
text. Exits with an error if a check fails.

1. The load. For train and dev, the papers, every paragraph (its fields, its position,
   whether it is the abstract, the hash of its text) and every vector in the database
   equal the corpus files and the embedding store; the loads record those files.
2. The rankings. Every recorded experiment of train and dev whose retriever is part of
   the served one, the reranking aside (BM25, dense retrieval and their fusion), ranks
   its recorded questions again from the database, with the retrievers the API builds.
   The first ten of each question are compared with the recorded ones. For dense
   retrieval, pgvector's scores are also compared with numpy's for every question.
3. The reranker's input. For every train question of the stored contexts, the first
   `depth` paragraphs of the first stage, from the database, are compared with the
   paragraphs of its contexts, which the reranker only reorders.

pgvector and numpy add the 1,024 products of a score in a different order, so their
scores differ in the last digits, and paragraphs with nearly equal scores can swap. A
ranking that differs from the record is therefore ranked again with numpy, from the
files, for the same question vector. If numpy gives the record, the difference comes
from pgvector's arithmetic, and it is listed with the scores of the paragraphs that
moved. For a reranker input that differs, the reranker is run on that question, to see
whether the paragraphs given to Claude change. Any other difference fails the check.

Needs the db and dense extras. Run from the repository root.
"""

import argparse
import json
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from evidencerag import ask, dense
from evidencerag import contexts as ctx
from evidencerag import evaluation as ev
from evidencerag.provenance import git_state
from evidencerag.qasper_process import abstract_id
from evidencerag.qasper_source import VERSION
from evidencerag.retrieval import (
    configs_within,
    dense_settings,
    dense_stores,
    make_retriever,
    without_abstract,
)

EXTRAS = 'python -m pip install -e ".[db,dense]"'
EXPERIMENTS = Path("experiments")
RECORDED = Path("data/experiments")
METHODS = ("bm25", "dense", "fusion")
LISTED = 20  # differences listed in the record, at most


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def ids(results: list[dict]) -> list[str]:
    return [result["paragraph_id"] for result in results]


def order(scores: list[float]) -> list[int]:
    """Positions by score, ties in the order of the paper, as search_dense ranks."""
    return sorted(range(len(scores)), key=lambda i: -scores[i])


class CachingEncoder:
    """The question encoder, computing each question's vector once."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.vectors: dict[str, np.ndarray] = {}

    def encode_query(self, text: str) -> np.ndarray:
        if text not in self.vectors:
            self.vectors[text] = self.encoder.encode_query(text)
        return self.vectors[text]

    def __getattr__(self, name: str):
        return getattr(self.encoder, name)


class Scoring:
    """The served retriever's dense backend: pgvector scores, or numpy inside `numpy()`."""

    def __init__(self, backend: dense.Backend, files_store: dense.EmbeddingStore):
        self.backend = backend
        self.database_store = backend.store
        self.files_store = files_store

    @contextmanager
    def numpy(self):
        """Inside the block, numpy scores the files' vectors, for the same questions."""
        self.backend.store = self.files_store
        try:
            yield
        finally:
            self.backend.store = self.database_store

    def moved(
        self, units: list[dict], question: str, recorded: list[str], ranked: list[str]
    ) -> list[dict]:
        """pgvector's and numpy's scores of the paragraphs that are not in their place."""
        moved = [
            p for i, p in enumerate(ranked) if i >= len(recorded) or recorded[i] != p
        ]
        moved += [
            p
            for i, p in enumerate(recorded)
            if (i >= len(ranked) or ranked[i] != p) and p not in moved
        ]
        by_id = {unit["paragraph_id"]: unit for unit in units}
        chosen = [by_id[p] for p in moved]
        query = self.backend.encoder.vectors[question]
        return [
            {"paragraph_id": p, "pgvector": a, "numpy": b}
            for p, a, b in zip(
                moved,
                self.database_store.scores(chosen, query),
                self.files_store.scores(chosen, query),
                strict=True,
            )
        ]


def check_load(db, connection, files) -> dict:
    """Compare a loaded split, paragraph by paragraph, with the files it came from."""
    units, vectors = db.read_split(files)
    rows = {
        row["paragraph_id"]: row
        for row in db.stored_paragraphs(connection, files.split)
    }
    stored = db.stored_vectors(connection, files.store.name, files.split)
    papers = {
        paper_id
        for (paper_id,) in connection.execute(
            "SELECT paper_id FROM papers WHERE split = %s", (files.split,)
        )
    }
    loads = [load for load in db.read_loads(connection) if load["split"] == files.split]
    recorded = files.describe()
    load_matches = len(loads) == 1 and all(
        loads[0][name] == recorded[name] for name in db.LOAD_COLUMNS
    )
    different = []
    positions: dict[str, int] = {}
    paragraphs_equal = vectors_equal = 0
    for unit in units:
        paper_id, paragraph_id = unit["paper_id"], unit["paragraph_id"]
        positions[paper_id] = positions.get(paper_id, -1) + 1
        row = rows.get(paragraph_id)
        same = (
            row is not None
            and all(row[name] == unit[name] for name in db.UNIT_COLUMNS)
            and row["position"] == positions[paper_id]
            and row["is_abstract"] == (paragraph_id == abstract_id(paper_id))
            and row["text_sha256"] == db.text_sha256(unit["text"])
        )
        vector = stored.get(paragraph_id)
        same_vector = vector is not None and np.array_equal(
            vector, vectors[paragraph_id]
        )
        paragraphs_equal += same
        vectors_equal += same_vector
        if not (same and same_vector):
            different.append(paragraph_id)
    in_files = {unit["paper_id"] for unit in units}
    return {
        "split": files.split,
        "papers": len(papers),
        "paragraphs": len(rows),
        "vectors": len(stored),
        "files": {"papers": len(in_files), "paragraphs": len(units)},
        "paragraphs_equal": paragraphs_equal,
        "vectors_equal": vectors_equal,
        "load_records_the_files": load_matches,
        "different": different[:LISTED],
        "passed": (
            not different
            and papers == in_files
            and len(rows) == len(units)
            and len(stored) == len(units)
            and load_matches
        ),
    }


def recorded_experiments(db, served: dict) -> list[dict]:
    """Configs of recorded train and dev experiments whose retriever is part of `served`."""
    within = configs_within(served)
    found = []
    for path in sorted(EXPERIMENTS.glob("*/config.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        retriever = config.get("retriever")
        if (
            retriever is not None
            and retriever["method"] in METHODS
            and retriever in within
            and config.get("split") in db.SPLITS
        ):
            found.append({"id": path.parent.name} | config)
    return found


def check_rankings(config: dict, papers, scoring: Scoring) -> dict:
    """Rank the recorded questions of an experiment again, from the database."""
    path = RECORDED / config["id"] / "per_question.jsonl"
    if not path.exists():
        sys.exit(f"{path} not found; it is written when the run is recorded")
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    retriever = make_retriever(config["retriever"])
    depth = max(config["ks"])
    is_dense = config["retriever"]["method"] == "dense"
    rank_abstract = config["retriever"].get("rank_abstract", True)
    equal, differences = 0, []
    largest_difference, differ_from_numpy = 0.0, []
    for record in records:
        units = papers[record["paper_id"]]
        question = record["question"]
        ranked = ids(retriever(units, question, top_k=depth))
        if ranked == record["retrieved"]:
            equal += 1
        else:
            with scoring.numpy():
                by_numpy = ids(retriever(units, question, top_k=depth))
            difference = {
                "question_id": record["question_id"],
                "paper_id": record["paper_id"],
                "recorded": record["retrieved"],
                "database": ranked,
                "numpy_gives_the_record": by_numpy == record["retrieved"],
            }
            if is_dense:
                difference["scores"] = scoring.moved(
                    units, question, record["retrieved"], ranked
                )
            differences.append(difference)
        if is_dense:
            ranked_units = units if rank_abstract else without_abstract(units)
            if not ranked_units:
                continue
            query = scoring.backend.encoder.vectors[question]
            by_pgvector = scoring.database_store.scores(ranked_units, query)
            by_numpy_scores = scoring.files_store.scores(ranked_units, query)
            largest_difference = max(
                largest_difference,
                *(
                    abs(a - b)
                    for a, b in zip(by_pgvector, by_numpy_scores, strict=True)
                ),
            )
            if order(by_pgvector) != order(by_numpy_scores):
                differ_from_numpy.append(record["question_id"])
    explained = sum(d["numpy_gives_the_record"] for d in differences)
    result = {
        "experiment": config["id"],
        "split": config["split"],
        "method": config["retriever"]["method"],
        "first": depth,
        "questions": len(records),
        "equal": equal,
        "explained_by_arithmetic": explained,
        "unexplained": len(differences) - explained,
        "different": differences[:LISTED],
    }
    if is_dense:
        result |= {
            "largest_score_difference_from_numpy": largest_difference,
            "full_rankings_differing_from_numpy": len(differ_from_numpy),
            "questions_differing_from_numpy": differ_from_numpy[:LISTED],
        }
    return result


def check_reranker_input(
    setting, papers, processed: Path, scoring: Scoring
) -> dict | None:
    """Whether the first stage gives the stored contexts' paragraphs, from the database."""
    if setting.retriever["method"] != "rerank":
        return None
    contexts, _ = ctx.load(setting.retrieval, "train")
    questions = {
        question["question_id"]: question
        for question in ev.load_annotations(processed / "annotations-train.jsonl")
    }
    first_stage = make_retriever(setting.retriever["first_stage"])
    depth = setting.retriever["depth"]
    served = None
    equal, differences = 0, []
    for question_id, ranked in contexts.items():
        question = questions[question_id]
        units = papers[question["paper_id"]]
        head = ids(first_stage(units, question["question"], top_k=depth))
        if set(head) == set(ranked[:depth]):
            equal += 1
            continue
        with scoring.numpy():
            head_numpy = ids(first_stage(units, question["question"], top_k=depth))
        if served is None:
            served = make_retriever(setting.retriever)  # loads the reranker
        given = ids(served(units, question["question"], top_k=setting.k))
        differences.append(
            {
                "question_id": question_id,
                "paper_id": question["paper_id"],
                "contexts": ranked[:depth],
                "database": head,
                "numpy_gives_the_contexts": set(head_numpy) == set(ranked[:depth]),
                "given_to_claude": given,
                "given_to_claude_unchanged": given == ranked[: setting.k],
            }
        )
    explained = sum(d["numpy_gives_the_contexts"] for d in differences)
    return {
        "retrieval": setting.retrieval,
        "split": "train",
        "first": depth,
        "given_to_claude": setting.k,
        "questions": len(contexts),
        "equal": equal,
        "explained_by_arithmetic": explained,
        "unexplained": len(differences) - explained,
        "given_to_claude_changed": sum(
            not d["given_to_claude_unchanged"] for d in differences
        ),
        "different": differences[:LISTED],
    }


def differences_line(result: dict) -> str:
    differ = result["explained_by_arithmetic"] + result["unexplained"]
    if not differ:
        return ""
    return (
        f"; {differ} {'differs' if differ == 1 else 'differ'}, "
        f"{result['explained_by_arithmetic']} from pgvector's arithmetic "
        "(numpy, for the same question vector, gives the record)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path, help="the answer experiment served")
    parser.add_argument("--database-url", help="default: DATABASE_URL, else local")
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        from evidencerag import database as db

        setting = ask.load_setting(args.experiment)
        stores = dense_stores(setting.retriever)
        if len(stores) != 1:
            sys.exit(f"{args.experiment}: the database holds the vectors of one store")
        store = dense.EMBEDDINGS_DIR / stores[0]
        url = db.database_url(args.database_url)
        data = db.Database(url)
    except ImportError as error:
        sys.exit(f"{error}; install the extras: {EXTRAS}")
    except (FileNotFoundError, ValueError, db.DatabaseError) as error:
        sys.exit(str(error))

    with db.connect(url, vectors=True) as connection:
        loads = [
            check_load(
                db,
                connection,
                db.SplitFiles(split, args.processed / f"corpus-{split}.jsonl", store),
            )
            for split in db.SPLITS
        ]
    for load in loads:
        print(
            f"load, {load['split']}: {load['papers']:,} papers, "
            f"{load['paragraphs']:,} paragraphs, {load['vectors']:,} vectors; equal "
            f"to the files: {load['paragraphs_equal']:,} paragraphs, "
            f"{load['vectors_equal']:,} vectors; the load records the files: "
            f"{'yes' if load['load_records_the_files'] else 'NO'}"
        )

    papers = db.Papers(data)
    vector_store = db.VectorStore(data, stores[0])
    dense.use_stores(lambda settings: vector_store)
    dense_part = next(
        p for p in configs_within(setting.retriever) if p["method"] == "dense"
    )
    backend = dense.get_backend(dense_settings(dense_part))  # loads the model
    backend.encoder = CachingEncoder(backend.encoder)
    scoring = Scoring(backend, dense.EmbeddingStore(store))

    rankings = []
    for config in recorded_experiments(db, setting.retriever):
        result = check_rankings(config, papers, scoring)
        rankings.append(result)
        line = (
            f"{result['experiment']} ({result['split']}, {result['method']}): "
            f"{result['equal']:,} of {result['questions']:,} equal to the record"
            + differences_line(result)
        )
        if "largest_score_difference_from_numpy" in result:
            line += (
                f"; scores against numpy's: largest difference "
                f"{result['largest_score_difference_from_numpy']:.1e}, "
                f"{result['full_rankings_differing_from_numpy']} full rankings differ"
            )
        print(line, flush=True)
    reranker_input = check_reranker_input(setting, papers, args.processed, scoring)
    if reranker_input is not None:
        print(
            f"reranker input ({reranker_input['retrieval']}, train, first "
            f"{reranker_input['first']}): {reranker_input['equal']:,} of "
            f"{reranker_input['questions']:,} equal to the stored contexts"
            + differences_line(reranker_input)
            + f"; the {reranker_input['given_to_claude']} paragraphs given to Claude "
            f"change for {reranker_input['given_to_claude_changed']}"
        )

    passed = (
        all(load["passed"] for load in loads)
        and bool(rankings)
        and all(result["unexplained"] == 0 for result in rankings)
        and (reranker_input is None or reranker_input["unexplained"] == 0)
    )
    check = {
        "experiment": setting.experiment,
        "checked_at": now(),
        **git_state(),
        "database": data.describe(),
        "load": loads,
        "rankings": rankings,
        "reranker_input": reranker_input,
        "seconds": round(time.perf_counter() - started, 1),
        "passed": passed,
    }
    data.close()
    path = args.experiment / "db_check.json"
    path.write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    print(f"{'passed' if passed else 'FAILED'}; wrote {path} in {check['seconds']} s")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
