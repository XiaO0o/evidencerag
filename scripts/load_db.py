"""Load the papers, paragraphs and paragraph vectors that POST /ask reads into PostgreSQL.

Usage:
    python scripts/load_db.py experiments/2026-12-11_answers-opus-v1-k10
    python scripts/load_db.py experiments/<id> --database-url postgresql://localhost:5432/evidencerag

The experiment is the recorded answer experiment the API serves. Its retriever names the
embedding store whose vectors are loaded (data/embeddings/<store>/). Train and dev are
loaded from data/processed/qasper-v0.3/ and that store; test is not loaded.

The files are checked against each other first: the vectors were built from this
corpus file, one for every paragraph, each from its current text. Each split is then
loaded in one transaction and recorded with the checksums of its files. A split loaded
before from the same files is left as it is; one loaded from other files is refused.

The database comes from --database-url, else DATABASE_URL, else the local server
(postgresql://localhost:5432/evidencerag). What the schema has and the database does
not is created: all of it the first time, and on a database loaded before, the tables
added since, such as queries, where the API logs each question. Loads are left as
they are. Needs the db extra. Run from the repository root.
"""

import argparse
import sys
import time
from pathlib import Path

from evidencerag import ask
from evidencerag.dense import EMBEDDINGS_DIR
from evidencerag.provenance import git_state
from evidencerag.qasper_source import VERSION
from evidencerag.retrieval import dense_stores

EXTRAS = 'python -m pip install -e ".[db]"'


def store_of(experiment: Path) -> Path:
    """The embedding store of the experiment's retriever; there must be exactly one."""
    stores = dense_stores(ask.load_setting(experiment).retriever)
    if len(stores) != 1:
        raise ValueError(
            f"{experiment}: its retriever uses {len(stores)} embedding stores; "
            "the database holds the vectors of exactly one"
        )
    return EMBEDDINGS_DIR / stores[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path, help="the answer experiment served")
    parser.add_argument("--database-url", help="default: DATABASE_URL, else local")
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()

    try:
        from evidencerag import database as db
    except ImportError as error:
        sys.exit(f"{error}; install the extra: {EXTRAS}")
    try:
        store = store_of(args.experiment)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
    url = db.database_url(args.database_url)
    provenance = git_state()
    if provenance["uncommitted_code_changes"]:
        print("note: the code differs from its commit; the loads record that")
    try:
        with db.connect(url) as connection:
            logged = db.has_table(connection, "queries")
            db.create_schema(connection)
            if not logged:
                print("queries: created the table where the API logs each question")
            for split in db.SPLITS:
                files = db.SplitFiles(
                    split, args.processed / f"corpus-{split}.jsonl", store
                )
                started = time.perf_counter()
                loaded = db.load_split(connection, files, provenance)
                if loaded:
                    print(
                        f"{split}: loaded into {db.where(url)} in "
                        f"{time.perf_counter() - started:.1f} s"
                    )
                else:
                    print(f"{split}: loaded before from the same files; unchanged")
            loads = db.read_loads(connection)
            server = db.server_info(connection)
    except (FileNotFoundError, db.DatabaseError) as error:
        sys.exit(str(error))
    print(
        f"{db.where(url)}: PostgreSQL {server['postgresql']}, "
        f"pgvector {server['pgvector']}"
    )
    for load in loads:
        print(
            f"  {load['split']}: {load['papers']:,} papers, {load['paragraphs']:,} "
            f"paragraphs with vectors of {load['store']}, from {load['corpus_file']} "
            f"(sha256 {load['corpus_sha256'][:12]}), loaded {load['loaded_at']} at "
            f"{(load['git_commit'] or 'no commit')[:7]}"
        )


if __name__ == "__main__":
    main()
