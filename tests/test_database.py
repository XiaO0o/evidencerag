"""Tests for the database POST /ask reads and logs to (evidencerag.database).

Most use a real PostgreSQL: the test database and the made-up corpus of conftest.py;
without a test database they are skipped, except in CI. The few that need no server
say so.
"""

import json
import re
import time
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from evidencerag import dense
from evidencerag.qasper_source import sha256_of


def table_counts(db, url) -> dict:
    with db.connect(url) as connection:
        return {
            table: connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            for table in ("loads", "papers", "paragraphs", "embeddings")
        }


def test_the_load_holds_every_paragraph_and_vector_as_the_files(
    db, database_url, database_files, made_up_corpus, served_store
):
    with db.connect(database_url) as connection:
        db.create_schema(connection)
        for split in db.SPLITS:
            assert db.load_split(connection, database_files[split], {"git_commit": "c"})
        for split, units in made_up_corpus.items():
            rows = db.stored_paragraphs(connection, split)
            assert [{k: row[k] for k in db.UNIT_COLUMNS} for row in rows] == units
            vectors = db.stored_vectors(connection, served_store, split)
            stored = np.load(database_files[split].vectors)
            for row, unit in enumerate(units):
                assert np.array_equal(vectors[unit["paragraph_id"]], stored[row])
        train = db.stored_paragraphs(connection, "train")
        loads = db.read_loads(connection)
    assert [row["position"] for row in train] == [0, 1, 2, 3, 0, 1]
    assert [row["is_abstract"] for row in train] == [1, 0, 0, 0, 1, 0]
    assert [row["section_name"] for row in train][1:3] == [None, ""]  # kept apart
    assert train[1]["text_sha256"] == db.text_sha256(made_up_corpus["train"][1]["text"])
    assert [load["split"] for load in loads] == ["dev", "train"]
    assert loads[1] | {"loaded_at": None} == database_files["train"].describe() | {
        "split": "train",
        "papers": 2,
        "paragraphs": 6,
        "loaded_at": None,
        "git_commit": "c",
        "uncommitted_code_changes": None,
    }


def test_loading_the_same_files_again_changes_nothing(db, database_url, database_files):
    with db.connect(database_url) as connection:
        db.create_schema(connection)
        assert db.load_split(connection, database_files["train"], {})
        before = db.read_loads(connection)
        assert not db.load_split(connection, database_files["train"], {})
        assert db.read_loads(connection) == before
    assert table_counts(db, database_url) == {
        "loads": 1,
        "papers": 2,
        "paragraphs": 6,
        "embeddings": 6,
    }


def test_other_files_are_not_loaded_over_a_split(
    db, database_url, database_files, write_database_files, served_store, tmp_path
):
    with db.connect(database_url) as connection:
        db.create_schema(connection)
        db.load_split(connection, database_files["train"], {})
        first = db.stored_vectors(connection, served_store, "train")
        other = write_database_files(tmp_path / "other", salt="other")
        with pytest.raises(db.LoadRefused, match="other files.*vectors_sha256"):
            db.load_split(connection, other["train"], {})
        after = db.stored_vectors(connection, served_store, "train")
    assert all(np.array_equal(after[k], first[k]) for k in first)


def test_files_that_disagree_are_refused_before_anything_is_written(
    db, database_url, database_files
):
    train = database_files["train"]
    train.corpus.write_text(train.corpus.read_text().replace("fifteen", "sixteen"))
    with db.connect(database_url) as connection:
        db.create_schema(connection)
        with pytest.raises(db.LoadRefused, match="built from another corpus-train"):
            db.load_split(connection, train, {})
        manifest = json.loads(train.manifest.read_text())
        manifest["corpus_sha256"] = sha256_of(train.corpus)
        train.manifest.write_text(json.dumps(manifest))
        with pytest.raises(db.LoadRefused, match="a:s00:p000 changed since"):
            db.load_split(connection, train, {})
        with pytest.raises(db.LoadRefused, match="only train and dev"):
            db.load_split(
                connection, db.SplitFiles("test", train.corpus, train.store), {}
            )
    assert table_counts(db, database_url) == {
        "loads": 0,
        "papers": 0,
        "paragraphs": 0,
        "embeddings": 0,
    }


def test_papers_gives_a_paper_s_units_in_corpus_order(
    db, loaded_database, made_up_corpus
):
    papers = db.Papers(loaded_database)
    assert len(papers) == 3 and list(papers) == ["a", "b", "c"]
    assert "a" in papers and "z" not in papers
    assert papers["a"] == made_up_corpus["train"][:4]
    assert papers["c"] == made_up_corpus["dev"]
    assert papers.get("z") is None
    with pytest.raises(KeyError):
        papers["z"]


def test_the_database_must_hold_train_and_dev(db, database_url, database_files):
    with pytest.raises(db.NotLoaded, match="holds nothing"):
        db.Database(database_url)
    with db.connect(database_url) as connection:
        db.create_schema(connection)
        db.load_split(connection, database_files["train"], {})
    with pytest.raises(db.NotLoaded, match="holds train, not train and dev"):
        db.Database(database_url)


def test_an_unreachable_database_is_reported_with_the_reason(db):
    message = (
        "cannot connect to the database at 127.0.0.1:1/nothing_test: Connection "
        "refused (Is the server running on that host and accepting TCP/IP connections?)"
    )
    with pytest.raises(db.Unavailable, match=f"^{re.escape(message)}$"):
        db.Database("postgresql://127.0.0.1:1/nothing_test")


def test_a_missing_database_is_reported_by_name(db, database_url):
    from psycopg.conninfo import make_conninfo

    name = "evidencerag_missing_test"
    message = f'/{name}: database "{name}" does not exist'
    with pytest.raises(db.Unavailable, match=f"{re.escape(message)}$"):
        db.Database(make_conninfo(database_url, dbname=name))


def test_the_servers_reason_comes_before_a_refused_address(db):
    import psycopg

    tried = "connection failed: connection to server at"
    error = psycopg.OperationalError(
        f'{tried} "::1", port 5432 failed: Connection refused\n'
        "\tIs the server running on that host and accepting TCP/IP connections?\n"
        "Multiple connection attempts failed. All failures were:\n"
        f"- host: 'localhost', port: '5432', hostaddr: '127.0.0.1': {tried} "
        f'"127.0.0.1", port 5432 failed: FATAL:  database "x" does not exist\n'
        f"- host: 'localhost', port: '5432', hostaddr: '::1': {tried} "
        '"::1", port 5432 failed: Connection refused\n'
        "\tIs the server running on that host and accepting TCP/IP connections?"
    )
    assert db.failure_reason(error) == 'database "x" does not exist'
    assert db.failure_reason(psycopg.OperationalError("")) == "OperationalError"


def test_pgvector_scores_as_numpy_does(
    db, loaded_database, database_files, made_up_encoder, served_store
):
    store = db.VectorStore(loaded_database, served_store)
    units = db.Papers(loaded_database)["a"]
    query = made_up_encoder.encode_query("How many words has the seed lexicon?")
    by_pgvector = store.scores(units, query)
    files = dense.EmbeddingStore(database_files["train"].store)
    by_numpy = [float(score) for score in files.vectors(units) @ query]
    assert np.allclose(by_pgvector, by_numpy, rtol=0, atol=1e-6)
    order = sorted(range(len(units)), key=lambda i: -by_pgvector[i])
    assert order == sorted(range(len(units)), key=lambda i: -by_numpy[i])
    assert store.scores([], query) == []


def test_the_vector_store_refuses_what_it_does_not_hold(
    db, loaded_database, made_up_corpus, made_up_encoder, served_store
):
    with pytest.raises(db.NotLoaded, match="no vectors of other-store"):
        db.VectorStore(loaded_database, "other-store")
    store = db.VectorStore(loaded_database, served_store)
    query = made_up_encoder.encode_query("question")
    elsewhere = dict(made_up_corpus["train"][1], paragraph_id="z:s00:p000")
    with pytest.raises(dense.MissingEmbeddings, match="no vector for z:s00:p000"):
        store.scores([elsewhere], query)
    edited = dict(made_up_corpus["train"][1], text="The seed lexicon has six words.")
    with pytest.raises(dense.MissingEmbeddings, match="differs from the database"):
        store.scores([edited], query)


def test_a_url_that_cannot_be_read_is_reported_without_repeating_it(db):
    """No server needed."""
    for url in ("nonsense", "host=localhost password secret"):
        with pytest.raises(db.InvalidURL, match="^the database URL cannot be read; "):
            db.Database(url)
        with pytest.raises(db.InvalidURL) as raised:
            db.connect(url)
        assert "secret" not in str(raised.value)


def test_the_api_needs_the_query_log(db, database_url, database_files, fill_catalog):
    with db.connect(database_url) as connection:
        db.create_schema(connection)
        for split in db.SPLITS:
            db.load_split(connection, database_files[split], {})
        fill_catalog(connection, database_files)
        connection.execute("DROP TABLE queries")  # a database loaded before the log
        loads = db.read_loads(connection)
    with pytest.raises(db.NotLoaded, match="no queries table.*load_db.py again"):
        db.Database(database_url)
    with db.connect(database_url) as connection:
        db.create_schema(connection)  # what scripts/load_db.py runs again
        assert db.has_table(connection, "queries")
        assert db.read_loads(connection) == loads
    db.Database(database_url).close()


def test_the_api_needs_the_devices_column_of_the_log(
    db, database_url, database_files, fill_catalog
):
    with db.connect(database_url) as connection:
        db.create_schema(connection)
        for split in db.SPLITS:
            db.load_split(connection, database_files[split], {})
        fill_catalog(connection, database_files)
        # A log made before the column, with a row of its own.
        connection.execute("ALTER TABLE queries DROP COLUMN devices")
        connection.execute("INSERT INTO queries (status, experiment) VALUES (200, 'e')")
        loads = db.read_loads(connection)
    with pytest.raises(db.NotLoaded, match="no devices column.*load_db.py again"):
        db.Database(database_url)
    with db.connect(database_url) as connection:
        db.create_schema(connection)  # what scripts/load_db.py runs again
        assert db.has_column(connection, "queries", "devices")
        assert db.read_loads(connection) == loads
        (earlier,) = connection.execute("SELECT devices FROM queries").fetchone()
        assert earlier is None  # the earlier row keeps its place, without devices
    db.Database(database_url).close()


def test_titles_and_questions_are_loaded_once(
    db, database_url, database_files, catalog_paths
):
    titles, annotations = catalog_paths
    with db.connect(database_url) as connection:
        db.create_schema(connection)
        for split in db.SPLITS:
            db.load_split(connection, database_files[split], {})
        added = [db.load_titles(connection, s, titles[s]) for s in db.SPLITS]
        assert added == [2, 1]
        assert db.load_questions(connection, annotations) == 3
        again = [db.load_titles(connection, s, titles[s]) for s in db.SPLITS]
        assert again == [0, 0]
        assert db.load_questions(connection, annotations) == 0
        rows = connection.execute(
            "SELECT question_id, paper_id, position, question FROM questions "
            "ORDER BY paper_id, position"
        ).fetchall()
    assert rows == [
        ("qa1", "a", 0, "How many words has the lexicon?"),
        ("qa2", "a", 1, "What corpus is used?"),
        ("qb1", "b", 0, " What does the parser read?"),  # its space kept
    ]


def test_other_titles_or_questions_are_refused(
    db, database_url, database_files, catalog_paths, tmp_path
):
    titles, annotations = catalog_paths

    def lines(*records):
        path = tmp_path / f"{len(list(tmp_path.iterdir()))}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return path

    with db.connect(database_url) as connection:
        db.create_schema(connection)
        for split in db.SPLITS:
            db.load_split(connection, database_files[split], {})
        partial = lines({"paper_id": "a", "title": "Only a"})
        with pytest.raises(
            db.LoadRefused, match="lists other papers than the 2 of train"
        ):
            db.load_titles(connection, "train", partial)
        db.load_titles(connection, "train", titles["train"])
        retitled = lines(*({"paper_id": p, "title": "Another"} for p in ("a", "b")))
        with pytest.raises(
            db.LoadRefused, match="another title than theirs, such as a"
        ):
            db.load_titles(connection, "train", retitled)

        stray = lines({"question_id": "qc1", "paper_id": "c", "question": "Why?"})
        with pytest.raises(
            db.LoadRefused, match="not loaded papers of train, such as c"
        ):
            db.load_questions(connection, stray)
        db.load_questions(connection, annotations)
        edited = lines({"question_id": "qa1", "paper_id": "a", "question": "Why?"})
        with pytest.raises(db.LoadRefused, match="other questions are loaded"):
            db.load_questions(connection, edited)
        titled = connection.execute("SELECT paper_id, title FROM papers ORDER BY 1")
        assert titled.fetchall() == [
            ("a", "Seed lexicons for affective events"),
            ("b", "Parsing sentences with trees"),
            ("c", None),
        ]
        assert connection.execute("SELECT count(*) FROM questions").fetchone() == (3,)


def test_the_api_needs_titles_and_questions(
    db, database_url, database_files, fill_catalog
):
    with db.connect(database_url) as connection:
        db.create_schema(connection)
        for split in db.SPLITS:
            db.load_split(connection, database_files[split], {})
        # A database loaded before the web page: no titles, no questions.
        connection.execute("ALTER TABLE papers DROP COLUMN title")
        connection.execute("DROP TABLE questions")
        loads = db.read_loads(connection)
    with pytest.raises(
        db.NotLoaded, match="lacks the papers' titles.*load_db.py again"
    ):
        db.Database(database_url)
    with db.connect(database_url) as connection:
        db.create_schema(connection)  # what scripts/load_db.py runs again
        assert db.has_column(connection, "papers", "title")
        assert db.has_table(connection, "questions")
        fill_catalog(connection, database_files)
        assert db.read_loads(connection) == loads
    db.Database(database_url).close()


def test_the_page_lists_the_papers_and_shows_one(db, loaded_database):
    assert loaded_database.papers() == [
        {
            "paper_id": "a",
            "title": "Seed lexicons for affective events",
            "split": "train",
            "questions": 2,
        },
        {
            "paper_id": "b",
            "title": "Parsing sentences with trees",
            "split": "train",
            "questions": 1,
        },
        {
            "paper_id": "c",
            "title": "Tagging words in two layers",
            "split": "dev",
            "questions": 0,
        },
    ]
    assert loaded_database.paper("a") == {
        "paper_id": "a",
        "title": "Seed lexicons for affective events",
        "split": "train",
        "abstract": "Paper a builds a seed lexicon.",
        "paragraphs": [
            {
                "paragraph_id": "a:s00:p000",
                "section": None,
                "text": "The seed lexicon has fifteen words.",
            },
            {
                "paragraph_id": "a:s00:p001",
                "section": None,  # an empty section name, as the API gives it
                "text": "The corpus is web text.",
            },
            {
                "paragraph_id": "a:s01:p000",
                "section": "Experiments ::: Setup",
                "text": "Training took two days.",
            },
        ],
        "questions": [
            {"question_id": "qa1", "question": "How many words has the lexicon?"},
            {"question_id": "qa2", "question": "What corpus is used?"},
        ],
    }
    assert loaded_database.paper("c")["questions"] == []
    assert loaded_database.paper("z") is None


def test_a_query_row_is_written_and_read_back(db, loaded_database):
    log = db.QueryLog(
        loaded_database,
        {"git_commit": "abc", "uncommitted_code_changes": False, "branch": "x"},
    )
    before = log.last_id()
    answered = {
        "paper_id": "a",
        "question": "How many words has the seed lexicon?",
        "status": 200,
        "outcome": "answered",
        "experiment": "e",
        "request_key": "k",
        "stored": True,
        "cost_usd": 0.0,
        "context": ["a:s00:p000", "a:s00:p001"],
        "citations": ["a:s00:p000"],
        "retrieval_seconds": 1.0,
        "answer_seconds": 0.001,
        "seconds": 1.01,
        "devices": ["cpu"],
    }
    refused = {
        "status": 422,
        "error": "body.paper_id: Field required",
        "experiment": "e",
    }
    first, second = log.write(answered), log.write(refused)
    assert before < first < second == log.last_id()
    rows = log.rows_after(before)
    assert [row["query_id"] for row in rows] == [first, second]
    assert {name: rows[0][name] for name in answered} == answered
    assert rows[0]["git_commit"] == "abc"
    assert rows[0]["uncommitted_code_changes"] is False
    assert rows[1]["paper_id"] is None and rows[1]["question"] is None
    assert rows[1]["request_key"] is None and rows[1]["seconds"] is None
    assert rows[1]["devices"] is None
    assert rows[0]["asked_at"] <= rows[1]["asked_at"]
    with pytest.raises(ValueError, match="not columns of queries: answer"):
        log.write({"status": 200, "experiment": "e", "answer": "fifteen"})


def test_health_reads_the_splits_loaded(db, loaded_database):
    assert loaded_database.health() == ["dev", "train"]


def test_a_connection_the_server_closed_is_replaced_before_use(db, loaded_database):
    papers = db.Papers(loaded_database)
    units = papers["a"]
    others = (
        "FROM pg_stat_activity WHERE datname = current_database() "
        "AND pid <> pg_backend_pid() AND backend_type = 'client backend'"
    )
    with db.connect(loaded_database.url) as admin:
        (closed,) = admin.execute(
            f"SELECT count(pg_terminate_backend(pid)) {others}"
        ).fetchone()
        for _ in range(200):  # wait until the backends have gone
            if admin.execute(f"SELECT count(*) {others}").fetchone() == (0,):
                break
            time.sleep(0.01)
    assert closed >= 1
    assert papers["a"] == units  # the pool found the closed connection and replaced it


class FakePool:
    """Hands out `connection`, or raises `error` instead."""

    def __init__(self, error=None, connection=None):
        self.error, self.handed = error, connection

    @contextmanager
    def connection(self):
        if self.error is not None:
            raise self.error
        yield self.handed


def pooled(db, pool):
    """A Database around a stand-in pool, without a server."""
    database = object.__new__(db.Database)
    database.where, database.timeout, database.pool = "localhost:5432/x_test", 5, pool
    return database


def test_no_connection_within_the_timeout_is_unavailable(db):
    """No server needed."""
    from psycopg_pool import PoolTimeout

    database = pooled(db, FakePool(PoolTimeout("couldn't get a connection")))
    message = "the database at localhost:5432/x_test did not answer within 5 s"
    with pytest.raises(db.Unavailable, match=f"^{re.escape(message)}$"):
        database.health()


def test_a_connection_lost_while_used_is_unavailable(db):
    """No server needed."""
    import psycopg

    def lost(*args):
        raise psycopg.errors.AdminShutdown(
            "terminating connection due to administrator command"
        )

    database = pooled(db, FakePool(connection=SimpleNamespace(execute=lost)))
    with pytest.raises(
        db.Unavailable,
        match="stopped answering: terminating connection due to administrator command$",
    ):
        database.health()
    with pytest.raises(KeyError), database.connection():
        raise KeyError("other errors pass through")
