"""Tests for the database POST /ask reads (evidencerag.database), on a real PostgreSQL.

They use the test database and the made-up corpus of conftest.py; without a test
database they are skipped, except in CI.
"""

import json
import re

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
