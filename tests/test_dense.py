"""Tests for dense retrieval, with a stand-in encoder: no model is downloaded."""

import json

import numpy as np
import pytest

from evidencerag import dense
from evidencerag.retrieval import changed_options, make_retriever, search_dense

SETTINGS = {
    "model": "fake/model",
    "revision": "abc123",
    "query_instruction": "Find the answer",
    "max_length": 8,
}
WORDS = ("seed", "lexicon", "corpus", "training", "results")


class FakeEncoder:
    """Counts a few known words and scales the counts to unit length."""

    def __init__(self):
        self.queries = []

    def _vector(self, text: str) -> np.ndarray:
        tokens = text.lower().replace(".", "").replace("?", "").split()
        counts = np.array([tokens.count(w) for w in WORDS], dtype=np.float32) + 0.01
        return counts / np.linalg.norm(counts)

    def encode_documents(self, texts):
        return np.stack([self._vector(t) for t in texts])

    def encode_query(self, text):
        self.queries.append(text)
        return self._vector(text)

    def token_counts(self, texts):
        return [len(t.split()) for t in texts]


def unit(paragraph_id, text, paper_id="p"):
    return {
        "paragraph_id": paragraph_id,
        "paper_id": paper_id,
        "section_index": 0,
        "paragraph_index": 0,
        "section_name": "S",
        "text": text,
    }


@pytest.fixture
def units():
    return [
        unit("p:abs", "A seed lexicon and a corpus."),
        unit("p:s00:p000", "The seed lexicon has fifteen words."),
        unit("p:s00:p001", "The corpus is large and the corpus is web text."),
        unit("p:s00:p002", "Training took two days."),
        unit("p:s00:p003", "Results are in the table, results improve."),
    ]


@pytest.fixture
def fake_backend(units, tmp_path, monkeypatch):
    """A store built from the fixture units, served for any settings."""
    encoder = FakeEncoder()
    details = {
        "settings": dense.Settings(
            **SETTINGS, device="cpu", dtype="float32"
        ).document_key()
    }
    dense.build_store(units, encoder, tmp_path, "train", details)
    backend = dense.Backend(encoder, dense.EmbeddingStore(tmp_path))
    monkeypatch.setattr(dense, "load_backend", lambda settings: backend)
    monkeypatch.setattr(dense, "_BACKENDS", {})
    return backend


def ids(results):
    return [r["paragraph_id"] for r in results]


def test_store_files_and_manifest(units, tmp_path):
    details = {"settings": {"max_length": 6}}
    manifest = dense.build_store(units, FakeEncoder(), tmp_path, "train", details)
    assert np.load(tmp_path / "train.npy").shape == (5, len(WORDS))
    stored = json.loads((tmp_path / "train.ids.json").read_text())
    assert [row[0] for row in stored] == [u["paragraph_id"] for u in units]
    assert stored[1][1] == dense.text_hash(units[1]["text"])
    assert manifest["units"] == 5
    assert manifest["units_truncated"] == 2  # two texts are longer than 6 words
    assert manifest["longest_unit_tokens"] == 10


def test_store_rejects_unknown_or_changed_units(units, tmp_path):
    dense.build_store(
        units, FakeEncoder(), tmp_path, "train", {"settings": {"max_length": 8}}
    )
    store = dense.EmbeddingStore(tmp_path)
    assert store.vectors(units[1:3]).shape == (2, len(WORDS))
    with pytest.raises(dense.MissingEmbeddings, match="no stored vector"):
        store.vectors([unit("q:s00:p000", "Other paper.", paper_id="q")])
    edited = dict(units[1], text="The seed lexicon has sixteen words.")
    with pytest.raises(dense.MissingEmbeddings, match="changed since"):
        store.vectors([edited])


def test_store_name_ignores_the_query_instruction():
    a = dense.Settings(**SETTINGS, device="mps", dtype="float32")
    b = dense.Settings(
        **(SETTINGS | {"query_instruction": "Other"}), device="mps", dtype="float32"
    )
    c = dense.Settings(**SETTINGS, device="cpu", dtype="float32")
    assert a.store_name() == b.store_name()  # paragraph vectors do not see it
    assert a.store_name() != c.store_name()  # another device can give other numbers
    assert a.store_name().startswith("fake--model-")


def test_dense_ranks_by_similarity_and_returns_every_unit(units, fake_backend):
    results = search_dense(units, "What is in the seed lexicon?", top_k=10, **SETTINGS)
    assert ids(results)[:2] == ["p:s00:p000", "p:abs"]
    assert len(results) == len(units)  # unlike BM25, every unit gets a score
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert fake_backend.encoder.queries == ["What is in the seed lexicon?"]


def test_dense_can_leave_the_abstract_out(units, fake_backend):
    results = search_dense(
        units, "seed lexicon", top_k=10, rank_abstract=False, **SETTINGS
    )
    assert "p:abs" not in ids(results)
    assert ids(results)[0] == "p:s00:p000"


def test_dense_ties_keep_the_order_of_the_paper(fake_backend):
    twins = [unit("p:s00:p000", "Training."), unit("p:s00:p001", "Training.")]
    dense.build_store(
        twins,
        FakeEncoder(),
        fake_backend.store.directory,
        "train",
        {"settings": {"max_length": 8}},
    )
    fake_backend.store.__init__(fake_backend.store.directory)
    assert ids(search_dense(twins, "training", top_k=2, **SETTINGS)) == [
        "p:s00:p000",
        "p:s00:p001",
    ]


def test_make_retriever_loads_the_backend_once_before_the_first_question(
    units, fake_backend, monkeypatch
):
    loads = []
    monkeypatch.setattr(
        dense, "load_backend", lambda s: loads.append(s) or fake_backend
    )
    config = {"method": "dense", **SETTINGS, "device": "mps", "rank_abstract": False}
    retriever = make_retriever(config)
    assert len(loads) == 1  # loaded when built, not during the first question
    retriever(units, "corpus", top_k=2)
    retriever(units, "training", top_k=2)
    assert len(loads) == 1
    assert loads[0].device == "mps" and loads[0].dtype == "float32"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"device": "gpu"}, "must be one of"),
        ({"dtype": "half"}, "must be one of"),
        ({"revison": "x"}, "needs the parameters"),  # misspelt key
    ],
)
def test_make_retriever_checks_dense_configs(change, message, fake_backend):
    with pytest.raises(ValueError, match=message):
        make_retriever({"method": "dense", **SETTINGS} | change)


def test_make_retriever_needs_the_model_revision(fake_backend):
    config = {"method": "dense", **SETTINGS}
    del config["revision"]  # an unpinned model could change under the record
    with pytest.raises(ValueError, match="needs the parameters"):
        make_retriever(config)


def test_changed_options_for_dense():
    config = {"method": "dense", **SETTINGS, "device": "mps", "rank_abstract": False}
    assert changed_options(config) == {"device": "mps", "rank_abstract": False}


def test_the_file_store_scores_by_inner_product(units, fake_backend):
    query = FakeEncoder().encode_query("seed lexicon")
    scores = fake_backend.store.scores(units, query)
    assert scores == [float(s) for s in fake_backend.store.vectors(units) @ query]
    assert all(type(score) is float for score in scores)


def test_use_stores_gives_later_backends_another_store(monkeypatch):
    marker = object()
    monkeypatch.setattr(dense, "SentenceTransformerEncoder", lambda s: FakeEncoder())
    monkeypatch.setattr(dense, "_store_for", dense.file_store)
    monkeypatch.setattr(dense, "_BACKENDS", {"loaded before": "with the old store"})
    dense.use_stores(lambda settings: marker)
    assert dense._BACKENDS == {}  # none keeps the old store
    settings = dense.Settings(**SETTINGS, device="cpu", dtype="float32")
    assert dense.get_backend(settings).store is marker


def test_dense_retrieval_ranks_from_the_database_as_from_the_files(
    db,
    loaded_database,
    database_files,
    made_up_corpus,
    made_up_encoder,
    served_dense,
    served_store,
    monkeypatch,
):
    monkeypatch.setattr(dense, "SentenceTransformerEncoder", lambda s: made_up_encoder)
    monkeypatch.setattr(dense, "EMBEDDINGS_DIR", database_files["train"].store.parent)
    monkeypatch.setattr(dense, "_store_for", dense.file_store)
    monkeypatch.setattr(dense, "_BACKENDS", {})
    question = "How many words has the seed lexicon?"
    paper = made_up_corpus["train"][:4]
    from_files = make_retriever(served_dense)(paper, question, top_k=10)

    store = db.VectorStore(loaded_database, served_store)
    dense.use_stores(lambda settings: store)
    units = db.Papers(loaded_database)["a"]
    from_database = make_retriever(served_dense)(units, question, top_k=10)
    assert [r["paragraph_id"] for r in from_database] == [
        r["paragraph_id"] for r in from_files
    ]
    assert "a:abs" not in [r["paragraph_id"] for r in from_database]
    assert np.allclose(
        [r["score"] for r in from_database], [r["score"] for r in from_files], atol=1e-6
    )
