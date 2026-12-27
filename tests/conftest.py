"""Fixtures for the tests that need PostgreSQL with pgvector, and for the agent's.

Set EVIDENCERAG_TEST_DATABASE_URL to a database for tests, whose name ends in _test:
its tables are dropped and made again. Without it the database tests are skipped, except
in CI (where CI is set), where they fail.

The corpus is made up, and so are its vectors, with the 1,024 dimensions of the schema
and the store name of the served setting. Nothing here needs PyTorch or the network.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from evidencerag import ask, dense
from evidencerag.qasper_source import sha256_of
from evidencerag.retrieval import configs_within, dense_settings

TEST_URL = os.environ.get("EVIDENCERAG_TEST_DATABASE_URL")
ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
AGENT_SERVER = ROOT / "deploy" / "agent_server"
SERVED = ask.load_setting(EXPERIMENTS / "2026-12-11_answers-opus-v1-k10")
DENSE = next(p for p in configs_within(SERVED.retriever) if p["method"] == "dense")
STORE = dense_settings(DENSE).store_name()
DIMENSIONS = 1024


def vector(text: str) -> np.ndarray:
    """A made-up vector of unit length for a text, the same every time."""
    seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    values = np.random.default_rng(seed).standard_normal(DIMENSIONS)
    return (values / np.linalg.norm(values)).astype(np.float32)


class MadeUpEncoder:
    """A stand-in for the embedding model; `salt` gives other paragraph vectors."""

    def __init__(self, salt: str = ""):
        self.salt = salt

    def encode_documents(self, texts):
        return np.stack([vector(self.salt + text) for text in texts])

    def encode_query(self, text):
        return vector("question: " + text)

    def token_counts(self, texts):
        return [len(text.split()) for text in texts]


def unit(paragraph_id: str, text: str, section_name: str | None = "Method") -> dict:
    """A corpus unit; the abstract when the ID ends in :abs."""
    paper_id, _, place = paragraph_id.partition(":")
    if place == "abs":
        section_index = paragraph_index = None
        section_name = "Abstract"
    else:
        section, paragraph = place.split(":")
        section_index, paragraph_index = int(section[1:]), int(paragraph[1:])
    return {
        "paragraph_id": paragraph_id,
        "paper_id": paper_id,
        "section_index": section_index,
        "paragraph_index": paragraph_index,
        "section_name": section_name,
        "text": text,
    }


# A missing section name (None) and an empty one ("") are both in the real corpus.
CORPUS = {
    "train": [
        unit("a:abs", "Paper a builds a seed lexicon."),
        unit("a:s00:p000", "The seed lexicon has fifteen words.", None),
        unit("a:s00:p001", "The corpus is web text.", ""),
        unit("a:s01:p000", "Training took two days.", "Experiments ::: Setup"),
        unit("b:abs", "Paper b parses sentences."),
        unit("b:s00:p000", "The parser reads trees."),
    ],
    "dev": [
        unit("c:abs", "Paper c tags words."),
        unit("c:s00:p000", "The tagger has two layers."),
    ],
}
TITLES = {
    "a": "Seed lexicons for affective events",
    "b": "Parsing sentences with trees",
    "c": "Tagging words in two layers",
}
# The QASPER questions of train, as annotations-train.jsonl lists them. One begins
# with a space, as 34 real ones do.
QUESTIONS = [
    {
        "question_id": "qa1",
        "paper_id": "a",
        "question": "How many words has the lexicon?",
    },
    {"question_id": "qb1", "paper_id": "b", "question": " What does the parser read?"},
    {"question_id": "qa2", "paper_id": "a", "question": "What corpus is used?"},
]


def catalog_files(files: dict) -> tuple[dict, Path]:
    """The titles file of each split, and the annotations of train, next to the corpus."""
    titles = {
        split: split_files.corpus.with_name(f"papers-{split}.jsonl")
        for split, split_files in files.items()
    }
    return titles, files["train"].corpus.with_name("annotations-train.jsonl")


def load_catalog(db, connection, files: dict) -> None:
    """Load the titles and the questions of train, as scripts/load_db.py does."""
    titles, annotations = catalog_files(files)
    for split, path in titles.items():
        db.load_titles(connection, split, path)
    db.load_questions(connection, annotations)


def skip_or_fail(reason: str):
    if os.environ.get("CI"):
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture
def db():
    """evidencerag.database, which needs the db extra."""
    try:
        from evidencerag import database
    except ImportError as error:
        skip_or_fail(f"the db extra is not installed: {error}")
    return database


@pytest.fixture
def database_url(db):
    """The URL of the test database, emptied of this schema's tables."""
    if not TEST_URL:
        skip_or_fail("set EVIDENCERAG_TEST_DATABASE_URL to a database for tests")
    from psycopg.conninfo import conninfo_to_dict

    name = conninfo_to_dict(TEST_URL).get("dbname") or ""
    if not name.endswith("_test"):
        pytest.fail(f"{name!r} does not end in _test, and its tables would be dropped")
    with db.connect(TEST_URL) as connection:
        connection.execute(
            "DROP TABLE IF EXISTS queries, questions, embeddings, paragraphs, papers, "
            "loads"
        )
    return TEST_URL


@pytest.fixture
def scripted_model():
    """Makes a chat model that gives prepared replies in order, for the agent's tests.

    It notes the messages of each call (`calls`) and the names of its tools and the
    other options it was given with them (`tool_names`, `options`). It needs the agent
    extra, which those tests check for.
    """
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from pydantic import Field

    class ScriptedModel(GenericFakeChatModel):
        calls: list = Field(default_factory=list)
        tool_names: list = Field(default_factory=list)
        options: dict = Field(default_factory=dict)

        def bind_tools(self, tools, **options):
            self.tool_names = [tool.name for tool in tools]
            self.options = options
            return self

        def _generate(self, messages, *args, **kwargs):
            self.calls.append(messages)
            return super()._generate(messages, *args, **kwargs)

    return lambda *replies: ScriptedModel(messages=iter(replies))


def papers_of_train() -> dict[str, list[dict]]:
    """The units of the made-up papers of train, a and b, by paper."""
    papers: dict[str, list[dict]] = {}
    for unit in CORPUS["train"]:
        papers.setdefault(unit["paper_id"], []).append(unit)
    return papers


@pytest.fixture
def made_up_papers() -> dict[str, list[dict]]:
    return papers_of_train()


@pytest.fixture(scope="session")
def server_folder(tmp_path_factory):
    """Copies the folder of the agent's server, with made-up text for these papers.

    The first paper gets the text of a, and a second one that of b.
    """

    def copy(*paper_ids: str) -> Path:
        folder = tmp_path_factory.mktemp("server") / "agent_server"
        left_out = shutil.ignore_patterns("papers.jsonl", ".langgraph_api")
        shutil.copytree(AGENT_SERVER, folder, ignore=left_out)
        lines = []
        for paper_id, units in zip(paper_ids, papers_of_train().values(), strict=False):
            for unit in units:
                place = unit["paragraph_id"].partition(":")[2]
                named = {"paper_id": paper_id, "paragraph_id": f"{paper_id}:{place}"}
                lines.append(json.dumps(unit | named) + "\n")
        (folder / "papers.jsonl").write_text("".join(lines), encoding="utf-8")
        return folder

    return copy


@pytest.fixture
def made_up_corpus() -> dict[str, list[dict]]:
    return CORPUS


@pytest.fixture
def made_up_encoder() -> MadeUpEncoder:
    return MadeUpEncoder()


@pytest.fixture
def served_dense() -> dict:
    """The dense retriever config within the served setting."""
    return DENSE


@pytest.fixture
def served_store() -> str:
    """The name of the served setting's embedding store."""
    return STORE


@pytest.fixture
def write_database_files(db):
    """Write the made-up corpus files and their store under a folder, as the scripts do.

    Next to each corpus file, the papers' titles (papers-<split>.jsonl), and for
    train the questions (annotations-train.jsonl).
    """

    def write(root: Path, salt: str = "") -> dict:
        processed = root / "processed"
        store = root / "embeddings" / STORE
        processed.mkdir(parents=True, exist_ok=True)
        files = {}
        for split, units in CORPUS.items():
            path = processed / f"corpus-{split}.jsonl"
            text = "".join(json.dumps(u) + "\n" for u in units)
            path.write_text(text, encoding="utf-8")
            details = {"corpus_sha256": sha256_of(path), "settings": {"max_length": 50}}
            dense.build_store(units, MadeUpEncoder(salt), store, split, details)
            files[split] = db.SplitFiles(split, path, store)
            papers = dict.fromkeys(u["paper_id"] for u in units)
            (processed / f"papers-{split}.jsonl").write_text(
                "".join(
                    json.dumps({"paper_id": p, "title": TITLES[p], "units": 0}) + "\n"
                    for p in papers
                ),
                encoding="utf-8",
            )
        (processed / "annotations-train.jsonl").write_text(
            "".join(json.dumps(q | {"answers": []}) + "\n" for q in QUESTIONS),
            encoding="utf-8",
        )
        return files

    return write


@pytest.fixture
def database_files(write_database_files, tmp_path) -> dict:
    """{split: SplitFiles} of the made-up corpus."""
    return write_database_files(tmp_path)


@pytest.fixture
def catalog_paths(database_files) -> tuple[dict, Path]:
    """({split: titles file}, the annotations of train) of the made-up corpus."""
    return catalog_files(database_files)


@pytest.fixture
def fill_catalog(db):
    """Load the made-up titles and questions of train, as scripts/load_db.py does."""
    return lambda connection, files: load_catalog(db, connection, files)


@pytest.fixture
def loaded_database(db, database_url, database_files):
    """The test database with the made-up train and dev loaded, open for the API."""
    with db.connect(database_url) as connection:
        db.create_schema(connection)
        for split in db.SPLITS:
            assert db.load_split(
                connection, database_files[split], {"git_commit": "abc"}
            )
        load_catalog(db, connection, database_files)
    database = db.Database(database_url)
    yield database
    database.close()
