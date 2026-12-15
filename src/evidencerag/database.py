"""PostgreSQL with pgvector: what POST /ask reads, and the log of what it is asked.

`scripts/load_db.py` loads train and dev once, from the processed corpus and an
embedding store under data/embeddings/ (`read_split`, `load_split`); nothing else
writes them, and test is not loaded. The API then reads a paper's units (`Papers`) and
has pgvector score them against a question's vector (`VectorStore`), through a small
pool of connections (`Database`). It writes a row for every question to the queries
table (`QueryLog`). The schema is schema.sql, next to this module.

The connection comes from DATABASE_URL, by default the local server without a password
(DEFAULT_URL). A request that gets no connection within the timeout, or loses it,
raises Unavailable. The pool checks a connection before handing it out and replaces
broken ones, so requests succeed again once the database is back. Needs the db extra:
psycopg, psycopg-pool and pgvector.
"""

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.conninfo import conninfo_to_dict

from evidencerag.dense import MissingEmbeddings, text_hash
from evidencerag.qasper_process import abstract_id
from evidencerag.qasper_source import sha256_of
from evidencerag.retrieval import load_corpus

DEFAULT_URL = "postgresql://localhost:5432/evidencerag"
SCHEMA = Path(__file__).with_name("schema.sql")
SPLITS = ("train", "dev")
DIMENSIONS = 1024
# The fields of a corpus unit (retrieval.CORPUS_FIELDS), in the order they are read.
UNIT_COLUMNS = (
    "paragraph_id",
    "paper_id",
    "section_index",
    "paragraph_index",
    "section_name",
    "text",
)
LOAD_COLUMNS = ("corpus_file", "corpus_sha256", "store", "vectors_sha256", "ids_sha256")
# What the API writes to the queries table; query_id and asked_at are filled in.
QUERY_COLUMNS = (
    "paper_id",
    "question",
    "status",
    "outcome",
    "error",
    "experiment",
    "request_key",
    "stored",
    "cost_usd",
    "context",
    "citations",
    "retrieval_seconds",
    "answer_seconds",
    "seconds",
    "git_commit",
    "uncommitted_code_changes",
)
UNREADABLE_URL = (
    "the database URL cannot be read; "
    "it should look like postgresql://localhost:5432/evidencerag"
)


class DatabaseError(Exception):
    """The database cannot be used as it is."""


class InvalidURL(DatabaseError):
    """The database URL cannot be read."""


class Unavailable(DatabaseError):
    """There is no connection to the database."""


class NotLoaded(DatabaseError):
    """The database does not hold train and dev, the vectors asked for, or the log."""


class LoadRefused(DatabaseError):
    """The files disagree with each other, or the database holds other content."""


def database_url(url: str | None = None) -> str:
    """The URL given, else DATABASE_URL, else the local server."""
    return url or os.environ.get("DATABASE_URL") or DEFAULT_URL


def where(url: str) -> str:
    """Host, port and database of a URL, without user or password, for messages.

    Raises InvalidURL if the URL cannot be read. The message does not repeat the URL,
    which could hold a password.
    """
    try:
        info = conninfo_to_dict(url)
    except psycopg.ProgrammingError as error:
        raise InvalidURL(UNREADABLE_URL) from error
    host = info.get("host") or "localhost"
    return f"{host}:{info.get('port') or 5432}/{info.get('dbname') or ''}"


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def failure_reason(error: psycopg.OperationalError) -> str:
    """Why the connection failed, without the addresses tried.

    psycopg tries each address of the host (localhost: 127.0.0.1 and ::1) and reports
    every failure, the last first. The reason is the server's if an address reached
    it, as 'database "x" does not exist'; else the last address's, as "Connection
    refused (Is the server running on that host and accepting TCP/IP connections?)".
    """
    lines = str(error).strip().splitlines()
    if not lines:
        return type(error).__name__
    at = next((i for i, line in enumerate(lines) if "failed: FATAL:" in line), 0)
    reason = lines[at].rpartition("failed: ")[2].removeprefix("FATAL:").strip()
    hint = lines[at + 1] if at + 1 < len(lines) else ""
    if hint.startswith("\t"):
        reason += f" ({hint.strip()})"
    return reason


def connect(url: str, timeout: int = 5, vectors: bool = False) -> psycopg.Connection:
    """A connection in autocommit mode: each `transaction()` block commits on its own.

    With `vectors`, it reads and writes the vector type, which needs the schema.
    """
    place = where(url)
    try:
        connection = psycopg.connect(url, autocommit=True, connect_timeout=timeout)
    except psycopg.OperationalError as error:
        raise Unavailable(
            f"cannot connect to the database at {place}: {failure_reason(error)}"
        ) from error
    except psycopg.ProgrammingError as error:
        raise InvalidURL(UNREADABLE_URL) from error
    if vectors:
        register_vector(connection)
    return connection


def create_schema(connection: psycopg.Connection) -> None:
    """Create what does not exist yet of schema.sql, then read and write vectors."""
    connection.execute(SCHEMA.read_text(encoding="utf-8"))
    register_vector(connection)


def has_table(connection: psycopg.Connection, name: str) -> bool:
    """Whether the database has a table of that name."""
    (found,) = connection.execute("SELECT to_regclass(%s)", (name,)).fetchone()
    return found is not None


def server_info(connection: psycopg.Connection) -> dict:
    """The versions of PostgreSQL and pgvector."""
    version = connection.execute("SHOW server_version").fetchone()[0]
    row = connection.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    return {"postgresql": version, "pgvector": row[0] if row else None}


def read_loads(connection: psycopg.Connection) -> list[dict]:
    """What each loaded split was loaded from, by split; empty without the schema."""
    names = (
        "split",
        *LOAD_COLUMNS,
        "papers",
        "paragraphs",
        "loaded_at",
        "git_commit",
        "uncommitted_code_changes",
    )
    try:
        rows = connection.execute(
            f"SELECT {', '.join(names)} FROM loads ORDER BY split"
        ).fetchall()
    except psycopg.errors.UndefinedTable:
        return []
    loads = [dict(zip(names, row, strict=True)) for row in rows]
    for load in loads:
        loaded_at = load["loaded_at"].astimezone(UTC)
        load["loaded_at"] = loaded_at.isoformat(timespec="seconds")
    return loads


@dataclass(frozen=True)
class SplitFiles:
    """The files a split is loaded from: its corpus and its vectors in a store."""

    split: str
    corpus: Path
    store: Path

    @property
    def vectors(self) -> Path:
        return self.store / f"{self.split}.npy"

    @property
    def ids(self) -> Path:
        return self.store / f"{self.split}.ids.json"

    @property
    def manifest(self) -> Path:
        return self.store / f"{self.split}.manifest.json"

    def describe(self) -> dict:
        """The file names and checksums recorded with a load."""
        return {
            "corpus_file": self.corpus.name,
            "corpus_sha256": sha256_of(self.corpus),
            "store": self.store.name,
            "vectors_sha256": sha256_of(self.vectors),
            "ids_sha256": sha256_of(self.ids),
        }


def read_split(files: SplitFiles) -> tuple[list[dict], dict[str, np.ndarray]]:
    """The split's units in corpus order and each unit's vector, once the files agree.

    The vectors must have been built from this corpus file, one for every unit, each
    from the unit's current text, with DIMENSIONS float32 values.
    """
    for path in (files.corpus, files.vectors, files.ids, files.manifest):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found")
    manifest = json.loads(files.manifest.read_text(encoding="utf-8"))
    if manifest.get("corpus_sha256") != sha256_of(files.corpus):
        raise LoadRefused(
            f"the vectors in {files.store} were built from another {files.corpus.name}"
        )
    units = [unit for paper in load_corpus(files.corpus).values() for unit in paper]
    ids = json.loads(files.ids.read_text(encoding="utf-8"))
    matrix = np.load(files.vectors)
    if matrix.dtype != np.float32 or matrix.shape != (len(ids), DIMENSIONS):
        raise LoadRefused(
            f"{files.vectors} holds {matrix.shape} values of {matrix.dtype}; "
            f"{len(ids):,} rows of {DIMENSIONS:,} float32 values were expected"
        )
    rows = {
        paragraph_id: (row, digest) for row, (paragraph_id, digest) in enumerate(ids)
    }
    if len(rows) != len(ids) or set(rows) != {unit["paragraph_id"] for unit in units}:
        raise LoadRefused(f"{files.ids} does not list the units of {files.corpus}")
    if len(units) != len(rows):
        raise LoadRefused(f"{files.corpus} lists a paragraph ID more than once")
    vectors = {}
    for unit in units:
        row, digest = rows[unit["paragraph_id"]]
        if digest != text_hash(unit["text"]):
            raise LoadRefused(
                f"the text of {unit['paragraph_id']} changed since it was embedded"
            )
        vectors[unit["paragraph_id"]] = matrix[row]
    return units, vectors


def load_split(
    connection: psycopg.Connection, files: SplitFiles, provenance: dict
) -> bool:
    """Load a split in one transaction; False if it was loaded from these files before.

    `connection` comes from `connect` and has the schema (`create_schema`). Raises
    LoadRefused, before anything is written, if the files disagree or the database
    holds the split loaded from other files.
    """
    if files.split not in SPLITS:
        raise LoadRefused(f"only {' and '.join(SPLITS)} are loaded, not {files.split}")
    loaded = files.describe()
    units, vectors = read_split(files)
    with connection.transaction():
        connection.execute("LOCK TABLE loads IN EXCLUSIVE MODE")
        before = connection.execute(
            f"SELECT {', '.join(LOAD_COLUMNS)} FROM loads WHERE split = %s",
            (files.split,),
        ).fetchone()
        if before is not None:
            changed = [
                name
                for name, value in zip(LOAD_COLUMNS, before, strict=True)
                if loaded[name] != value
            ]
            if not changed:
                return False
            raise LoadRefused(
                f"{files.split} is loaded from other files (another {', '.join(changed)}); "
                "it is not loaded over them"
            )
        papers = list(dict.fromkeys(unit["paper_id"] for unit in units))
        connection.execute(
            "INSERT INTO loads (split, corpus_file, corpus_sha256, store, "
            "vectors_sha256, ids_sha256, papers, paragraphs, git_commit, "
            "uncommitted_code_changes) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                files.split,
                *(loaded[name] for name in LOAD_COLUMNS),
                len(papers),
                len(units),
                provenance.get("git_commit"),
                provenance.get("uncommitted_code_changes"),
            ),
        )
        with connection.cursor() as cursor:
            with cursor.copy("COPY papers (paper_id, split) FROM STDIN") as copy:
                for paper_id in papers:
                    copy.write_row((paper_id, files.split))
            with cursor.copy(
                "COPY paragraphs (paragraph_id, paper_id, position, is_abstract, "
                "section_index, paragraph_index, section_name, text, text_sha256) "
                "FROM STDIN"
            ) as copy:
                positions: dict[str, int] = {}
                for unit in units:
                    paper_id = unit["paper_id"]
                    positions[paper_id] = positions.get(paper_id, -1) + 1
                    copy.write_row(
                        (
                            unit["paragraph_id"],
                            paper_id,
                            positions[paper_id],
                            unit["paragraph_id"] == abstract_id(paper_id),
                            unit["section_index"],
                            unit["paragraph_index"],
                            unit["section_name"],
                            unit["text"],
                            text_sha256(unit["text"]),
                        )
                    )
            with cursor.copy(
                "COPY embeddings (store, paragraph_id, embedding) "
                "FROM STDIN WITH (FORMAT BINARY)"
            ) as copy:
                copy.set_types(["text", "text", "vector"])
                for unit in units:
                    copy.write_row(
                        (
                            files.store.name,
                            unit["paragraph_id"],
                            vectors[unit["paragraph_id"]],
                        )
                    )
    return True


def stored_paragraphs(connection: psycopg.Connection, split: str) -> list[dict]:
    """Every paragraph row of a loaded split, by paper and position."""
    columns = (*UNIT_COLUMNS, "position", "is_abstract", "text_sha256")
    rows = connection.execute(
        f"SELECT {', '.join('p.' + c for c in columns)} FROM paragraphs AS p "
        "JOIN papers USING (paper_id) WHERE papers.split = %s "
        "ORDER BY p.paper_id, p.position",
        (split,),
    ).fetchall()
    return [dict(zip(columns, row, strict=True)) for row in rows]


def stored_vectors(
    connection: psycopg.Connection, store: str, split: str
) -> dict[str, np.ndarray]:
    """{paragraph ID: vector} of a store, for the paragraphs of a loaded split."""
    with connection.cursor(binary=True) as cursor:
        cursor.execute(
            "SELECT e.paragraph_id, e.embedding FROM embeddings AS e "
            "JOIN paragraphs AS p USING (paragraph_id) JOIN papers USING (paper_id) "
            "WHERE e.store = %s AND papers.split = %s",
            (store, split),
        )
        return {paragraph_id: vector.to_numpy() for paragraph_id, vector in cursor}


class Database:
    """A loaded database for the API: a small pool of connections, and what it holds.

    Raises InvalidURL if the URL cannot be read, Unavailable if the database cannot be
    reached, and NotLoaded if it does not hold both train and dev, or has no queries
    table. A request then waits at most `timeout` seconds for a connection
    (`connection`). The pool holds up to four: a question's reads, its log row and
    GET /health.
    """

    def __init__(self, url: str, timeout: int = 5):
        from psycopg_pool import ConnectionPool, PoolTimeout

        self.url = url
        self.where = where(url)
        self.timeout = timeout
        with connect(url, timeout) as connection:
            self.server = server_info(connection)
            self.loads = read_loads(connection)
            logged = has_table(connection, "queries")
        loaded = [load["split"] for load in self.loads]
        if sorted(loaded) != sorted(SPLITS):
            raise NotLoaded(
                f"the database at {self.where} holds {' and '.join(loaded) or 'nothing'}, "
                "not train and dev; run scripts/load_db.py first"
            )
        if not logged:
            raise NotLoaded(
                f"the database at {self.where} has no queries table, where the API logs "
                "each question; run scripts/load_db.py again to add it"
            )
        self.pool = ConnectionPool(
            url,
            min_size=1,
            max_size=4,
            open=False,
            timeout=timeout,
            check=ConnectionPool.check_connection,
            kwargs={"autocommit": True, "connect_timeout": timeout},
            configure=register_vector,
            name="evidencerag",
        )
        try:
            self.pool.open(wait=True, timeout=timeout)
        except PoolTimeout as error:
            raise Unavailable(
                f"cannot open connections to the database at {self.where}"
            ) from error

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        """A connection from the pool, checked before it is handed out.

        Raises Unavailable if none comes within the timeout, or if the database stops
        answering while it is used. The pool then replaces the broken connection on
        its own, so a later request can succeed once the database is back.
        """
        from psycopg_pool import PoolTimeout

        try:
            with self.pool.connection() as connection:
                yield connection
        except PoolTimeout as error:
            raise Unavailable(
                f"the database at {self.where} did not answer within {self.timeout} s"
            ) from error
        except psycopg.OperationalError as error:
            reason = failure_reason(error)
            raise Unavailable(
                f"the database at {self.where} stopped answering: {reason}"
            ) from error

    def health(self) -> list[str]:
        """The splits loaded, read now; raises Unavailable if the database is down."""
        with self.connection() as connection:
            rows = connection.execute("SELECT split FROM loads ORDER BY split")
            return [split for (split,) in rows.fetchall()]

    def describe(self) -> dict:
        """Where the database is, its versions and its loads, for records."""
        return {"where": self.where, **self.server, "loads": self.loads}

    def close(self) -> None:
        self.pool.close()


class Papers(Mapping):
    """{paper ID: units in corpus order} for every loaded paper, read when asked for.

    The units are dictionaries with the fields of a corpus unit, as `load_corpus`
    gives them, so retrieval treats them as units read from the corpus files.
    """

    def __init__(self, database: Database):
        self.database = database
        with database.connection() as connection:
            rows = connection.execute("SELECT paper_id FROM papers").fetchall()
        self.ids = frozenset(paper_id for (paper_id,) in rows)

    def __getitem__(self, paper_id: str) -> list[dict]:
        if paper_id not in self.ids:
            raise KeyError(paper_id)
        with self.database.connection() as connection:
            rows = connection.execute(
                f"SELECT {', '.join(UNIT_COLUMNS)} FROM paragraphs "
                "WHERE paper_id = %s ORDER BY position",
                (paper_id,),
            ).fetchall()
        return [dict(zip(UNIT_COLUMNS, row, strict=True)) for row in rows]

    def __contains__(self, paper_id: object) -> bool:
        return paper_id in self.ids

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self.ids))

    def __len__(self) -> int:
        return len(self.ids)


class VectorStore:
    """The vectors of one embedding store in the database, scored by pgvector.

    It takes the place of dense.EmbeddingStore for dense retrieval (dense.use_stores).
    """

    def __init__(self, database: Database, store: str):
        self.database = database
        self.store = store
        with database.connection() as connection:
            (count,) = connection.execute(
                "SELECT count(*) FROM embeddings WHERE store = %s", (store,)
            ).fetchone()
        if count == 0:
            raise NotLoaded(
                f"the database at {database.where} has no vectors of {store}; "
                "run scripts/load_db.py first"
            )

    def scores(self, units: list[dict], query: np.ndarray) -> list[float]:
        """The inner product of the query vector with each unit's, in the units' order.

        pgvector computes it, in SQL (`<#>` is the negative inner product). Vectors
        have unit length, so it is the cosine similarity.
        """
        if not units:
            return []
        with self.database.connection() as connection:
            rows = connection.execute(
                "SELECT p.paragraph_id, p.text_sha256, e.embedding <#> %b "
                "FROM embeddings AS e JOIN paragraphs AS p USING (paragraph_id) "
                "WHERE e.store = %s AND e.paragraph_id = ANY(%s)",
                (query, self.store, [unit["paragraph_id"] for unit in units]),
            ).fetchall()
        found = {paragraph_id: (digest, -value) for paragraph_id, digest, value in rows}
        scores = []
        for unit in units:
            stored = found.get(unit["paragraph_id"])
            if stored is None:
                raise MissingEmbeddings(
                    f"no vector for {unit['paragraph_id']} in {self.store} in the "
                    f"database at {self.database.where}"
                )
            digest, score = stored
            if digest != text_sha256(unit["text"]):
                raise MissingEmbeddings(
                    f"the text of {unit['paragraph_id']} differs from the database's"
                )
            scores.append(score)
        return scores


class QueryLog:
    """The queries table: a row for every POST /ask, written by the API.

    `provenance` is the server's code version (provenance.git_state), written with
    every row.
    """

    def __init__(self, database: Database, provenance: dict):
        self.database = database
        self.provenance = {
            "git_commit": provenance.get("git_commit"),
            "uncommitted_code_changes": provenance.get("uncommitted_code_changes"),
        }

    def write(self, row: dict) -> int:
        """Write a row and return its query_id; columns it does not name are NULL.

        Raises Unavailable if the database does not answer.
        """
        unknown = set(row) - set(QUERY_COLUMNS)
        if unknown:
            raise ValueError(f"not columns of queries: {', '.join(sorted(unknown))}")
        values = self.provenance | row
        with self.database.connection() as connection:
            (query_id,) = connection.execute(
                f"INSERT INTO queries ({', '.join(QUERY_COLUMNS)}) "
                f"VALUES ({', '.join(['%s'] * len(QUERY_COLUMNS))}) RETURNING query_id",
                [values.get(name) for name in QUERY_COLUMNS],
            ).fetchone()
        return query_id

    def last_id(self) -> int:
        """The query_id of the last row written, or 0."""
        with self.database.connection() as connection:
            (last,) = connection.execute(
                "SELECT coalesce(max(query_id), 0) FROM queries"
            ).fetchone()
        return last

    def rows_after(self, query_id: int) -> list[dict]:
        """The rows written after `query_id`, in order, with their query_id and time."""
        names = ("query_id", "asked_at", *QUERY_COLUMNS)
        with self.database.connection() as connection:
            rows = connection.execute(
                f"SELECT {', '.join(names)} FROM queries WHERE query_id > %s "
                "ORDER BY query_id",
                (query_id,),
            ).fetchall()
        return [dict(zip(names, row, strict=True)) for row in rows]
