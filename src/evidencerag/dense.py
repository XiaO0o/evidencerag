"""Dense retrieval: rank a paper's units by how close their embeddings are to the question's.

An embedding model turns a text into a vector; texts with similar meaning get vectors
that point in similar directions. Paragraph vectors do not depend on the question, so
they are computed once per split by `scripts/build_embeddings.py` and stored under
`data/embeddings/` (not committed). A question is embedded when it is asked. The API
reads the same vectors from PostgreSQL, where pgvector scores them (`use_stores`).

The neural model is only loaded when dense retrieval is used, so the rest of the
package, and the tests, do not need PyTorch.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

EMBEDDINGS_DIR = Path("data/embeddings")


@dataclass(frozen=True)
class Settings:
    """Everything that decides the numbers in a vector."""

    model: str
    revision: str
    query_instruction: str
    max_length: int
    device: str
    dtype: str

    def document_key(self) -> dict:
        # The instruction is only added to questions, so paragraph vectors do not
        # depend on it and can be shared between instructions.
        key = asdict(self)
        del key["query_instruction"]
        return key

    def store_name(self) -> str:
        digest = hashlib.sha256(
            json.dumps(self.document_key(), sort_keys=True).encode()
        ).hexdigest()[:12]
        return f"{self.model.replace('/', '--')}-{digest}"


class Encoder(Protocol):
    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """One unit-length row per text."""

    def encode_query(self, text: str) -> np.ndarray:
        """One unit-length vector."""

    def token_counts(self, texts: list[str]) -> list[int]:
        """Model tokens per text, before truncation."""


class SentenceTransformerEncoder:
    """A Hugging Face embedding model, pinned to one revision."""

    def __init__(self, settings: Settings, batch_size: int = 16):
        import torch
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            settings.model,
            revision=settings.revision,
            device=settings.device,
            model_kwargs={"dtype": getattr(torch, settings.dtype)},
            # The model pools the last token; the model card asks for left padding.
            processor_kwargs={"padding_side": "left"},
        )
        self.model.max_seq_length = settings.max_length
        self.query_prompt = f"Instruct: {settings.query_instruction}\nQuery:"
        self.batch_size = batch_size

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            [text], prompt=self.query_prompt, normalize_embeddings=True
        )[0].astype(np.float32)

    def token_counts(self, texts: list[str]) -> list[int]:
        # Counted without truncation, to report how many units the model cuts short.
        counts = self.model.tokenizer(texts, verbose=False)["input_ids"]
        return [len(ids) for ids in counts]


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class MissingEmbeddings(Exception):
    """A unit has no stored vector, or its text changed since the vector was made."""


def build_store(
    units: list[dict], encoder: Encoder, directory: Path, split: str, details: dict
) -> dict:
    """Embed every unit of a split and write it next to a manifest.

    Writes <split>.npy (one row per unit), <split>.ids.json ([paragraph ID, text hash]
    per row) and <split>.manifest.json. Returns the manifest.
    """
    texts = [unit["text"] for unit in units]
    vectors = np.asarray(encoder.encode_documents(texts), dtype=np.float32)
    if vectors.shape[0] != len(units):
        raise ValueError(f"{vectors.shape[0]} vectors for {len(units)} units")
    tokens = encoder.token_counts(texts)
    max_length = details["settings"]["max_length"]
    manifest = details | {
        "split": split,
        "units": len(units),
        "dimensions": int(vectors.shape[1]),
        "units_truncated": sum(n > max_length for n in tokens),
        "longest_unit_tokens": max(tokens) if tokens else 0,
    }
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / f"{split}.npy", vectors)
    ids = [[unit["paragraph_id"], text_hash(unit["text"])] for unit in units]
    (directory / f"{split}.ids.json").write_text(json.dumps(ids), encoding="utf-8")
    (directory / f"{split}.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


class EmbeddingStore:
    """All stored splits of one store, looked up by paragraph ID."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.rows: dict[str, tuple[np.ndarray, int, str]] = {}
        self.manifests: dict[str, dict] = {}
        for ids_path in sorted(directory.glob("*.ids.json")):
            split = ids_path.name.removesuffix(".ids.json")
            vectors = np.load(directory / f"{split}.npy")
            ids = json.loads(ids_path.read_text(encoding="utf-8"))
            for row, (paragraph_id, digest) in enumerate(ids):
                self.rows[paragraph_id] = (vectors, row, digest)
            self.manifests[split] = json.loads(
                (directory / f"{split}.manifest.json").read_text(encoding="utf-8")
            )

    def vectors(self, units: list[dict]) -> np.ndarray:
        out = []
        for unit in units:
            stored = self.rows.get(unit["paragraph_id"])
            if stored is None:
                raise MissingEmbeddings(
                    f"no stored vector for {unit['paragraph_id']} in {self.directory}; "
                    "run scripts/build_embeddings.py for this experiment first"
                )
            vectors, row, digest = stored
            if digest != text_hash(unit["text"]):
                raise MissingEmbeddings(
                    f"the text of {unit['paragraph_id']} changed since it was embedded; "
                    "rebuild with scripts/build_embeddings.py --force"
                )
            out.append(vectors[row])
        return np.stack(out) if out else np.zeros((0, 0), dtype=np.float32)

    def scores(self, units: list[dict], query: np.ndarray) -> list[float]:
        """The inner product of the query vector with each unit's, computed by numpy."""
        return [float(score) for score in self.vectors(units) @ query]


class Store(Protocol):
    """Where paragraph vectors are kept: the files, or the database for the API."""

    def scores(self, units: list[dict], query: np.ndarray) -> list[float]:
        """The query vector's similarity to each unit's vector, in the units' order."""


def file_store(settings: Settings) -> Store:
    return EmbeddingStore(EMBEDDINGS_DIR / settings.store_name())


# The store each new backend takes its vectors from; see `use_stores`.
_store_for: Callable[[Settings], Store] = file_store


def use_stores(store_for: Callable[[Settings], Store]) -> None:
    """Take paragraph vectors from `store_for(settings)` in this process from now on.

    The API calls it with the database's stores before it builds its retriever; the
    experiments keep the files. Backends loaded before are dropped, so none keeps the
    old store.
    """
    global _store_for
    _store_for = store_for
    _BACKENDS.clear()


@dataclass
class Backend:
    encoder: Encoder
    store: Store


def load_backend(settings: Settings) -> Backend:
    store = _store_for(settings)  # before the model, which takes longer to load
    return Backend(SentenceTransformerEncoder(settings), store)


_BACKENDS: dict[Settings, Backend] = {}


def get_backend(settings: Settings) -> Backend:
    """The loaded model and stored vectors for these settings, loaded once per process."""
    if settings not in _BACKENDS:
        _BACKENDS[settings] = load_backend(settings)
    return _BACKENDS[settings]


def similarities(backend: Backend, units: list[dict], question: str) -> list[float]:
    """Cosine similarity of the question to each unit (vectors have unit length)."""
    if not units:
        return []
    return backend.store.scores(units, backend.encoder.encode_query(question))
