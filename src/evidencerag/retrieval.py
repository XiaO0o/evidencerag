"""Retrieve paragraphs of one paper for a question.

This module reads corpus files only. `load_corpus` rejects any record that is not a
corpus unit, so an annotation file cannot be passed in by mistake.

Every search function has the same shape: (units, question, top_k, ...parameters)
and returns ranked results. `make_retriever` builds one from a config.
"""

import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache, partial
from pathlib import Path

import snowballstemmer

from evidencerag.bm25 import BM25, tokenize
from evidencerag.qasper_process import abstract_id

CORPUS_FIELDS = {
    "paragraph_id",
    "paper_id",
    "section_index",
    "paragraph_index",
    "section_name",
    "text",
}


class NotACorpusFile(Exception):
    """A record has fields other than those of a corpus unit."""


def load_corpus(path: Path) -> dict[str, list[dict]]:
    """Read a corpus JSON Lines file into {paper_id: units in file order}."""
    by_paper: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            unit = json.loads(line)
            if set(unit) != CORPUS_FIELDS:
                raise NotACorpusFile(
                    f"{path}:{line_number}: fields {sorted(unit)} are not those of a corpus unit"
                )
            by_paper.setdefault(unit["paper_id"], []).append(unit)
    return by_paper


def _results(units: list[dict], order: list[int], scores: list[float]) -> list[dict]:
    return [
        {
            "rank": rank,
            "score": scores[i],
            "paragraph_id": units[i]["paragraph_id"],
            "section_name": units[i]["section_name"],
            "text": units[i]["text"],
        }
        for rank, i in enumerate(order, start=1)
    ]


STEMMERS = ("snowball-english",)


@cache
def _snowball_english(word: str) -> str:
    # A new stemmer for every word. A stemmer keeps the word it works on in itself, so
    # two threads that share one spoil each other's words, and the cache would keep them.
    return snowballstemmer.stemmer("english").stemWord(word)


def analyse(text: str, stemmer: str | None = None) -> list[str]:
    """Tokens BM25 compares: `tokenize`, then optionally reduced to a common stem.

    With "snowball-english" (the Snowball English algorithm, also called Porter2),
    "datasets" and "dataset" both become "dataset", and "outperforming" becomes
    "outperform". Questions and paragraphs must go through the same analysis.
    """
    tokens = tokenize(text)
    if stemmer is None:
        return tokens
    if stemmer == "snowball-english":
        return [_snowball_english(token) for token in tokens]
    raise ValueError(f"unknown stemmer {stemmer!r}; known: {list(STEMMERS)}")


def indexed_text(unit: dict, section_names: bool) -> str:
    """The text BM25 indexes for a unit; results always show the unit's own text."""
    if section_names and unit["section_name"]:
        return f"{unit['section_name']}\n{unit['text']}"
    return unit["text"]


def search_bm25(
    units: list[dict],
    question: str,
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
    stemmer: str | None = None,
    rank_abstract: bool = True,
    index_section_names: bool = False,
) -> list[dict]:
    """Rank the units of one paper against the question.

    Statistics (term rarity, average length) are computed over the ranked units only,
    so a term is rare or common relative to this paper. Units that share no term with
    the question score zero and are not returned; the result can be shorter than
    top_k, or empty. Ties keep the order of the paper.

    Options; each defaults to the baseline behaviour:
    - stemmer: reduce question and paragraph words to a stem (see `analyse`).
    - rank_abstract=False: leave the abstract out of the ranking, and out of the
      statistics. It stays in the corpus; this only stops it taking a result slot.
    - index_section_names: put each unit's section heading (the full path, such as
      "Experiments ::: Datasets") in front of its text for scoring.
    """
    if not rank_abstract:
        units = without_abstract(units)
    index = BM25(
        [analyse(indexed_text(unit, index_section_names), stemmer) for unit in units],
        k1=k1,
        b=b,
    )
    scores = index.scores(analyse(question, stemmer))
    ranked = sorted(
        (i for i, score in enumerate(scores) if score > 0),
        key=lambda i: -scores[i],
    )
    return _results(units, ranked[:top_k], scores)


def search_random(
    units: list[dict], question: str, top_k: int = 5, seed: int = 0
) -> list[dict]:
    """Return up to top_k units in random order: the floor every method has to beat.

    The order depends only on the seed, the paper and the question text, so a run
    can be repeated exactly.
    """
    paper_id = units[0]["paper_id"] if units else ""
    rng = random.Random(f"{seed}:{paper_id}:{question}")
    order = rng.sample(range(len(units)), min(top_k, len(units)))
    return _results(units, order, [0.0] * len(units))


def without_abstract(units: list[dict]) -> list[dict]:
    return [u for u in units if u["paragraph_id"] != abstract_id(u["paper_id"])]


def search_dense(
    units: list[dict],
    question: str,
    top_k: int = 5,
    *,
    model: str,
    revision: str,
    query_instruction: str,
    max_length: int,
    device: str = "cpu",
    dtype: str = "float32",
    rank_abstract: bool = True,
) -> list[dict]:
    """Rank the units of one paper by cosine similarity of their embeddings to the question's.

    Every unit gets a score, so the result always has min(top_k, units) entries. Ties
    keep the order of the paper. Paragraph vectors come from the store built by
    `scripts/build_embeddings.py`; see `evidencerag.dense`.
    """
    from evidencerag import dense

    if not rank_abstract:
        units = without_abstract(units)
    settings = dense.Settings(
        model, revision, query_instruction, max_length, device, dtype
    )
    scores = dense.similarities(dense.get_backend(settings), units, question)
    ranked = sorted(range(len(units)), key=lambda i: -scores[i])
    return _results(units, ranked[:top_k], scores)


def _load_dense(parameters: dict) -> None:
    """Load the model and stored vectors before the first question, not during it."""
    search_dense([], "", **parameters)


def reciprocal_rank_fusion(rankings: list[list[str]], k: float) -> dict[str, float]:
    """Fused score of each paragraph ID: the sum, over rankings, of 1 / (k + rank).

    Only ranks are used, so retrievers whose scores are on different scales (BM25
    scores, cosine similarities) can be combined. Ranks start at 1; a paragraph that
    a ranking does not contain gets nothing from it. A larger k flattens the
    difference between the first places.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, paragraph_id in enumerate(ranking, start=1):
            scores[paragraph_id] = scores.get(paragraph_id, 0.0) + 1 / (k + rank)
    return scores


def search_fusion(
    units: list[dict],
    question: str,
    top_k: int = 5,
    *,
    retrievers: list[Callable[..., list[dict]]],
    k: float,
) -> list[dict]:
    """Rank the units of one paper by reciprocal rank fusion of several full rankings.

    Each retriever ranks every unit it returns; the fused order is by summed
    1 / (k + rank). Units no retriever returns are not returned. Ties keep the order
    of the paper.
    """
    rankings = [
        [r["paragraph_id"] for r in retriever(units, question, top_k=len(units))]
        for retriever in retrievers
    ]
    scores = reciprocal_rank_fusion(rankings, k)
    position = {unit["paragraph_id"]: i for i, unit in enumerate(units)}
    ranked = sorted(
        (position[paragraph_id] for paragraph_id in scores),
        key=lambda i: (-scores[units[i]["paragraph_id"]], i),
    )
    return _results(
        units, ranked[:top_k], [scores.get(u["paragraph_id"], 0.0) for u in units]
    )


def search_rerank(
    units: list[dict],
    question: str,
    top_k: int = 5,
    *,
    first_stage: Callable[..., list[dict]],
    depth: int,
    scorer,
) -> list[dict]:
    """Reorder the first `depth` results of a first-stage retriever by a reranker's scores.

    The first stage ranks the whole paper; the reranker scores only its top `depth`
    units, which are then ordered by that score (ties keep the first-stage order).
    Units below `depth` follow in first-stage order, with no reranker score.
    """
    candidates = first_stage(units, question, top_k=len(units))
    head, tail = candidates[:depth], candidates[depth:]
    scores = scorer.score(question, [c["text"] for c in head])
    order = sorted(range(len(head)), key=lambda i: (-scores[i], i))
    ranked = [head[i] | {"score": scores[i]} for i in order]
    ranked += [c | {"score": None} for c in tail]
    return [r | {"rank": n} for n, r in enumerate(ranked[:top_k], start=1)]


def _positive_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive whole number, got {value!r}")
    return value


def _build_rerank(parameters: dict) -> Callable[..., list[dict]]:
    from evidencerag import reranking

    options = RETRIEVERS["rerank"].options
    settings = reranking.Settings(
        model=parameters["model"],
        revision=parameters["revision"],
        instruction=parameters["instruction"],
        max_length=_positive_int("max_length", parameters["max_length"]),
        device=parameters.get("device", options["device"][0]),
        dtype=parameters.get("dtype", options["dtype"][0]),
    )
    depth = _positive_int("depth", parameters["depth"])
    # The first stage is built, checked and loaded once, here, and so is the reranker.
    return partial(
        search_rerank,
        first_stage=make_retriever(parameters["first_stage"]),
        depth=depth,
        scorer=reranking.get_scorer(settings),
    )


def _build_fusion(parameters: dict) -> Callable[..., list[dict]]:
    components, k = parameters["components"], parameters["k"]
    if not isinstance(components, list) or len(components) < 2:
        raise ValueError("fusion needs a list of at least two retriever configs")
    if isinstance(k, bool) or not isinstance(k, int | float) or k <= 0:
        raise ValueError(f"fusion constant k must be a positive number, got {k!r}")
    # Each component is built, checked and loaded once, here.
    return partial(
        search_fusion, retrievers=[make_retriever(c) for c in components], k=k
    )


@dataclass(frozen=True)
class Method:
    function: Callable[..., list[dict]]
    required: frozenset[str]
    # Options with their allowed values; the first allowed value is the default. For
    # BM25 these were added after the first recorded experiments, and each default is
    # the earlier behaviour.
    options: dict[str, tuple] = field(default_factory=dict)
    # Called once with the parameters when the retriever is built, to load models.
    prepare: Callable[[dict], None] | None = None
    # Builds the retriever from the parameters instead of fixing them on `function`.
    build: Callable[[dict], Callable[..., list[dict]]] | None = None


RETRIEVERS: dict[str, Method] = {
    "bm25": Method(
        search_bm25,
        frozenset({"k1", "b"}),
        {
            "stemmer": (None, *STEMMERS),
            "rank_abstract": (True, False),
            "index_section_names": (False, True),
        },
    ),
    "random": Method(search_random, frozenset({"seed"})),
    "dense": Method(
        search_dense,
        frozenset({"model", "revision", "query_instruction", "max_length"}),
        {
            "device": ("cpu", "mps", "cuda"),
            "dtype": ("float32", "bfloat16", "float16"),
            "rank_abstract": (True, False),
        },
        prepare=_load_dense,
    ),
    # Components are complete retriever configs, such as those of recorded runs.
    "fusion": Method(
        search_fusion, frozenset({"components", "k"}), build=_build_fusion
    ),
    # The first stage is a complete retriever config, such as that of a recorded run.
    "rerank": Method(
        search_rerank,
        frozenset(
            {"first_stage", "depth", "model", "revision", "instruction", "max_length"}
        ),
        {
            "device": ("cpu", "mps", "cuda"),
            "dtype": ("float32", "bfloat16", "float16"),
        },
        build=_build_rerank,
    ),
}


def _allowed(value, choices: tuple) -> bool:
    # Compare type as well as value: 1 == True in Python, but 1 is not a valid flag.
    return any(type(value) is type(choice) and value == choice for choice in choices)


def make_retriever(config: dict) -> Callable[..., list[dict]]:
    """Build a search function from a config such as {"method": "bm25", "k1": 1.5, "b": 0.75}.

    Required parameters must be given, options must have one of their allowed values,
    and no other key is accepted, so a misspelt key is an error instead of a silent
    default. Call the result as retriever(units, question, top_k=...).
    """
    parameters = dict(config)
    method_name = parameters.pop("method", None)
    if method_name not in RETRIEVERS:
        raise ValueError(
            f"unknown retriever method {method_name!r}; known: {sorted(RETRIEVERS)}"
        )
    method = RETRIEVERS[method_name]
    given = set(parameters)
    if not method.required <= given <= method.required | set(method.options):
        raise ValueError(
            f"retriever {method_name!r} needs the parameters {sorted(method.required)} "
            f"and accepts the options {sorted(method.options)}; got {sorted(given)}"
        )
    for name in given & set(method.options):
        if not _allowed(parameters[name], method.options[name]):
            raise ValueError(
                f"option {name!r} must be one of {list(method.options[name])}, "
                f"got {parameters[name]!r}"
            )
    if method.build is not None:
        return method.build(parameters)
    if method.prepare is not None:
        method.prepare(parameters)
    return partial(method.function, **parameters)


def configs_within(config: dict) -> list[dict]:
    """The config and, for fusion, every config it is built from, depth first."""
    found = [config]
    for component in config.get("components", []):
        found += configs_within(component)
    if "first_stage" in config:
        found += configs_within(config["first_stage"])
    return found


def dense_settings(config: dict):
    """The dense.Settings of a dense retriever config, with search_dense's defaults."""
    from evidencerag import dense

    options = RETRIEVERS["dense"].options
    return dense.Settings(
        config["model"],
        config["revision"],
        config["query_instruction"],
        config["max_length"],
        config.get("device", options["device"][0]),
        config.get("dtype", options["dtype"][0]),
    )


def dense_stores(config: dict) -> list[str]:
    """The names of the embedding stores that a retriever config's dense parts use."""
    return sorted(
        {
            dense_settings(part).store_name()
            for part in configs_within(config)
            if part["method"] == "dense"
        }
    )


def _runs_a_model(part: dict) -> bool:
    # A method that is not known here, such as a test's stand-in, loads no model.
    method = RETRIEVERS.get(part["method"])
    return method is not None and "device" in method.options


def devices(config: dict) -> list[str]:
    """The devices that a retriever config's models run on; none for keyword methods."""
    return sorted(
        {
            part.get("device", RETRIEVERS[part["method"]].options["device"][0])
            for part in configs_within(config)
            if _runs_a_model(part)
        }
    )


def on_device(config: dict, device: str) -> dict:
    """A copy of a retriever config whose models run on `device`, and nothing else new.

    The paragraph vectors stay those the config names: the name of an embedding store
    includes the device its vectors were built on (`stores_on_device`).
    """
    allowed = RETRIEVERS["dense"].options["device"]
    if device not in allowed:
        raise ValueError(f"device must be one of {list(allowed)}, got {device!r}")

    def moved(part: dict) -> dict:
        part = dict(part)
        if _runs_a_model(part):
            part["device"] = device
        if "components" in part:
            part["components"] = [moved(component) for component in part["components"]]
        if "first_stage" in part:
            part["first_stage"] = moved(part["first_stage"])
        return part

    return moved(config)


def stores_on_device(config: dict, device: str) -> dict[str, str]:
    """{the store a dense part would name on `device`: the store it names in config}."""
    settings = [
        dense_settings(part)
        for part in configs_within(config)
        if part["method"] == "dense"
    ]
    return {
        replace(each, device=device).store_name(): each.store_name()
        for each in settings
    }


def models(config: dict) -> list[dict]:
    """The models a retriever config loads: method, model and revision, once each."""
    found = []
    for part in configs_within(config):
        if "model" in part:
            model = {key: part[key] for key in ("method", "model", "revision")}
            if model not in found:
                found.append(model)
    return found


def changed_options(config: dict) -> dict:
    """The options in a retriever config that differ from the method's defaults."""
    method = RETRIEVERS[config["method"]]
    return {
        name: config[name]
        for name, allowed in method.options.items()
        if name in config and config[name] != allowed[0]
    }
