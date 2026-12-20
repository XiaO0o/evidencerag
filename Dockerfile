# syntax=docker/dockerfile:1
# The API and the web page, with the retriever's models on the CPU. compose.yaml builds
# it, passes the served experiment (EXPERIMENT) and mounts data/, which never goes into
# the image: it holds paper text and stored responses. See the Docker section of docs/usage.md.

ARG PYTHON=3.14.6-slim

# The libraries at the versions that built the paragraph vectors and the contexts
# (docker/constraints.txt), with PyTorch built for the CPU only, without CUDA.
FROM python:${PYTHON} AS packages
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore
WORKDIR /app
COPY docker/constraints.txt docker/constraints.txt
COPY pyproject.toml ./
# A placeholder for the package, so that pip reads its dependencies here, and new code
# does not install them again.
RUN mkdir -p src/evidencerag && touch src/evidencerag/__init__.py
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
        --constraint docker/constraints.txt torch \
 && pip install --constraint docker/constraints.txt ".[api,db,dense,claude]" \
 && pip check \
 && pip uninstall --yes evidencerag \
 && rm -r src

# The models the served experiment's retriever loads, at their recorded revisions.
FROM packages AS model-list
ARG EXPERIMENT
COPY src/ src/
COPY experiments/ experiments/
RUN --mount=type=cache,target=/root/.cache/pip \
    test -n "$EXPERIMENT" \
 && pip install --no-deps . \
 && python -c "import json, pathlib, sys; \
from evidencerag import ask; \
from evidencerag.retrieval import models; \
setting = ask.load_setting(pathlib.Path(sys.argv[1])); \
print(json.dumps(models(setting.retriever)))" "$EXPERIMENT" > /models.json

# Downloaded once, by loading each model as the API does; only the list above decides
# this stage, so new code or records do not download them again.
FROM packages AS models
ENV HF_HOME=/opt/huggingface
COPY --from=model-list /models.json /models.json
RUN python - <<'EOF'
import json

from sentence_transformers import CrossEncoder, SentenceTransformer

load = {"dense": SentenceTransformer, "rerank": CrossEncoder}
for model in json.load(open("/models.json")):
    load[model["method"]](model["model"], revision=model["revision"], device="cpu")
EOF

# The commit the image is built from, and whether its code files had uncommitted
# changes, read by provenance.git_state from the build context; only the result is
# kept, as the image holds neither git nor .git.
FROM python:${PYTHON} AS commit
RUN apt-get update \
 && apt-get install --yes --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*
RUN --mount=type=bind,target=/src \
    git config --global --add safe.directory /src \
 && git config --global core.fileMode false \
 && cd /src \
 && GIT_OPTIONAL_LOCKS=0 python -c "import importlib.util, json; \
spec = importlib.util.spec_from_file_location('provenance', 'src/evidencerag/provenance.py'); \
provenance = importlib.util.module_from_spec(spec); \
spec.loader.exec_module(provenance); \
print(json.dumps(provenance.git_state()))" > /build.json

FROM packages
ENV HF_HOME=/opt/huggingface \
    HF_HUB_OFFLINE=1
RUN useradd --create-home --uid 1000 evidencerag
COPY --from=models --chown=1000:1000 /opt/huggingface /opt/huggingface
COPY src/ src/
COPY scripts/ scripts/
COPY experiments/ experiments/
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-deps --editable .
COPY --from=commit /build.json src/evidencerag/build.json
USER evidencerag
EXPOSE 8000
