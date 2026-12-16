-- What POST /ask reads: the papers and paragraphs of train and dev, and the stored
-- paragraph vectors; and for the web page, the papers' titles and the QASPER questions
-- of train. Only scripts/load_db.py writes them (evidencerag.database).
-- And what the API writes: a row for every question asked (queries).
-- Every statement can run again on a database that already has the schema, so running
-- scripts/load_db.py again adds what a newer schema has, and changes no load.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per loaded split, with the files it came from. A second load of the same
-- files changes nothing; a load of other files is refused.
CREATE TABLE IF NOT EXISTS loads (
    split text PRIMARY KEY CHECK (split IN ('train', 'dev')),
    corpus_file text NOT NULL,
    corpus_sha256 text NOT NULL,
    store text NOT NULL,
    vectors_sha256 text NOT NULL,
    ids_sha256 text NOT NULL,
    papers integer NOT NULL,
    paragraphs integer NOT NULL,
    loaded_at timestamptz NOT NULL DEFAULT now(),
    git_commit text,
    uncommitted_code_changes boolean
);

CREATE TABLE IF NOT EXISTS papers (
    paper_id text PRIMARY KEY,
    split text NOT NULL REFERENCES loads (split),
    title text
);
-- The title came with the web page; a database loaded before gets the column here,
-- and scripts/load_db.py fills it.
ALTER TABLE papers ADD COLUMN IF NOT EXISTS title text;

-- The QASPER questions of train, in the order of the annotations file, which the web
-- page offers as examples: the full train run answered every one, so each has a
-- stored response. Their answers and evidence are not kept here.
CREATE TABLE IF NOT EXISTS questions (
    question_id text PRIMARY KEY,
    paper_id text NOT NULL REFERENCES papers (paper_id),
    position integer NOT NULL CHECK (position >= 0),
    question text NOT NULL,
    UNIQUE (paper_id, position)
);

-- A paper's units in the order of the corpus file. The abstract is position 0. A
-- missing section name (NULL) and an empty one ('') are kept apart, as in the corpus.
CREATE TABLE IF NOT EXISTS paragraphs (
    paragraph_id text PRIMARY KEY,
    paper_id text NOT NULL REFERENCES papers (paper_id),
    position integer NOT NULL CHECK (position >= 0),
    is_abstract boolean NOT NULL,
    section_index integer,
    paragraph_index integer,
    section_name text,
    text text NOT NULL,
    text_sha256 text NOT NULL,
    UNIQUE (paper_id, position)
);

-- Vectors of unit length from an embedding store under data/embeddings/, named as
-- that store. A question searches only its own paper, about 52 units on average, so
-- pgvector scans them exactly and no approximate index (HNSW, IVFFlat) is built.
CREATE TABLE IF NOT EXISTS embeddings (
    store text NOT NULL,
    paragraph_id text NOT NULL REFERENCES paragraphs (paragraph_id),
    embedding vector(1024) NOT NULL,
    PRIMARY KEY (store, paragraph_id)
);

-- One row per POST /ask, whatever its status, written by the API (evidencerag.api).
-- The paper ID and question are kept as sent, so they need not be a loaded paper or
-- a valid question, and are NULL when the body has none. The answer and the text of
-- paragraphs are not kept, since answers can quote the paper; the request key finds
-- the stored response. Columns of what a question did not reach are NULL: no request
-- key for an unknown paper, no seconds for a body refused before it was read.
CREATE TABLE IF NOT EXISTS queries (
    query_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    asked_at timestamptz NOT NULL DEFAULT now(),
    paper_id text,
    question text,
    status integer NOT NULL,
    outcome text,
    error text,
    experiment text NOT NULL,
    request_key text,
    stored boolean,
    cost_usd double precision,
    context text[],
    citations text[],
    retrieval_seconds double precision,
    answer_seconds double precision,
    seconds double precision,
    devices text[],
    git_commit text,
    uncommitted_code_changes boolean
);

-- The devices that ran the retriever's models came with Docker, whose containers run
-- them on the CPU; a log made before gets the column here, NULL in its earlier rows.
ALTER TABLE queries ADD COLUMN IF NOT EXISTS devices text[];
