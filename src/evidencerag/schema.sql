-- What POST /ask reads: the papers and paragraphs of train and dev, and the stored
-- paragraph vectors. Only scripts/load_db.py writes them (evidencerag.database).
-- Every statement can run again on a database that already has the schema.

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
    split text NOT NULL REFERENCES loads (split)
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
