-- Схема faq: база знаний. Файл data/db/faq.sqlite.
-- Эмбеддинги хранятся как BLOB (256 чисел float32), близость считает функция cos_sim из db.py.
DROP VIEW  IF EXISTS faq.v_faq_published;
DROP TABLE IF EXISTS faq.question_variants;
DROP TABLE IF EXISTS faq.item_rules;
DROP TABLE IF EXISTS faq.item_sources;
DROP TABLE IF EXISTS faq.items;
DROP TABLE IF EXISTS faq.rule_chunks;
DROP TABLE IF EXISTS faq.clusters;
DROP TABLE IF EXISTS faq.topics;

CREATE TABLE faq.topics (
    topic_code      TEXT PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    n_questions     INTEGER,
    n_calls         INTEGER,
    share_calls     REAL,
    avg_answer_len  REAL,
    redirect_rate   REAL,
    problem_rate    REAL,
    avg_call_len    REAL,
    complexity      REAL,
    pain            REAL
);

CREATE TABLE faq.clusters (
    cluster_id      INTEGER PRIMARY KEY,
    topic_code      TEXT REFERENCES topics(topic_code),
    name            TEXT NOT NULL,
    n_questions     INTEGER,
    n_calls         INTEGER,
    avg_answer_len  REAL,
    redirect_rate   REAL,
    problem_rate    REAL,
    pain            REAL
);

CREATE TABLE faq.rule_chunks (
    chunk_id    TEXT PRIMARY KEY,
    source_url  TEXT,
    title       TEXT,
    heading     TEXT,
    text        TEXT NOT NULL
);

CREATE TABLE faq.items (
    faq_id            INTEGER PRIMARY KEY,
    topic_code        TEXT NOT NULL REFERENCES topics(topic_code),
    cluster_id        INTEGER REFERENCES clusters(cluster_id),
    question          TEXT NOT NULL,
    answer            TEXT NOT NULL,
    source_call_id    TEXT,
    confidence_score  REAL CHECK (confidence_score BETWEEN 0 AND 1),
    operator_check    TEXT CHECK (operator_check IN ('верно', 'частично', 'неверно', 'нет в правилах')),
    check_comment     TEXT,
    n_calls           INTEGER,
    rag_similarity    REAL,
    campaign_year     INTEGER DEFAULT 2026,
    is_published      INTEGER,
    emb_model         TEXT,
    embedding         BLOB,
    created_at        TEXT DEFAULT (datetime('now'))
);

CREATE TABLE faq.item_sources (
    faq_id    INTEGER REFERENCES items(faq_id) ON DELETE CASCADE,
    uniqueid  TEXT,
    PRIMARY KEY (faq_id, uniqueid)
);

CREATE TABLE faq.item_rules (
    faq_id    INTEGER REFERENCES items(faq_id) ON DELETE CASCADE,
    chunk_id  TEXT REFERENCES rule_chunks(chunk_id),
    PRIMARY KEY (faq_id, chunk_id)
);

CREATE TABLE faq.question_variants (
    variant_id  INTEGER PRIMARY KEY,
    faq_id      INTEGER REFERENCES items(faq_id) ON DELETE CASCADE,
    text        TEXT NOT NULL,
    source      TEXT,
    uniqueid    TEXT,
    embedding   BLOB
);

CREATE INDEX faq.ix_items_topic ON items (topic_code);
CREATE INDEX faq.ix_variants_faq ON question_variants (faq_id);

CREATE VIEW faq.v_faq_published AS
SELECT t.name AS topic, i.question, i.answer, i.confidence_score, i.source_call_id, i.n_calls,
       (SELECT group_concat(DISTINCT r.source_url)
          FROM item_rules ir JOIN rule_chunks r ON r.chunk_id = ir.chunk_id
         WHERE ir.faq_id = i.faq_id) AS rule_sources
FROM items i JOIN topics t ON t.topic_code = i.topic_code
WHERE i.is_published = 1
ORDER BY t.name, i.n_calls DESC;
