-- Таблицы для сырых звонков (raw) и очищенных реплик (stg).
-- raw и stg - отдельные файлы data/db/raw.sqlite и data/db/stg.sqlite, подключаются в db.py
DROP TABLE IF EXISTS stg.utterances;
DROP TABLE IF EXISTS stg.calls;
DROP TABLE IF EXISTS raw.pbx_calls_dialog;

CREATE TABLE raw.pbx_calls_dialog (
    uniqueid        TEXT PRIMARY KEY,
    dialog          TEXT,
    processed       INTEGER,
    error           INTEGER,
    error_text      TEXT,
    cleaned_dialog  TEXT,
    call_ts         TEXT,         -- время звонка, UTC
    loaded_at       TEXT DEFAULT (datetime('now'))
);

CREATE TABLE stg.utterances (
    uniqueid   TEXT,
    turn_no    INTEGER,
    role       TEXT CHECK (role IN ('operator', 'client')),
    text       TEXT,
    PRIMARY KEY (uniqueid, turn_no)
);

CREATE TABLE stg.calls (
    uniqueid          TEXT PRIMARY KEY,
    call_ts           TEXT,
    source_field      TEXT,
    caller_type       TEXT,
    n_turns           INTEGER,
    n_client_chars    INTEGER,
    n_operator_chars  INTEGER,
    is_relevant       INTEGER,
    drop_reason       TEXT,
    pii_masked        INTEGER
);
