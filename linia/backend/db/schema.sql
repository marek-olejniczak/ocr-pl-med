-- Linia database schema. Executed on every start; IF NOT EXISTS makes it idempotent.

CREATE TABLE IF NOT EXISTS documents (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

-- Page images live on disk: <data_dir>/<document_id>/<page_id>.png
CREATE TABLE IF NOT EXISTS pages (
    id            TEXT PRIMARY KEY,
    document_id   TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    number        INTEGER NOT NULL,
    width         INTEGER NOT NULL,
    height        INTEGER NOT NULL,
    revision      INTEGER NOT NULL DEFAULT 0,
    has_pdf_text  INTEGER NULL,          -- NULL: not a PDF page
    UNIQUE (document_id, number)
);

-- Coordinates are pixels of the prepared page image.
CREATE TABLE IF NOT EXISTS lines (
    id             TEXT PRIMARY KEY,
    page_id        TEXT NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    position       INTEGER NOT NULL,     -- reading order on the page
    x              REAL NOT NULL,
    y              REAL NOT NULL,
    w              REAL NOT NULL,
    h              REAL NOT NULL,
    text           TEXT NOT NULL,
    original_text  TEXT NOT NULL,        -- what the model (or PDF) produced
    ocr_text       TEXT NULL,            -- OCR's text before the post-OCR corrector; NULL: no correction ran
    score          REAL NULL,            -- detector confidence, if any
    source         TEXT NOT NULL CHECK (source IN ('manual', 'auto', 'pdf', 'pdf-checkbox')),
    ocr_model      TEXT NULL,
    corrected      INTEGER NOT NULL,     -- text edited by a person
    stale          INTEGER NOT NULL      -- box moved after the text was read
);

CREATE INDEX IF NOT EXISTS lines_by_page ON lines (page_id, position);

-- Full list of a page's lines after each revision; used for undo/redo.
CREATE TABLE IF NOT EXISTS page_snapshots (
    page_id     TEXT NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    revision    INTEGER NOT NULL,
    lines_json  TEXT NOT NULL,
    PRIMARY KEY (page_id, revision)
);

-- No foreign key on purpose: deleting a document must not erase the record
-- of a job that is still running on it.
CREATE TABLE IF NOT EXISTS jobs (
    id           TEXT PRIMARY KEY,
    document_id  TEXT NOT NULL,
    action       TEXT NOT NULL,
    status       TEXT NOT NULL,          -- queued | running | done | error
    stage        TEXT NOT NULL,
    completed    INTEGER NOT NULL,
    total        INTEGER NOT NULL,
    page_number  INTEGER NULL,
    error        TEXT NULL,             -- failure message, or for a done job a note about skipped pages
    created_at   TEXT NOT NULL
);
