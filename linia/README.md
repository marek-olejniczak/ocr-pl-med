# Linia

The final application of the project: import a scan or PDF, detect text
lines, read them with OCR, correct the text and export it.

Design: `docs/superpowers/specs/2026-11-26-linia-rewrite-design.md`.
This directory replaces `app/`. The frontend comes in the next stage.

## Backend

```
linia/backend/
  api/        FastAPI: app factory, security, routes, request schemas
  services/   import, processing, editing, export (the logic)
  db/         SQLite schema and all SQL queries
  models/     model catalog and HTTP client for the model services
  jobs/       background processing queue (one worker thread)
  imaging/    preprocessing, PDF rendering and text layer, line crops
  tests/      pytest, model services replaced by httpx.MockTransport
```

Run it (from `ocr-app/`):

```bash
.venv/bin/python -m uvicorn linia.backend.api.app:create_app --factory --port 8787
```

Run the tests:

```bash
.venv/bin/python -m pytest linia/backend/tests -q
```

Model services are separate Docker containers: detectors from `models.yaml`,
plus every service in `benchmark/docker-compose.yml` as an OCR model.

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `OCR_DATA_DIR` | `linia/data` | database and page images |
| `OCR_MODELS_CONFIG` | `linia/models.yaml` | model catalog (`models.docker.yaml` inside Docker) |
| `OCR_COMPOSE_PATH` | `benchmark/docker-compose.yml` | where OCR services are discovered |
| `OCR_SERVICE_HOST` | `127.0.0.1` | host of the model services (e.g. `host.docker.internal`) |
| `OCR_ALLOWED_HOSTS` | `127.0.0.1,localhost,[::1],testserver` | accepted `Host` headers |
| `OCR_ALLOWED_ORIGINS` | ports 8787 and 5173 on localhost | origins allowed to write |
| `OCR_LOCAL_MODEL_HOSTS` | – | extra hosts treated as local (no confirmation needed: jobs on other hosts need `allow_remote`) |

### API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | liveness |
| GET | `/api/models` | models with status `offline/unloaded/loading/ready/error` |
| POST | `/api/models/{id}/load` | load a model |
| GET, POST | `/api/documents` | list, upload (multipart `file`, ≤ 25 MB) |
| GET, DELETE | `/api/documents/{id}` | document with pages and lines; delete |
| GET | `/api/documents/{id}/pages/{page}/image` | page PNG |
| PUT | `/api/documents/{id}/pages/{page}/lines` | save edited lines `{revision, lines}` |
| POST | `/api/documents/{id}/pages/{page}/restore` | undo/redo `{revision, target_revision}` |
| POST | `/api/documents/{id}/jobs` | start `detect/recognize/pipeline/auto`; remote models need `allow_remote: true` |
| GET | `/api/documents/{id}/jobs`, `/api/jobs/{job}` | job status and progress |
| GET | `/api/documents/{id}/export?format=txt\|layout\|json` | download |
| GET | `/api/documents/{id}/pages/{page}/stages/{stage}` | stage PNG: `original`, `prepared`, `boxes`, `detector_input?detector_id=…` |
| GET | `/api/documents/{id}/pages/{page}/stages/crops` | lines of the page `[{line_id, text}]` for the crop list |
| GET | `/api/documents/{id}/pages/{page}/lines/{line}/crop` | PNG of one line, as sent to OCR |

Errors return `{"detail": "<Polish message>"}` with 404 (missing),
409 (conflict: page changed, or confirmation needed), 413 (file too large),
422 (invalid input), 429 (queue full) or 502 (model service failed to load).
