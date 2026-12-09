# Linia

The final application of the project: import a scan or PDF, detect text
lines, read them with OCR, correct the text and export it.

Design: `docs/superpowers/specs/2026-11-26-linia-rewrite-design.md`.
This directory replaces `app/`.

**Running it on a server (Docker): [DEPLOY.md](DEPLOY.md)** (in Polish, step by step).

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
| `OCR_MODELS_CONFIG` | `linia/models.yaml` | model catalog (`docker/models.yaml` inside Docker) |
| `OCR_COMPOSE_PATH` | `benchmark/docker-compose.yml` | where OCR services are discovered |
| `OCR_SERVICE_HOST` | `127.0.0.1` | host of the model services (e.g. `host.docker.internal`) |
| `OCR_ALLOWED_HOSTS` | `127.0.0.1,localhost,[::1],testserver` | accepted `Host` headers |
| `OCR_ALLOWED_ORIGINS` | ports 8787 and 5173 on localhost | origins allowed to write |
| `OCR_FRONTEND_DIR` | `linia/frontend/dist` | built frontend, served at `/` when it exists |
| `OCR_CORRECTOR_URL` | `http://127.0.0.1:5056` | post-OCR corrector (`ocr-postprocess serve`); empty: off |
| `OCR_LOCAL_MODEL_HOSTS` | – | extra hosts treated as local (no confirmation needed: jobs on other hosts need `allow_remote`) |

### API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | liveness |
| GET | `/api/models` | models with status `offline/unloaded/loading/ready/error` |
| GET | `/api/corrector` | is the post-OCR corrector running `{available, message}` |
| POST | `/api/models/{id}/load` | load a model |
| GET, POST | `/api/documents` | list, upload (multipart `file`, ≤ 25 MB) |
| GET, DELETE | `/api/documents/{id}` | document with pages and lines; delete |
| GET | `/api/documents/{id}/pages/{page}/image` | page PNG |
| PUT | `/api/documents/{id}/pages/{page}/lines` | save edited lines `{revision, lines}` |
| POST | `/api/documents/{id}/pages/{page}/restore` | undo/redo `{revision, target_revision}` |
| POST | `/api/documents/{id}/jobs` | start `detect/recognize/pipeline/auto`; remote models need `allow_remote: true`; `postprocess: true` runs the corrector |
| GET | `/api/documents/{id}/jobs`, `/api/jobs/{job}` | job status and progress |
| GET | `/api/documents/{id}/export?format=txt\|layout\|json` | download |
| GET | `/api/documents/{id}/pages/{page}/stages/{stage}` | stage PNG: `original`, `prepared`, `boxes`, `detector_input?detector_id=…` |
| GET | `/api/documents/{id}/pages/{page}/stages/crops` | lines of the page `[{line_id, text}]` for the crop list |
| GET | `/api/documents/{id}/pages/{page}/lines/{line}/crop` | PNG of one line, as sent to OCR |

Errors return `{"detail": "<Polish message>"}` with 404 (missing),
409 (conflict: page changed, or confirmation needed), 413 (file too large),
422 (invalid input), 429 (queue full) or 502 (model service failed to load).

Jobs that need the user's consent answer 409 with an extra field
`"confirm": "replace_existing"` or `"allow_remote"`: the request field to set
to `true` when asking again.

## Correction after OCR

Optional step after OCR, made by Marek (branch `postprocessing` of ocr-pl-med,
package `postprocessing/package`). It gets only the text of the freshly read
lines of a page and swaps a word missing from the dictionary for a dictionary
word when its model of Surya's typical mistakes clearly points to it
(`WZGORZE` → `WZGÓRZE`). It does not look at the scan, add missing words or
join broken lines. It was tuned for the Surya adapter `v4_200k_25k`
(CER 10.40 % → 8.87 % on the frozen test set, mostly on anatomy notes).

Linia uses its HTTP service (static mode, CPU, offline after setup):

```bash
python3.12 -m venv .venv-postprocess           # the package needs Python >= 3.10
.venv-postprocess/bin/pip install ./postprocessing/package   # from the ocr-pl-med repo, without [surya]
.venv-postprocess/bin/ocr-postprocess setup    # once: dictionaries (~70 MB) + index, ~420 MB in $PP_CACHE
.venv-postprocess/bin/ocr-postprocess serve --port 5056 --preload
```

`setup` downloads over HTTPS; on a Mac with a Python from uv/pyenv that does
not see the system certificates, run it with
`SSL_CERT_FILE=<(security find-certificate -a -p /System/Library/Keychains/SystemRootCertificates.keychain)`.

- The switch "Korekta po OCR" is in the OCR model menu (on by default, used only
  when the service answers).
- The whole page goes in one request. The text OCR read is kept in the line's
  `ocr_text`; the line editor shows it with "przywróć".
- Lines corrected by a person and text taken from a PDF are not sent.
- If the corrector fails, the OCR text is saved and the job ends with a note.
- The service listens only on 127.0.0.1; in Docker it needs a wrapper (step 10).

## Frontend

```
linia/frontend/
  src/
    App.tsx            the window: shared state, wiring of the parts below
    api.ts             every backend call, ApiError with the Polish message
    types.ts           the JSON shapes the backend sends
    queries.ts         documents, models, corrector status (TanStack Query cache)
    useLatestJob.ts    follows a running job, reloads the document page by page
    usePageSaving.ts   saving lines one after another, undo/redo
    processing.ts      starting a job with the backend's confirmations
    lines.ts           pure functions that change a page's list of lines
    history.ts         undo/redo stacks of page revisions
    polish.ts          Polish plural forms
    components/        Sidebar, TopBar, TextColumn (+ LineText), ScanView (+ PageCanvas),
                       StagesPanel, ModelPicker, ProcessButton, Dialog, Toast
  tests/               Playwright main flow + fake model service
```

Development (two terminals, from `ocr-app/`):

```bash
.venv/bin/python -m uvicorn linia.backend.api.app:create_app --factory --port 8787
cd linia/frontend && npm install && npm run dev      # http://localhost:5173
```

`LINIA_API=http://127.0.0.1:8788 npm run dev` points the dev server at a
backend on another port.

Production: `npm run build` writes `linia/frontend/dist`; the backend then
serves the app itself at http://127.0.0.1:8787.

Tests (from `linia/frontend/`):

```bash
npm test          # vitest: line helpers, undo/redo, confirmations, plurals
npx tsc           # type check
npm run e2e       # Playwright: upload → process → correct → undo → box → export → stages → delete
```

The end-to-end test starts its own fake model service (`tests/fake_models.py`,
port 8199), a backend with an empty data folder (port 8788, corrector off) and
Vite (port 5174).
