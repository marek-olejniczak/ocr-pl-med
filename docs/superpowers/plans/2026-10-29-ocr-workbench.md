# OCR Workbench Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline with TDD.

**Goal:** Deliver a local OCR editor with independent Docker model selection.
**Architecture:** Reuse pipeline helpers, isolate inference behind HTTP, and
persist document state in SQLite. One worker serializes inference tasks.
**Tech Stack:** FastAPI, SQLite, Pillow, PyMuPDF, React, TypeScript, Vite, Konva.
**Spec:** ../specs/2026-10-29-ocr-workbench-design.md

## Global Constraints

- No changes to the labeling checkout, dataset, or original Gradio behavior.
- No commits, branches or remote writes. Keep services loopback-bound.
- No production mock models. A missing model must have an honest error state.
- Preserve user text and page-coordinate geometry.

## Review Focus

- OCR returning too few texts must fail without silently losing lines.
- Box edits during a job must not be overwritten by late inference.
- Corrupt/oversized uploads must not leave partial documents.
- Deleted documents must not be recreated by queued work.
- Unavailable services must not make document editing unusable.

## Task 1: Persistent API and Model Clients

Files: app/api.py, app/store.py, app/runtime.py, app/model_services.py,
app/models.yaml, app/requirements-web.txt, app/tests/test_workbench.py.
Interfaces: create_app(data_dir, catalog, transport); Store document/page/line
operations; ModelServices status/detect/recognize; JobRunner submit/status.

- [x] Write API integration tests against temporary storage and HTTP fixtures.
- [x] Run pytest and observe missing implementation fail.
- [x] Implement import, editing, service status, jobs and export operations.
- [x] Run the complete workbench test suite, including conflict/failure cases.

## Task 2: Detector Serving and Containers

Files: app/detection_service.py, app/Dockerfile, app/Dockerfile.detector,
app/compose.yaml, app/tests/test_detection_service.py, app/README.md.
Interfaces: GET /health, GET /ready, POST /load, POST /detect; page-pixel boxes.

- [x] Write failing tests for readiness and validated detector responses.
- [x] Implement lazy YOLO/Surya wrappers with independent dependencies.
- [x] Run detector tests and validate Compose configuration.
- [x] Document CPU/GPU limitations, model mounting and existing OCR startup.
- [x] Build the application, YOLO and Tesseract images on this Mac.
- [x] Verify CPU container startup and inference for YOLO, Tesseract and Surya OCR.

## Task 3: Document Workspace

Files: app/frontend/package.json, index.html, tsconfig.json, vite.config.ts,
src/{main.tsx,App.tsx,api.ts,types.ts,PageEditor.tsx,LinePanel.tsx,styles.css}.
Interfaces: same-origin /api; API schemas from Task 1; PNG page assets.

- [x] Write browser acceptance checks for empty, unavailable and edited states.
- [x] Implement document import/navigation, model selectors, jobs and editor.
- [x] Build/typecheck and exercise actual API with controlled HTTP fixtures.
- [x] Verify desktop/mobile geometry and restart persistence; update README.

## Task 4: Final Review

- [x] Run pytest, frontend checks and browser smoke tests.
- [x] Request a fresh-context review and repair important findings.
- [x] Report runnable URLs and explicit real-model verification limitations.

## Ledger

- User approved an isolated sibling worktree and continuing implementation.
- Docker CLI exists, but Docker daemon is unavailable at implementation start.
- Ruling: preserve existing OCR APIs; readiness is tracked conservatively by
  the client instead of changing every benchmark service.
- Final Python validation: `python -m pytest -q --tb=short`, 18 passed.
  Includes multipage PDF import/export, queued deletion, edit conflicts,
  exact revision restoration, unavailable services and invalid model output.
- Final frontend validation: TypeScript/Vite build succeeded; Playwright
  passed 8 desktop/mobile checks. Reviewed both viewport screenshots.
  Regression checks cover export waiting for saves and editor locking until
  job results have been fetched, as well as manual boxes and undo/redo.
- CPU/GPU Compose configurations validate. Dependency check and editor
  diagnostics have no errors. Two independent read-only reviews completed;
  important findings were repaired and regression-tested.
- Docker Desktop was started. Engine 29.6.2 built all three requested images:
  application, YOLO detector and Polish Tesseract. Compose startup then
  stalled for over two minutes while creating the YOLO container with its
  read-only checkpoint mount. The startup client was stopped. Actual
  container readiness, inference and model quality remain unverified;
  Surya and CUDA images were not built. No host configuration was changed
  to work around this environment issue.
- Native API restored at http://127.0.0.1:8787 and Vite frontend retained at
  http://127.0.0.1:5173. Own browser-test documents were removed. The isolated
  Docker volume and partially created containers may remain; no volume was
  erased. The sibling detached `ocr-app` worktree is preserved, with no
  commits, branches, staging or remote publishing. Original checkout and
  labeling data were left unchanged.
- Follow-up 2026-11-05: restarted native API/Vite and reran validation:
  18 Python tests, 8 desktop/mobile Playwright tests and frontend build pass.
  Docker now responds. Started the existing YOLO and Tesseract containers,
  built/started Surya OCR, and downloaded its 1.34 GB base-model weights into
  the dedicated cache volume. All three services report ready through the
  application's API. Real jobs detected three printed lines, recognized all
  three correctly with Tesseract, then recognized the first line correctly
  with Surya; TXT export matches stored results. Kept `kontrola-modeli.png`
  as an inspectable verification document. The earlier CPU runtime blocker
  is resolved; handwriting quality, LoRA, Surya detection and CUDA inference
  remain unverified. README now explains native/API model-only startup,
  Surya as the default selection, and manual status refresh.