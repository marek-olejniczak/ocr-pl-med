# Local OCR Workbench

## Intent and Approval

The user approved a separate React + FastAPI OCR application using Docker model
services and requested implementation on 2026-10-29. Labeling remains separate.
Work in a detached worktree; do not commit, create branches, or publish.

## Approaches

1. Extend Gradio: cheapest for dropdowns, poor fit for a persistent line editor.
2. React + FastAPI with HTTP model services: selected; reuse the current pipeline.
3. Merge labeling and OCR: rejected for now; training data and user files differ.

## Acceptance

- Import an image or PDF; keep documents and results locally across restarts.
- Select detection and OCR independently; show unavailable, unloaded, loading,
  ready and error states without claiming that liveness proves readiness.
- Detect lines, recognize them, or run both stages with job progress.
- Add, resize and delete boxes; edit text; recognize selected lines again.
- Do not overwrite corrected text implicitly; mark moved boxes as stale.
- Export corrected reading-order text and structured JSON; delete documents.
- Model services may be localhost or explicitly configured remote addresses.
- Bind the application to loopback by default; do not log document content.
- Preserve the existing Gradio application, benchmark APIs and dataset.

## Architecture

Keep the UI-free pipeline helpers. FastAPI owns validated document operations,
SQLite persistence, local files and a single-worker job queue. A YAML catalog
contains detector profiles and optional OCR options; existing benchmark OCR
services remain discoverable. HTTP adapters validate model output cardinality
and box geometry. Heavy inference dependencies stay out of the web backend.

React + TypeScript + Vite provides an unframed document workspace: document
navigation, page image with editable boxes, and a synchronized line list.
Use react-konva for box interaction and lucide-react for command icons.

Store coordinates in prepared-page pixels, never screen pixels. Reuse global
geometric and detector-only photometric preprocessing. Process pages lazily and
retain the prepared page for display, crops and subsequent manual boxes.

YOLO and Surya detection receive HTTP serving wrappers. Existing OCR services
retain /health, /load and /predict_batch. Unknown OCR readiness is reported as
unloaded until a successful load; failed calls invalidate readiness.

## Non-goals

No accounts, Docker socket access, automatic container installation, training,
DVC writes, cloud sync, public hosting, or multi-user scheduling. No promise
that NVIDIA images work on Apple GPU. Remote processing is visibly identified.

## Verification

Use temporary stores and deterministic HTTP transports for API integration
tests; no fake inference in production. Test upload, persistence, invalid boxes,
manual corrections, stale text, malformed model responses, service failure,
job progress, exports and deletion. Build/typecheck the frontend and exercise
desktop/mobile views in a browser. Real-model verification requires Docker
and appropriate weights; report it explicitly when unavailable.