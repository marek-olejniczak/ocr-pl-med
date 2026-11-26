# Linia: Local OCR Workbench

React + FastAPI document editor, separate from the training-data labeling tool.
Import images/PDFs, choose detection and OCR independently, edit line boxes and
text, and export TXT/JSON or layout-aware TXT. Documents stay in local SQLite/file storage. Model
services are external HTTP processes, normally Docker containers.

Use **Przetwórz cały dokument** (or **Przetwórz tę stronę**) for automatic
processing. Linia uses the PDF's own text on pages with a usable text layer and
runs detection and OCR on the remaining pages. Progress shows the active page,
stage, and completed count; replacing existing results requires confirmation.
Use **Detekcja** and **OCR** separately to force recognition when a PDF text
layer covers only part of a page. Reimport PDFs saved by older versions to
enable text-layer extraction for them.

**TXT z układem** uses the saved, possibly corrected lines to approximate
columns, spacing and page breaks in a monospace viewer. Form checkboxes and
recognized checkbox symbols export as `[x]` or `[ ]`. It does not infer a
checkbox state from an image alone or reproduce PDF typography exactly.

## Local Development

From the repository root, using Python 3.11+ and Node 20+:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r app/requirements-web.txt
python -m uvicorn app.api:create_app --factory --host 127.0.0.1 --port 8787
```

In a second terminal:

```bash
cd app/frontend
npm ci
npm run dev -- --port 5173 --strictPort
```

Open http://127.0.0.1:5173. Without model services, import, manual editing,
local saving, undo/redo and export still work. No synthetic predictions are
substituted for unavailable models. Start a single API process, not multiple
Uvicorn workers. Files are stored in `app/data/` (gitignored); back up this
directory while the application is stopped.

## Docker (recommended)

One command starts the application, YOLO line detection and Surya OCR.
Requirements: Docker Desktop (macOS/Windows) or Docker Engine (Linux) and
about 8 GB of free disk space (images ~4.9 GB, Surya cache ~1.4 GB, build
cache). From the repository root:

```bash
mkdir -p models
cp /path/to/yolo_lines_best_iou_median.pt models/   # not in Git
docker compose -f app/compose.yaml up -d --build --wait
```

Open http://127.0.0.1:8787. The first Surya inference downloads its base
weights (1.34 GB) into the `surya-ocr-cache` volume. Later runs work offline.
Stop with `docker compose -f app/compose.yaml down`. Documents are kept in the
`linia-ocr_workbench-data` volume. Do not add `-v` unless you intend to
delete documents and cached models.

Reproducibility:
- Base images are pinned by digest; Python packages are pinned by
  `app/constraints/*.txt` (generated with `pip freeze` from verified images);
  npm uses `package-lock.json`.
- The YOLO container checks the checkpoint's SHA-256 before loading.
  A different file is reported as a model error. For another checkpoint, set
  `YOLO_WEIGHTS=/absolute/path.pt` and `YOLO_WEIGHTS_SHA256=<its hash>` (or
  empty to skip the check) in `app/.env`.
- Verified end-to-end on Apple Silicon (arm64, CPU). Linux/x86 and CUDA use
  the same pins, but have not been run on target hardware yet.

Optional services: `--profile tesseract` (Polish Tesseract, printed text only)
and `--profile surya-detection` (Surya line detection).
Ports, all bound to 127.0.0.1: app 8787, YOLO 8101, Surya detection 8102,
Surya OCR 8008, Tesseract 8007. Do not start a benchmark container on an
already occupied model port.

When using the native API and Vite frontend, start only the model services
to avoid a second API competing for port 8787:

```bash
docker compose -f app/compose.yaml up --build -d --no-deps detector-yolo ocr-surya
```

The OCR selector defaults to Surya. Refresh model status in the UI after
starting services. `Offline` means the selected service cannot be reached;
`Unloaded` means its server responds and the model will load on first
inference. Other catalog entries can remain offline.

Images default to CPU. They do not use Apple MPS from inside Docker; a page
takes seconds on CPU. For Linux with NVIDIA Container Toolkit:

```bash
docker compose -f app/compose.yaml -f app/compose.gpu.yaml up -d --build --wait
```

Weights, inference resolution and preprocessing must match the checkpoint.
The team's current YOLO profile uses `imgsz=512` with detector-only photometric
preprocessing. Set `DETECTOR_ARCH=rtdetr` for an RT-DETR checkpoint.

## Model Configuration and Safety

Native development reads `app/models.yaml`; Docker reads the mounted
`app/models.docker.yaml`. `OCR_MODELS_CONFIG` can point at another YAML file.
Existing OCR services are discovered from `benchmark/docker-compose.yml`.
Each explicit profile has `id`, `name`, `kind` (`detector` or `ocr`), `url`
and `options`. OCR uses the existing `/load` and `/predict_batch` contract.
Detectors expose `/health`, `/ready`, `/load`, `/detect`.

Different OCR checkpoints/LoRA adapters need separate service endpoints:
existing benchmark services keep their first loaded model. A profile pointing
to the same endpoint with different load options is rejected. Mount adapter
files read-only into the model container, and configure `lora_adapter_path`
inside that container, not a path on the host. The dedicated Surya service
reuses the existing 0.17.1 benchmark implementation; the separate local
labeling worker's `/recognize_batch` endpoint is not this API.

Liveness does not imply model readiness. OCR readiness means a successful
load/inference observed by this application; an external restart cannot be
identified reliably from the old OCR `/health` contract alone. The UI shows
offline/unloaded/loading/ready/error and refreshes after jobs.

You can configure remote model URLs. The UI flags them and asks before
sending images. There is no automatic cloud processing. Keep the application
loopback-bound; this is not authenticated public hosting. `OCR_ALLOWED_HOSTS`
and `OCR_ALLOWED_ORIGINS` are comma-separated allowlists; when changing the
development port, update the exact origin allowlist accordingly. Compose's
`OCR_LOCAL_MODEL_HOSTS` marks its internal service names as local.

PDFs are rendered at 200 DPI and deskewed once. Box coordinates refer to the
prepared page displayed in the editor. OCR crops use that page, not the
photometrically changed detector input. Reading order currently assumes a
single column. Limits: 25 MB per upload, 100 pages, 30 million pixels/page,
100 million pixels/document. Multi-frame TIFF imports its first frame.

Operations run on the selected page. Re-detection asks before replacing
boxes/text. Batch OCR skips manual corrections; explicitly re-running the
selected corrected line asks before overwriting it. Moving a recognized box
marks its text stale. Undo/redo restores complete line metadata, not just text.
Jobs use a single worker, up to 8 pending operations; conflicting page edits
abort result application. A restart marks interrupted jobs as failed.

## Verification

```bash
source .venv/bin/activate
python -m pytest -q
cd app/frontend
npm run build
npx playwright install chromium
# With the API and Vite servers running:
npm test
```

API tests use isolated temporary storage and controlled HTTP model responses.
Browser tests cover desktop/mobile real editing, export and delayed responses.
They generate and delete their own document fixtures; use a development
instance, not a live user's open workspace. Actual model quality and Docker
builds require separate verification with the target hardware and weights.

## Original Gradio Demo

Working demo of the full OCR pipeline for this project. You upload a document
(image or PDF), the app finds the text lines and sends each one to an OCR
model, and you get the recognized text back.

```
upload -> geometric prep -> photometric prep -> line detection
                    |                                  |
                    +-----------> crop lines <---------+
                                      |
                            per-line OCR -> text
```

## How it works

Preprocessing is split in two stages with different scopes.

The geometric stage (deskew) is global: each uploaded page (PDFs are
rasterized page by page) gets straightened first, and that straightened image
is the base for everything downstream. Skewed pages hurt both models at once,
the detector duplicates and splits lines and the OCR gets tilted crops. The
benchmark skips this stage because ground-truth boxes have to stay valid
there; the app has no such constraint.

The photometric stage (CLAHE, grid removal, ink separation) feeds the line
detector only. It matters because the detector was trained mostly on black
ink, so things like blue handwriting land far from the training distribution
without it. The detector runs on that image, but the line crops for OCR are
cut from the base image. The coordinates transfer 1:1 because this stage
touches only pixel values, never geometry. Crops go to the OCR service in
reading order and the texts come back joined into the final result.

Results show up in two tabs. "Select text" is the page with an invisible
text layer on top of it, positioned on the detected lines, so you can drag
over the image and copy the recognized text like in a searchable PDF. It is
plain SVG, the same trick pdf.js uses. "Detected boxes" is the classic view
with numbered boxes. The OCR model is picked from a dropdown that lists
every service from the OCR benchmark with a marker showing which ones are
actually running (there is a refresh button next to it).

The pipeline logic lives in `pipeline.py` and has no UI in it, gradio is just
a thin layer on top. If we ever want a nicer front (FastAPI + React), the
pipeline moves over unchanged.

## Running

```bash
# deps (once)
pip install -r requirements.txt

# an OCR service (from benchmark/)
docker compose up -d tesseract-pol

# the app (from app/)
python ui.py --weights ../best_iou_median.pt
```

Open http://localhost:7860, drop in a file, press Run. Test inputs: anything
from `line_benchmark/dataset/yolo_raw/images/val/` or `test/`, or any PDF.

Useful flags: `--conf` (detection threshold, default 0.25 like the benchmark),
`--device` (cpu / cuda / mps), `--no-geometric` (skip deskew),
`--no-photometric` (feed the detector the base image), `--port`. The collapsed
"Detector input" section in the UI shows the preprocessed pages, so when lines
are missing or split, open it, it usually explains why.

## Swapping models

Both models are placeholders until the benchmarks pick winners, and both are
swappable without touching the pipeline:

- Line detector: `--weights` takes any ultralytics checkpoint (YOLOv8, YOLO11,
  RT-DETR). If the line benchmark winner ends up being detectron2 or kraken,
  it gets a small HTTP wrapper in its existing container and a second adapter
  in `detectors.py`.
- OCR: every service in `benchmark/` exposes the same API, so switching the
  model is just the dropdown in the UI. The list comes straight from
  `benchmark/docker-compose.yml`, so new services show up on their own.
  Picking a service whose container is down gives an error with the exact
  `docker compose up` command to run. `--ocr-url` still exists for a service
  running outside the compose file (it shows up as "custom"). Ports for
  reference:

  | service | port | | service | port |
  |---|---|---|---|---|
  | easyocr | 8001 | | tesseract-pol | 8007 |
  | trocr | 8002 | | surya | 8008 |
  | paddleocr | 8003 | | got-ocr | 8009 |
  | parseq | 8004 | | qwen2_5_vl | 8010 |
  | calamari | 8005 | | kraken | 8011 |
  | rysocr | 8006 | | glm_4v | 8012 |

tesseract-pol is the current default because it is the lightest one, but it
can only read print, on handwriting it produces garbage. That is the model,
not the pipeline.
