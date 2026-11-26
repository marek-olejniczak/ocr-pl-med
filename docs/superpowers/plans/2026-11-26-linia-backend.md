# Linia — backend: plan implementacji

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Nowy, czytelny backend Linii w `ocr-app/linia/backend/` z wszystkimi funkcjami obecnego `app/`, gotowy pod nowy frontend.

**Architecture:** FastAPI w warstwach `api → services → db / models / imaging`, kolejka zadań w procesie (`jobs`). SQLite przez `sqlite3` z jawnym SQL i znormalizowanymi tabelami; obrazy stron jako pliki. Serwisy modeli to zewnętrzne kontenery HTTP z niezmienionym kontraktem.

**Tech Stack:** Python 3.9+ (lokalnie `.venv` 3.9.6, Docker 3.11), FastAPI, Pydantic v2, httpx, Pillow, PyMuPDF, OpenCV (przez `preprocessing.py`), PyYAML, pytest.

**Spec:** `docs/superpowers/specs/2026-11-26-linia-rewrite-design.md` (kroki 1–6 z „Kolejność prac”). Frontend, Docker, przeniesienie `detection_service.py` i przełączenie to osobny plan.

## Global Constraints

- Kod musi działać na Pythonie 3.9: `from __future__ import annotations` w każdym module, `Optional[...]`/`List[...]` w modelach Pydantic, bez `match`.
- Nie modyfikować niczego w `ocr-app/app/` ani `ocr-app/benchmark/`; stara aplikacja ma działać dalej.
- Kontrakt serwisów modeli bez zmian: detektor `/health`, `/ready`, `/load`, `/detect` → `{"lines":[{"bbox":[x,y,w,h],"score":float}]}`; OCR `/health`, `/load`, `/predict_batch` → `{"texts":[...]}`; `/load` dostaje `{"options": profile.options}`.
- Limity importu: plik ≤ 25 MB (413), ≤ 100 stron, ≤ 30 000 000 px na stronę, ≤ 100 000 000 px na dokument, bok ≥ 16 px; PDF renderowany w 200 DPI, zaszyfrowany/pusty PDF odrzucany.
- Strona PDF z warstwą tekstu nie jest prostowana; pozostałe strony przechodzą `geometric` (prostowanie). `photometric` tylko na wejściu detektora z `photometric: true`.
- Wycinki linii z marginesem 4 px; OCR w paczkach ≤ 16 wycinków i ≤ 8 000 000 px.
- Kolejka: jeden wątek roboczy, maks. 8 aktywnych zadań; historia: maks. 60 migawek na stronę; maks. 2000 linii na stronę, tekst linii ≤ 10 000 znaków.
- Zmienne środowiskowe z tymi samymi nazwami co dziś: `OCR_DATA_DIR`, `OCR_MODELS_CONFIG`, `OCR_SERVICE_HOST`, `OCR_ALLOWED_ORIGINS`, `OCR_ALLOWED_HOSTS`, `OCR_LOCAL_MODEL_HOSTS`, plus nowa `OCR_COMPOSE_PATH`.
- Bezpieczeństwo: TrustedHost (domyślnie `127.0.0.1,localhost,[::1],testserver`), blokada zapisów z obcego `Origin` (403), nie logować treści dokumentów ani tekstów.
- Komunikaty błędów dla użytkownika po polsku (z polskimi znakami).
- Po każdym zadaniu: przerwa na przegląd autora (wyjaśnienie + kod), następne zadanie dopiero po akceptacji.
- Testy uruchamiane z `ocr-app/`: `.venv/bin/python -m pytest linia/backend/tests -q`. W testach serwisy modeli podstawiane przez `httpx.MockTransport`; żadnych atrap w kodzie produkcyjnym.

## Review Focus

- Użytkownik edytuje stronę, gdy zadanie na niej czeka w kolejce → zadanie kończy się błędem „Strona zmieniła się…”, ręczne zmiany zostają nietknięte (test w Task 5).
- Serwis modelu zwraca złą liczbę tekstów, śmieciowy JSON albo leży → zadanie `error` z ogólnym komunikatem, strona bez zmian, status modelu `error` (Task 4 i 5).
- Restart aplikacji w trakcie zadania → zadanie oznaczone jako przerwane, nie wisi wiecznie jako `running` (Task 5).
- Usunięcie dokumentu, na którym czeka zadanie → zadanie kończy się bez wyjątku w wątku, pliki usunięte (Task 5).
- Polskie znaki w nazwie pliku i tekstach → poprawny import, zapis i eksport UTF-8 (Task 2 i 7).

---

## Struktura plików

```
ocr-app/linia/
  __init__.py
  models.yaml                 kopia app/models.yaml (lokalne porty)
  models.docker.yaml          kopia app/models.docker.yaml
  data/                       (gitignore) baza + obrazy
  backend/
    __init__.py
    settings.py               Settings z env
    errors.py                 NotFound, Conflict, Invalid, QueueFull
    db/schema.sql             tabele
    db/database.py            Database: połączenie, blokada, transakcje
    db/repository.py          zapytania: dokumenty, strony, linie, migawki, zadania
    imaging/preprocess.py     geometric, photometric
    imaging/pdf.py            render stron, warstwa tekstu, checkboxy
    imaging/crops.py          crop_line, crop_batches
    models/catalog.py         load_catalog, discover_compose_services
    models/validation.py      validate_bbox, validate_score
    models/client.py          ModelClient: status, load, detect, recognize
    services/lines.py         new_line, sort_reading_order
    services/documents.py     import_document
    services/editing.py       apply_page_edit, restore_page
    services/processing.py    plan_job, process_page
    services/export.py        plain_text, layout_text, json_export
    jobs/runner.py            JobRunner
    api/app.py                create_app, middleware, mapowanie błędów
    api/schemas.py            modele Pydantic wejścia
    api/routes.py             wszystkie endpointy
    tests/conftest.py, tests/test_*.py
```

## Kształt danych w API (JSON)

```
Line     {id, bbox:[x,y,w,h], text, original_text, score|null, source, ocr_model|null, corrected, stale}
         source ∈ manual | auto | pdf | pdf-checkbox
Page     {id, number, width, height, revision, has_pdf_text: bool|null, lines:[Line]}
         has_pdf_text = null dla obrazów (nie-PDF)
Document {id, name, created_at, pages:[Page]}
Summary  {id, name, created_at, page_count}
Job      {id, document_id, action, status, stage, completed, total, page_number|null, error|null}
         status ∈ queued | running | done | error
         stage ∈ queued | preparing | reading_pdf | detecting | recognizing | done
Model    {id, name, kind, url, status, message, remote}
         status ∈ offline | unloaded | loading | ready | error
```

Wewnętrznie repozytorium i serwisy operują na tych samych słownikach.

---

### Task 1: Szkielet, ustawienia, baza i repozytorium

**Files:**
- Create: `linia/__init__.py`, `linia/backend/__init__.py`, `linia/backend/settings.py`, `linia/backend/errors.py`, `linia/backend/db/__init__.py`, `linia/backend/db/schema.sql`, `linia/backend/db/database.py`, `linia/backend/db/repository.py`, `linia/backend/services/__init__.py`, `linia/backend/services/lines.py`, `linia/backend/tests/__init__.py`, `linia/backend/tests/conftest.py`
- Modify: `ocr-app/.gitignore` (dodać `linia/data/`)
- Test: `linia/backend/tests/test_repository.py`

**Interfaces:**
- Produces:
  - `Settings` (dataclass, frozen): `data_dir: Path`, `models_config: Path`, `compose_path: Path`, `service_host: str`, `allowed_origins: list[str]`, `allowed_hosts: list[str]`, `local_model_hosts: set[str]`; `Settings.from_env() -> Settings`. Domyślne: `data_dir=linia/data`, `models_config=linia/models.yaml`, `compose_path=ocr-app/benchmark/docker-compose.yml`, `service_host="127.0.0.1"`, origins jak w `app/api.py`, `local_model_hosts={"localhost","127.0.0.1","::1","host.docker.internal"} ∪ OCR_LOCAL_MODEL_HOSTS`.
  - `errors.py`: `class LiniaError(Exception)`; podklasy `NotFound`, `Conflict`, `Invalid`, `QueueFull`.
  - `Database(path: Path)`: `transaction()` — context manager trzymający `threading.RLock` i transakcję, zwraca `sqlite3.Connection` (`row_factory=sqlite3.Row`, `PRAGMA foreign_keys=ON`); `close()`. Przy otwarciu wykonuje `schema.sql` (`CREATE TABLE IF NOT EXISTS`).
  - `repository.py` (funkcje przyjmujące `conn` jako pierwszy argument):
    - `insert_document(conn, document: dict) -> None` (z jego `pages`, bez linii)
    - `list_documents(conn) -> list[dict]` (Summary, najnowsze pierwsze)
    - `get_document(conn, document_id) -> dict` (Document z liniami; `NotFound`)
    - `get_page(conn, document_id, page_id) -> dict` (Page z liniami; `NotFound`)
    - `delete_document(conn, document_id) -> None` (`NotFound`; kaskada w SQL)
    - `replace_page_lines(conn, document_id, page_id, expected_revision: int, lines: list[dict]) -> dict` — `Conflict("Strona zmieniła się w trakcie operacji. Odśwież dokument i ponów.")` gdy rewizja inna; zastępuje linie (kolejność = `position`), podnosi `revision`, zapisuje migawkę nowego stanu, usuwa migawki starsze niż `revision - 60`; zwraca Page.
    - `get_snapshot(conn, page_id, revision) -> list[dict]` (`NotFound`)
    - `insert_job / get_job / update_job(conn, job_id, **fields) / list_jobs(conn, document_id) / interrupt_unfinished_jobs(conn) -> int`
  - `services/lines.py`: `new_line(bbox, text="", score=None, source="manual") -> dict` (manual: `original_text=""`, `corrected=bool(text)`; nowe `id` = `uuid4().hex`, `stale=False`, `ocr_model=None`); `sort_reading_order(lines) -> list[dict]` (klucz: środek pionowy `y + h/2`, potem `x`).

- [ ] **Step 1: Gałąź robocza**

Run: `git switch -c linia-rewrite` (od `linia-legacy`). Expected: `Switched to a new branch 'linia-rewrite'`.

- [ ] **Step 2: Schemat**

`schema.sql`: tabele
`documents(id TEXT PK, name TEXT NOT NULL, created_at TEXT NOT NULL)`;
`pages(id TEXT PK, document_id TEXT NOT NULL REFERENCES documents ON DELETE CASCADE, number INTEGER NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL, revision INTEGER NOT NULL DEFAULT 0, has_pdf_text INTEGER NULL, UNIQUE(document_id, number))`;
`lines(id TEXT PK, page_id TEXT NOT NULL REFERENCES pages ON DELETE CASCADE, position INTEGER NOT NULL, x REAL, y REAL, w REAL, h REAL NOT NULL, text TEXT NOT NULL, original_text TEXT NOT NULL, score REAL NULL, source TEXT NOT NULL CHECK (source IN ('manual','auto','pdf','pdf-checkbox')), ocr_model TEXT NULL, corrected INTEGER NOT NULL, stale INTEGER NOT NULL)` (wszystkie x/y/w/h NOT NULL);
`page_snapshots(page_id TEXT NOT NULL REFERENCES pages ON DELETE CASCADE, revision INTEGER NOT NULL, lines_json TEXT NOT NULL, PRIMARY KEY(page_id, revision))`;
`jobs(id TEXT PK, document_id TEXT NOT NULL, action TEXT NOT NULL, status TEXT NOT NULL, stage TEXT NOT NULL, completed INTEGER NOT NULL, total INTEGER NOT NULL, page_number INTEGER NULL, error TEXT NULL, created_at TEXT NOT NULL)` — bez klucza obcego, żeby usunięcie dokumentu nie kasowało stanu działającego zadania.
`insert_document` zapisuje migawkę rewizji 0 (pusta lista) dla każdej strony.

- [ ] **Step 3: Testy (failing)** w `test_repository.py`, z fiksturą `db` (`Database(tmp_path / "t.sqlite3")`) i pomocnikiem `make_document(pages=2)` w `conftest.py`:
  - `test_document_roundtrip`: insert → `get_document` zwraca te same strony, `lines == []`, `revision == 0`; `list_documents()[0]["page_count"] == 2`.
  - `test_missing_document_raises_not_found`: `get_document(conn, "x")` → `NotFound`.
  - `test_replace_lines_bumps_revision_and_keeps_order`: zapis 2 linii z rewizją 0 → `revision == 1`, linie w tej samej kolejności, wszystkie pola (`bbox` jako lista float, `corrected` jako bool) zachowane.
  - `test_replace_lines_with_stale_revision_conflicts`: drugi zapis z `expected_revision=0` → `Conflict`, linie z pierwszego zapisu nietknięte.
  - `test_snapshots_capped_at_60`: 65 zapisów → `get_snapshot(page, 5)` → `NotFound`, `get_snapshot(page, 65)` == ostatnie linie.
  - `test_delete_cascades`: po `delete_document` tabele `pages`, `lines`, `page_snapshots` puste dla tego dokumentu.
  - `test_interrupt_unfinished_jobs`: joby `queued` i `running` → `status="error"`, `error="Przetwarzanie przerwane przez restart aplikacji."`; `done` bez zmian.

- [ ] **Step 4:** Run `.venv/bin/python -m pytest linia/backend/tests/test_repository.py -q` → FAIL (brak modułów).
- [ ] **Step 5:** Zaimplementować `settings.py`, `errors.py`, `database.py`, `repository.py`, `services/lines.py`.
- [ ] **Step 6:** Run ten sam test → PASS.
- [ ] **Step 7:** Commit: `git add linia .gitignore && git commit -m "linia: database schema and repository"`.
- [ ] **Step 8: Przegląd z autorem** — wyjaśnienie: schemat i relacje, dlaczego bez ORM, transakcje i blokada, rewizje i migawki, dlaczego `jobs` bez klucza obcego.

---

### Task 2: Import obrazów i API dokumentów

**Files:**
- Create: `linia/backend/imaging/__init__.py`, `linia/backend/imaging/preprocess.py`, `linia/backend/services/documents.py`, `linia/backend/api/__init__.py`, `linia/backend/api/app.py`, `linia/backend/api/schemas.py`, `linia/backend/api/routes.py`
- Test: `linia/backend/tests/test_documents_api.py`

**Interfaces:**
- Consumes: Task 1 (`Database`, `repository`, `Settings`, `errors`).
- Produces:
  - `preprocess.geometric(image: Image) -> Image`, `preprocess.photometric(image: Image) -> Image` — przeniesione 1:1 z `app/preprocess.py` (import `DocumentPreprocessor` z `ocr-app/preprocessing.py` przez dopisanie katalogu `ocr-app` do `sys.path`, z komentarzem; `PHOTOMETRIC_CONFIG = {"deskew": False, "border_px": 0, "alpha_crop": False}`; kontrola rozmiaru w `photometric`).
  - `documents.import_document(db, data_dir: Path, filename: str, content: bytes) -> dict` — w tym zadaniu tylko obrazy; tworzy `data_dir/<doc_id>/<page_id>.png` i `original`; przy błędzie usuwa katalog. Nazwa dokumentu = `Path(filename).name`.
  - `documents.page_image_path(data_dir, document_id, page_id) -> Path`.
  - `create_app(settings: Settings | None = None, catalog: list[dict] | None = None, transport: httpx.BaseTransport | None = None) -> FastAPI` — `app.state.db`, `app.state.settings`; lifespan zamyka zasoby; uruchamiane `uvicorn linia.backend.api.app:create_app --factory --port 8787`.
  - Mapowanie błędów: `NotFound`→404, `Conflict`→409, `Invalid`→422, `QueueFull`→429, nieczytelny obraz/PDF→422 „Nie można odczytać obrazu lub PDF.”, za duży plik→413 „Maksymalny rozmiar pliku to 25 MB.”, obcy Origin przy metodzie zapisu→403 „Zapis z obcej strony jest zablokowany.”
  - Endpointy: `GET /api/health`, `GET /api/documents`, `POST /api/documents` (multipart `file`, 201, zwraca Document), `GET /api/documents/{id}`, `DELETE /api/documents/{id}` (204, usuwa też katalog), `GET /api/documents/{id}/pages/{pid}/image` (image/png).

- [ ] **Step 1: Testy (failing)** z fiksturą `client` (`TestClient(create_app(Settings(data_dir=tmp_path, ...), catalog=[], transport=MockTransport(...)))`):
  - `test_upload_png_creates_one_page`: PNG 200×300 → 201, `pages[0]` ma `number=1`, `width=200`, `height=300`, `has_pdf_text is None`, `lines == []`; `GET` obrazu → 200 `image/png`.
  - `test_documents_persist_across_app_instances`: upload, nowa instancja `create_app` na tym samym `data_dir` → dokument na liście.
  - `test_polish_filename_kept`: nazwa `"Notatki – żółć.png"` → `name == "Notatki – żółć.png"`.
  - `test_rejects_oversize_file`: 25 MB + 1 bajt → 413.
  - `test_rejects_unreadable_file`: `b"not an image"` jako `.png` → 422, katalog danych bez nowych podkatalogów.
  - `test_rejects_tiny_image`: 10×10 → 422.
  - `test_delete_document`: DELETE → 204, potem GET → 404, katalog dokumentu usunięty.
  - `test_cross_origin_write_blocked`: POST z `Origin: http://evil.example` → 403.
  - `test_untrusted_host_rejected`: `Host: evil.example` → 400.
- [ ] **Step 2:** Run `.venv/bin/python -m pytest linia/backend/tests/test_documents_api.py -q` → FAIL.
- [ ] **Step 3:** Zaimplementować `preprocess.py`, `services/documents.py` (limity z Global Constraints; obraz po `geometric`), `api/*`. Ciężkie importy (`fitz`, `cv2`) lokalnie w funkcjach.
- [ ] **Step 4:** Run → PASS. Run też `.venv/bin/python -m pytest linia/backend/tests -q` → PASS.
- [ ] **Step 5:** Commit: `git add linia && git commit -m "linia: image import and documents API"`.
- [ ] **Step 6: Przegląd z autorem** — przepływ żądania przez warstwy, walidacja i limity, mapowanie wyjątków na HTTP, middleware bezpieczeństwa.

---

### Task 3: Import PDF (render, warstwa tekstu, checkboxy)

**Files:**
- Create: `linia/backend/imaging/pdf.py`
- Modify: `linia/backend/services/documents.py`
- Test: `linia/backend/tests/test_pdf_import.py`

**Interfaces:**
- Consumes: `new_line` (Task 1), `import_document` (Task 2).
- Produces:
  - `pdf.PDF_DPI = 200`
  - `pdf.render_pages(content: bytes) -> Iterator[tuple[Image, fitz.Page]]` — `Invalid("PDF jest zaszyfrowany, pusty lub ma ponad 100 stron.")`, `Invalid("Strona PDF jest zbyt duża.")` gdy strona po renderze > 30 Mpx.
  - `pdf.extract_page_items(page, width: int, height: int) -> tuple[bool, list[dict]]` — przeniesione 1:1 z `app/pdf_text.py` (linie tekstu jako `source="pdf"`, `original_text=text`, `corrected=False`; `has_text` = jakikolwiek znak alfanumeryczny, inaczej lista tekstów czyszczona; checkboxy `"[x]"`/`"[ ]"` jako `source="pdf-checkbox"` zawsze dodawane).
  - `import_document` dla `.pdf`: `has_pdf_text` zapisane na stronie; elementy PDF zapisane jako `data_dir/<doc>/<page>.pdf-items.json`; strona z elementami nie jest prostowana.
  - `documents.load_pdf_items(data_dir, document_id, page_id) -> list[dict]` (pusta lista, gdy pliku brak).

- [ ] **Step 1: Testy (failing)**, PDF budowany w teście przez `fitz` (`page.insert_text`, widget checkbox):
  - `test_pdf_with_text_layer`: 2-stronicowy PDF z tekstem „Zażółć gęślą jaźń” → 2 strony, `has_pdf_text is True`, `lines == []` (tekst PDF czeka na akcję „auto”), `load_pdf_items` zawiera linię z tym tekstem, bbox w pikselach 200 DPI w granicach strony.
  - `test_scanned_pdf_has_no_text`: PDF z samym obrazem → `has_pdf_text is False`.
  - `test_checkbox_extracted`: zaznaczony checkbox → element `"[x]"` `source="pdf-checkbox"`.
  - `test_encrypted_pdf_rejected`: PDF zaszyfrowany → 422 z komunikatem o zaszyfrowaniu.
- [ ] **Step 2:** Run `.venv/bin/python -m pytest linia/backend/tests/test_pdf_import.py -q` → FAIL.
- [ ] **Step 3:** Zaimplementować `imaging/pdf.py`, rozszerzyć `import_document`.
- [ ] **Step 4:** Run → PASS; cały katalog testów → PASS.
- [ ] **Step 5:** Commit `"linia: PDF import with text layer and checkboxes"`.
- [ ] **Step 6: Przegląd z autorem** — współrzędne PDF → piksele, dlaczego bez prostowania, flagi PyMuPDF, checkboxy.

---

### Task 4: Katalog modeli i klient HTTP

**Files:**
- Create: `linia/models.yaml`, `linia/models.docker.yaml` (kopie z `app/`), `linia/backend/models/__init__.py`, `linia/backend/models/catalog.py`, `linia/backend/models/validation.py`, `linia/backend/models/client.py`, `linia/backend/imaging/crops.py`
- Modify: `linia/backend/api/app.py`, `linia/backend/api/routes.py`
- Test: `linia/backend/tests/test_models.py`

**Interfaces:**
- Consumes: `Settings`, `photometric`.
- Produces:
  - `catalog.load_catalog(settings) -> list[dict]` — profile z YAML; przy `service_host != "127.0.0.1"` podmiana hosta localhost w URL; dopisanie OCR z `discover_compose_services(settings.compose_path)` (`{nazwa: "http://<host>:<pierwszy port hosta>"}`) o id niewystępującym w YAML, `name = id`, `options = {}`.
  - `catalog.validate_catalog(profiles) -> None` — `Invalid` dla powtórzonych id oraz dla dwóch profili OCR o tym samym endpoincie z różnymi `options`.
  - `validation.validate_bbox(bbox, width, height) -> list[float]` — przeniesione 1:1 (`Invalid` z obecnymi komunikatami); `validation.validate_score(score) -> Optional[float]` (None albo skończona liczba w [0, 1]).
  - `crops.CROP_PADDING = 4`; `crops.crop_line(image, bbox) -> Image`; `crops.crop_batches(image, lines, max_count=16, max_pixels=8_000_000) -> Iterator[list[Image]]`.
  - `ModelClient(catalog, transport=None, local_hosts: set[str])`:
    `profile(model_id, kind) -> dict` (`Invalid("Wybierz prawidłowy model detekcji / OCR.")`);
    `status(profile) -> dict` (Model JSON; `/health` timeout 1 s; detektor: `/ready` → `ready`/`unloaded`; OCR: stan pamiętany po udanym `load`, domyślnie `unloaded`; brak odpowiedzi → `offline` i reset stanu; `remote` = host spoza `local_hosts`);
    `statuses() -> list[dict]` (równolegle, ThreadPoolExecutor 8);
    `load(model_id) -> dict` (POST `/load`, stany `loading`→`ready`/`error`; ponowny load gotowego = no-op);
    `detect(model_id, image) -> list[dict]` (`[{"bbox","score"}]`, posortowane po środku pionowym; ≤ 2000 linii; walidacja bbox/score; `photometric` gdy profil tak mówi);
    `recognize(model_id, crops: list[Image]) -> list[str]` (paczki po 16; liczba i typ tekstów sprawdzane: `Invalid("OCR zwrócił inną liczbę tekstów niż wysłanych linii.")`);
    każdy wyjątek w `detect`/`recognize`/`load` ustawia stan `error` i jest przekazywany dalej; `close()`.
    Klient httpx: `timeout=300`, `trust_env=False`.
  - Endpointy: `GET /api/models` → `[Model]`; `POST /api/models/{model_id}/load` → Model (502 „Nie udało się załadować modelu.” przy błędzie serwisu).

- [ ] **Step 1: Testy (failing)** z `MockTransport`:
  - `test_compose_services_discovered`: tymczasowy compose z `surya` (`"8008:8000"`) → profil `{"id":"surya","kind":"ocr","url":"http://127.0.0.1:8008"}`.
  - `test_conflicting_ocr_profiles_rejected`: dwa profile OCR, ten sam URL, różne `options` → `Invalid`.
  - `test_status_offline_when_service_down`: transport rzuca `httpx.ConnectError` → `status == "offline"`.
  - `test_detector_ready_from_ready_endpoint`: `/ready` → `{"ready": true}` → `ready`.
  - `test_remote_flag`: URL `http://10.0.0.5:8008` → `remote is True`; `127.0.0.1` → `False`.
  - `test_load_endpoint_marks_ocr_ready`: POST `/api/models/surya/load` → `status == "ready"`; transport otrzymał `{"options": {...}}`.
  - `test_recognize_rejects_wrong_count`: `/predict_batch` zwraca 1 tekst na 2 wycinki → `Invalid`, status `error`.
  - `test_recognize_batches_by_16`: 20 wycinków → 2 żądania (16 + 4).
  - `test_detect_rejects_box_outside_page`: bbox poza obrazem → `Invalid`.
  - `test_crop_batches_respects_pixel_budget`: linie 3000×1000 → paczki po 2 (trzecia linia przekroczyłaby 8 Mpx).
- [ ] **Step 2:** Run `.venv/bin/python -m pytest linia/backend/tests/test_models.py -q` → FAIL.
- [ ] **Step 3:** Zaimplementować moduły; `create_app` tworzy `ModelClient` z `catalog or load_catalog(settings)`.
- [ ] **Step 4:** Run → PASS; całość → PASS.
- [ ] **Step 5:** Commit `"linia: model catalog and HTTP client"`.
- [ ] **Step 6: Przegląd z autorem** — kontrakt serwisów, cykl stanów modelu, dlaczego „health ≠ gotowość”, walidacja odpowiedzi, batchowanie.

---

### Task 5: Zadania — detekcja, OCR, oba etapy, auto

**Files:**
- Create: `linia/backend/services/processing.py`, `linia/backend/jobs/__init__.py`, `linia/backend/jobs/runner.py`
- Modify: `linia/backend/api/app.py`, `linia/backend/api/schemas.py`, `linia/backend/api/routes.py`
- Test: `linia/backend/tests/test_jobs.py`

**Interfaces:**
- Consumes: repository (Task 1), `load_pdf_items` (Task 3), `ModelClient`, `crop_batches` (Task 4), `new_line`, `sort_reading_order`.
- Produces:
  - `schemas.JobRequest`: `action: Literal["detect","recognize","pipeline","auto"]`, `detector_id: Optional[str]`, `ocr_id: Optional[str]`, `page_ids: List[str] = []`, `line_ids: List[str] = []`, `overwrite_corrected: bool = False`, `replace_existing: bool = False`.
  - `processing.page_action(action, page) -> str` — `auto` → `"pdf"` gdy `has_pdf_text`, inaczej `"pipeline"`.
  - `processing.plan_job(document: dict, request: dict, models: ModelClient) -> dict` — zwraca `{"page_ids": [...], "revisions": {page_id: rev}, **request}`; walidacja w tej kolejności: nieznana strona → `Invalid("Wybrana strona nie istnieje.")`; potrzebny detektor → `models.profile(detector_id, "detector")`; akcja ≠ `recognize`, brak `replace_existing` i strony mają linie → `Conflict("Przetwarzanie zastąpi istniejące ramki i tekst. Potwierdź operację.")`; potrzebny OCR → `models.profile(ocr_id, "ocr")`; `auto` z `line_ids` → `Invalid("Automatyczne przetwarzanie działa na całych stronach.")`; nieznana linia → `Invalid("Wybrana linia nie istnieje.")`.
  - `processing.process_page(page, image_path, pdf_items, plan, models, on_stage: Callable[[str], None]) -> list[dict]` — logika z `app/runtime.py`: `pdf` → posortowane elementy PDF; `detect`/`pipeline` → nowe linie `source="auto"` ze `score`; `recognize`/`pipeline` → OCR linii wybranych (`line_ids` lub wszystkie) z pominięciem `corrected`, chyba że `overwrite_corrected`; rozpoznana linia: `text=original_text=wynik`, `corrected=False`, `stale=False`, `ocr_model=ocr_id`; dla `auto` elementy PDF (np. checkboxy na skanie) dołączane i całość sortowana.
  - `JobRunner(db, data_dir, models)`: `submit(document_id, plan) -> dict` (`QueueFull("Kolejka jest pełna. Poczekaj na zakończenie zadania.")` przy 8 aktywnych); `run(job_id, plan) -> None` (wykonywane w wątku; publiczne dla testów); `close()`. Przy starcie aplikacji `interrupt_unfinished_jobs`. Rewizja strony różna od zapamiętanej → zadanie `error` „Strona zmieniła się od zlecenia zadania. Ponów przetwarzanie.” Brak dokumentu → zadanie `error` „Dokument został usunięty.” (bez wyjątku z wątku; `update_job` na istniejącym rekordzie). Błędy `LiniaError` → ich komunikat; inne → log (`job_id`, `stage`, typ wyjątku, bez treści) i „Operacja nie powiodła się. Sprawdź dostępność i konfigurację modelu.”
  - Endpointy: `POST /api/documents/{id}/jobs` (202, Job), `GET /api/jobs/{job_id}`, `GET /api/documents/{id}/jobs` (ostatnie 20, najnowsze pierwsze).

- [ ] **Step 1: Testy (failing)**; fikstura z `MockTransport` (detektor zwraca 2 ramki, OCR zwraca `"linia 1"`, `"linia 2"`) i pomocnikiem `wait_for_job(client, job_id)` (odpytywanie do `done`/`error`, timeout 10 s):
  - `test_pipeline_detects_and_recognizes`: obraz → job `pipeline` → `done`, `completed == total == 1`; strona ma 2 linie `source="auto"`, teksty jak z OCR, `score` z detektora, `revision == 1`.
  - `test_detect_on_page_with_lines_requires_confirmation`: drugi `detect` bez `replace_existing` → 409; z `replace_existing=True` → 202.
  - `test_recognize_skips_corrected_lines`: linia poprawiona ręcznie (zapis przez repozytorium) → `recognize` jej nie zmienia; z `overwrite_corrected=True` zmienia.
  - `test_recognize_selected_lines_only`: `line_ids=[id1]` → zmienia się tylko `id1`.
  - `test_auto_uses_pdf_text`: PDF z warstwą tekstu → `auto` bez wywołania `/detect` ani `/predict_batch`; linie `source="pdf"`.
  - `test_auto_with_line_ids_rejected` → 422.
  - `test_unknown_model_rejected` → 422.
  - `test_page_edited_after_submit_fails_job` (Review Focus): `plan_job` → ręczny zapis strony → `runner.run(...)` → job `error` z komunikatem o zmianie strony; linie z ręcznego zapisu bez zmian.
  - `test_ocr_wrong_count_fails_job_and_keeps_page` (Review Focus): OCR zwraca 1 tekst → job `error`, `revision` strony bez zmian.
  - `test_restart_marks_running_job_interrupted` (Review Focus): job zapisany jako `running`, nowa instancja aplikacji → `status == "error"`.
  - `test_deleted_document_job_ends_cleanly` (Review Focus): `plan_job`, `delete_document`, `runner.run(...)` → brak wyjątku, job `error` „Dokument został usunięty.”
  - `test_queue_full`: 8 zadań w kolejce (wątek zablokowany `threading.Event` w transporcie) → dziewiąte 429.
- [ ] **Step 2:** Run `.venv/bin/python -m pytest linia/backend/tests/test_jobs.py -q` → FAIL.
- [ ] **Step 3:** Zaimplementować `processing.py`, `runner.py`, endpointy.
- [ ] **Step 4:** Run → PASS; całość → PASS.
- [ ] **Step 5:** Commit `"linia: processing jobs"`.
- [ ] **Step 6: Przegląd z autorem** — kolejka w procesie i dlaczego wystarczy, cykl życia zadania, ochrona poprawek, rewizje jako zabezpieczenie przed wyścigiem, akcja auto.

---

### Task 6: Edycja linii, cofnij/ponów, konflikty

**Files:**
- Create: `linia/backend/services/editing.py`
- Modify: `linia/backend/api/schemas.py`, `linia/backend/api/routes.py`
- Test: `linia/backend/tests/test_editing.py`

**Interfaces:**
- Consumes: `replace_page_lines`, `get_snapshot`, `get_page` (Task 1), `validate_bbox` (Task 4), `new_line`, `sort_reading_order`.
- Produces:
  - `schemas.LineEdit`: `id: Optional[str]`, `bbox: List[float]`, `text: str` (`max_length=10000`); `schemas.PageEdit`: `revision: int (ge=0)`, `lines: List[LineEdit]` (`max_length=2000`); `schemas.RestoreRequest`: `revision: int`, `target_revision: int`.
  - `editing.apply_page_edit(page: dict, edits: list[dict]) -> list[dict]` — czysta funkcja: znana linia → nowy `bbox`, `text`; `corrected = text != original_text`; `stale = stale or (bbox się zmienił and text != "")`; nowa linia → `new_line(bbox, text)`; nieznane lub powtórzone `id` → `Invalid("Nieznana lub powtórzona linia.")`; linie pominięte w `edits` są usuwane; wynik `sort_reading_order`.
  - `editing.save_page_edit(db, document_id, page_id, revision, edits) -> dict` (Page).
  - `editing.restore_page(db, document_id, page_id, revision, target_revision) -> dict` — linie z migawki `target_revision` zapisane jako nowa rewizja (cofnięcie też da się cofnąć).
  - Endpointy: `PUT /api/documents/{id}/pages/{pid}/lines` (PageEdit → Page), `POST /api/documents/{id}/pages/{pid}/restore` (RestoreRequest → Page).

- [ ] **Step 1: Testy (failing):**
  - `test_edit_text_marks_corrected`: zmiana tekstu linii z OCR → `corrected is True`; przywrócenie oryginalnego tekstu → `False`.
  - `test_moving_box_with_text_marks_stale`: zmiana `bbox` linii z tekstem → `stale is True`; linia bez tekstu → `False`.
  - `test_add_and_delete_lines`: nowa linia bez `id` → `source="manual"`; pominięta linia znika.
  - `test_lines_sorted_by_reading_order`: linie podane od dołu → wynik od góry.
  - `test_invalid_bbox_rejected`: bbox poza stroną → 422, strona bez zmian.
  - `test_duplicate_line_id_rejected` → 422.
  - `test_stale_revision_conflict` → 409.
  - `test_undo_redo_via_restore`: rewizje 1 → 2 → restore do 1 tworzy rewizję 3 z liniami z 1 → restore do 2 przywraca stan 2.
  - `test_restore_missing_snapshot` → 404.
- [ ] **Step 2:** Run `.venv/bin/python -m pytest linia/backend/tests/test_editing.py -q` → FAIL.
- [ ] **Step 3:** Zaimplementować `editing.py` i endpointy.
- [ ] **Step 4:** Run → PASS; całość → PASS.
- [ ] **Step 5:** Commit `"linia: page editing and undo"`.
- [ ] **Step 6: Przegląd z autorem** — semantyka „poprawione”/„nieaktualne”, optymistyczna kontrola wersji (409), migawki jako historia cofania.

---

### Task 7: Eksport

**Files:**
- Create: `linia/backend/services/export.py`
- Modify: `linia/backend/api/routes.py`
- Test: `linia/backend/tests/test_export.py`

**Interfaces:**
- Consumes: `get_document`.
- Produces:
  - `export.plain_text(document) -> str` — strony rozdzielone pustą linią, linie po `\n`.
  - `export.layout_text(document) -> str`, `export.layout_page(page) -> str` — przeniesione 1:1 z `app/text_export.py` (strony rozdzielone `"\n\f\n"`, mapowanie checkboxów).
  - `export.json_export(document) -> str` — `json.dumps(document, ensure_ascii=False, indent=2)`.
  - `GET /api/documents/{id}/export?format=txt|layout|json` — `Content-Disposition: attachment` z nazwami `ocr-result.txt`, `ocr-result-layout.txt`, `ocr-result.json`; `text/plain; charset=utf-8` / `application/json`.

- [ ] **Step 1: Testy (failing):**
  - `test_plain_text_export`: 2 strony × 2 linie → `"a\nb\n\nc\nd"`.
  - `test_layout_keeps_columns`: dwie linie w tym samym wierszu, różne `x` → w jednym wierszu wyniku, druga przesunięta spacjami.
  - `test_layout_checkbox_mapping`: tekst `"☑ tak"` → `"[x] tak"`.
  - `test_json_export_polish_text` (Review Focus): tekst „żółć” zapisany bez `\u` i dekodowalny jako UTF-8.
  - `test_unknown_format` → 422.
- [ ] **Step 2:** Run `.venv/bin/python -m pytest linia/backend/tests/test_export.py -q` → FAIL.
- [ ] **Step 3:** Zaimplementować.
- [ ] **Step 4:** Run → PASS; całość → PASS.
- [ ] **Step 5:** Commit `"linia: export"`.
- [ ] **Step 6: Przegląd z autorem** — algorytm eksportu z układem (siatka znaków z mediany szerokości).

---

### Task 8: Weryfikacja z prawdziwymi modelami

**Files:**
- Create: `linia/README.md` (uruchomienie backendu, zmienne środowiskowe, endpointy)

- [ ] **Step 1:** Uruchomić backend: `.venv/bin/python -m uvicorn linia.backend.api.app:create_app --factory --port 8788` (8788, żeby nie kolidować ze starą aplikacją).
- [ ] **Step 2:** Jeśli dostępne są kontenery detektora YOLO (8101) i Surya OCR (8008): wgrać `ocr-pl-med/dataset/Noga_page13/Noga_page13.png` przez `curl`, uruchomić job `pipeline`, sprawdzić, że strona ma > 10 linii z niepustym tekstem; wgrać PDF z warstwą tekstu (`dagshub-v13-release/dataset_raw/Kości.pdf`, jeśli ma tekst) z `auto`. Jeśli kontenerów brak — zapisać to jawnie w raporcie do autora.
- [ ] **Step 3:** Commit README: `"linia: backend README"`.
- [ ] **Step 4: Przegląd z autorem** — demo działającego backendu, podsumowanie, przejście do planu frontendu.
