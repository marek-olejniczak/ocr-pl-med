# Przewodnik po kodzie Linii

Ten plik jest po to, żebyś mógł przeczytać cały program w rozsądnej kolejności
i sprawdzić, czy go rozumiesz. Na końcu są pytania kontrolne.

## 1. Linia w jednym zdaniu

Wgrywasz skan albo PDF → aplikacja znajduje na stronie linie tekstu (detektor,
np. YOLO) → każdą linię wycina i odczytuje (OCR, np. Surya) → opcjonalnie
poprawia literówki (korektor Marka) → pokazuje tekst obok skanu, a Ty możesz go
poprawiać i eksportować.

## 2. Z czego się składa

```
przeglądarka (React)          backend (FastAPI, Python)            usługi modeli (osobne kontenery)
frontend/src/ ──── /api ───►  backend/api/routes.py                 detector-yolo   POST /detect
                               │                                    ocr-surya       POST /predict_batch
                               ├─ services/  (logika)               corrector       POST /correct
                               ├─ jobs/      (kolejka przetwarzania) ▲
                               ├─ models/    (klient HTTP) ──────────┘
                               ├─ imaging/   (PDF, prostowanie, wycinki)
                               └─ db/        (SQLite: baza + zdjęcia stron w data/)
```

Zasada: **backend nie ma w sobie żadnego modelu.** Modele to osobne serwery HTTP.
Backend tylko wysyła im obrazki (base64) i odbiera wyniki. Dzięki temu nowy
model = nowy kontener + jedna linijka w `models.yaml`.

## 3. Droga jednej strony przez program (czytaj w tej kolejności)

| krok | co się dzieje | plik |
|---|---|---|
| 1 | Klikasz „+” i wybierasz plik | `frontend/src/components/Sidebar.tsx` → `App.tsx: upload()` → `api.ts: uploadDocument()` |
| 2 | Backend przyjmuje plik | `backend/api/routes.py: upload_document()` |
| 3 | PDF → obrazki stron (200 DPI) + warstwa tekstowa; zdjęcie → jedna strona; każda strona jest prostowana | `services/documents.py: import_document()`, `imaging/pdf.py`, `imaging/preprocess.py: geometric` |
| 4 | Dokument i strony zapisują się w bazie | `db/repository.py`, `db/schema.sql` |
| 5 | Klikasz „Wykryj i rozpoznaj” | `components/ProcessButton.tsx` → `App.tsx: runJob()` → `processing.ts: startWithConfirmations()` |
| 6 | Backend sprawdza prośbę (czy model istnieje, czy nadpisze ramki → pyta o zgodę kodem 409) i wrzuca zadanie do kolejki | `routes.py: start_job()` → `services/processing.py: plan_job()` → `jobs/runner.py: submit()` |
| 7 | Wątek w tle bierze stronę po stronie | `jobs/runner.py: run()` → `_process()` |
| 8 | Detekcja: obraz → detektor → ramki `[x, y, szer, wys]`, ułożone w kolejności czytania | `processing.py: process_page()`, `models/client.py: detect()`, `services/lines.py: sort_reading_order()` |
| 9 | OCR: każda ramka wycinana (+4 px marginesu), wysyłana paczkami po 16 | `imaging/crops.py`, `client.py: recognize()` |
| 10 | Korekta (gdy włączona): cały tekst strony do korektora; gdy nie działa – zostaje tekst z OCR i notka | `processing.py: _recognize()`, `_correct()`, `client.py: correct_texts()` |
| 11 | Nowe linie zapisują się, o ile nikt w międzyczasie nie edytował strony | `repository.py: replace_page_lines()` |
| 12 | Przeglądarka co sekundę pyta o stan zadania i dociąga tekst strona po stronie | `frontend/src/useLatestJob.ts` |
| 13 | Tekst pojawia się w kolumnie, ramki na skanie | `components/TextColumn.tsx`, `LineText.tsx`, `ScanView.tsx`, `PageCanvas.tsx` |
| 14 | Poprawiasz linię → zapis → można cofnąć (⌘Z) | `usePageSaving.ts`, `history.ts`, `services/editing.py` |
| 15 | Eksport TXT / układ / JSON | `TextColumn.tsx` → `routes.py: export_document()` → `services/export.py` |

## 4. Cztery pomysły, bez których kod jest niezrozumiały

**a) Rewizja strony (`revision`).** Każda strona ma licznik zmian. Każdy zapis
mówi „zmieniam stronę, którą widziałem w rewizji 5”. Jeśli w bazie jest już 6,
backend odpowiada **409 Conflict** i nic nie nadpisuje. Tak samo zadanie OCR:
pamięta rewizję z chwili startu; jeśli w trakcie poprawiłeś stronę, zadanie ją
pomija – **Twoja poprawka wygrywa z modelem**.

**b) Migawki (snapshots) i cofanie.** Przy każdej zmianie backend zapisuje
kopię linii strony (do 60 wstecz, tabela `page_snapshots`). „Cofnij” to prośba
„przywróć rewizję 4” – a samo przywrócenie jest nową rewizją. Przeglądarka
pamięta tylko numery rewizji (`history.ts`).

**c) Kolejka zadań z jednym pracownikiem.** Model liczy stronę sekundy–minuty,
więc żądanie HTTP tylko *zleca* pracę i od razu wraca (202). Pracę robi jeden
wątek w tle (`ThreadPoolExecutor(max_workers=1)`), więc dwa zadania nigdy nie
biją się o jeden model. Stan zadania leży w bazie (tabela `jobs`).

**d) Błędy jako klasy.** `backend/errors.py`: `NotFound` → 404, `Invalid` → 422, `QueueFull` → 429,
`Conflict` → 409, `NeedsConfirmation` → 409 + pole `confirm`. Kod rzuca
wyjątek, a `api/app.py: domain_error()` zamienia go na odpowiedź z polskim
komunikatem. Frontend (`api.ts: ApiError`) pokazuje ten komunikat użytkownikowi.

## 5. Mapa plików

### Backend (`linia/backend/`)

| plik | za co odpowiada |
|---|---|
| `settings.py` | ustawienia ze zmiennych środowiskowych (`OCR_...`) |
| `errors.py` | rodzaje błędów (patrz 4d) |
| `api/app.py` | składa aplikację: baza, modele, kolejka, ochrona przed obcymi stronami, serwowanie frontendu |
| `api/routes.py` | wszystkie adresy `/api/...` – cienkie, wołają `services/` |
| `api/schemas.py` | kształt danych wejściowych; złe dane → 422 automatycznie |
| `db/schema.sql` | tabele: documents, pages, lines, page_snapshots, jobs |
| `db/database.py` | jedno połączenie SQLite + blokada; wszystko przez `transaction()` |
| `db/repository.py` | **cały SQL** w jednym miejscu |
| `services/documents.py` | import (PDF/obraz → strony) i usuwanie |
| `services/processing.py` | co zadanie robi ze stroną (detect / recognize / pipeline / auto) |
| `services/editing.py` | ręczna edycja linii, cofanie |
| `services/lines.py` | jak wygląda linia; kolejność czytania |
| `services/stages.py` | obrazki do podglądu „Etapy” |
| `services/export.py` | eksport TXT, „z układem”, JSON |
| `jobs/runner.py` | kolejka zadań w tle |
| `models/catalog.py` | lista modeli z `models.yaml` (+ lokalnie: z benchmarku) |
| `models/client.py` | rozmowa HTTP z modelami i korektorem, status modeli |
| `models/validation.py` | czy ramka/wynik od modelu ma sens |
| `imaging/pdf.py` | PDF → obrazy, warstwa tekstowa, pola wyboru ☑/☐ |
| `imaging/preprocess.py` | prostowanie strony; obróbka kolorów tylko dla detektora |
| `imaging/crops.py` | wycinanie linii do OCR |
| `tests/` | testy (`pytest`); modele zastąpione udawanymi odpowiedziami |

### Frontend (`linia/frontend/src/`)

| plik | za co odpowiada |
|---|---|
| `main.tsx` | start Reacta |
| `App.tsx` | **całe okno**: trzyma wspólny stan (otwarty dokument, strona, wybrane modele) i rozdaje go komponentom |
| `api.ts` | wszystkie wywołania backendu |
| `types.ts` | kształty danych z backendu |
| `queries.ts` | pobieranie danych z pamięcią podręczną (TanStack Query) |
| `useLatestJob.ts` | śledzenie trwającego zadania |
| `usePageSaving.ts` | zapis zmian po kolei + cofnij/ponów |
| `history.ts` | stosy cofnij/ponów (same numery rewizji) |
| `processing.ts` | start zadania z pytaniami o zgodę (409 → okno → ponów) |
| `lines.ts` | małe funkcje zmieniające listę linii |
| `polish.ts` | odmiana: 1 strona, 2 strony, 5 stron |
| `useMenu.ts` | otwieranie/zamykanie menu |
| `components/Sidebar.tsx` | lista dokumentów i miniatury stron |
| `components/TopBar.tsx` | tytuł, postęp, przełącznik widoku i motywu |
| `components/ModelPicker.tsx` | wybór modelu, „Załaduj”, przełącznik korekty |
| `components/ProcessButton.tsx` | główny przycisk i menu działań |
| `components/ScanView.tsx` | kolumna skanu: zoom, edycja ramek, cofnij |
| `components/PageCanvas.tsx` | rysowanie skanu i ramek (react-konva) |
| `components/StagesPanel.tsx` | podgląd etapów przetwarzania |
| `components/TextColumn.tsx` | tekst całego dokumentu, eksport |
| `components/LineText.tsx` | jedna linia tekstu, edycja, „Przed korektą po OCR” |
| `components/Dialog.tsx`, `Toast.tsx` | okienko z pytaniem, krótki komunikat na dole |

### Uruchomienie na serwerze (`linia/docker/`, `compose.yaml`)

`compose.yaml` stawia 4 kontenery: `app` (backend + zbudowany frontend),
`detector-yolo`, `ocr-surya` (z adapterem zespołu), `corrector`. Na zewnątrz
widać tylko `app`. Krok po kroku: `DEPLOY.md`.

## 6. Jak samemu sprawdzić, że działa

```bash
cd ocr-app
.venv/bin/python -m pytest linia/backend/tests linia/docker -q   # backend: 123 testy
cd linia/frontend
npm test            # małe funkcje frontendu (vitest)
npm run e2e         # prawdziwa przeglądarka: wgranie → wykrycie → rozpoznanie → edycja → usunięcie
```

## 7. Pytania kontrolne

Jeśli umiesz odpowiedzieć bez zaglądania – rozumiesz program. Odpowiedzi są
w plikach podanych w nawiasach.

1. Dlaczego backend odpowiada na „Przetwórz” od razu, zanim modele skończą? (`jobs/runner.py`)
2. Co się stanie, jeśli poprawisz linię na stronie 2, gdy OCR jeszcze przetwarza stronę 1? (`runner.py: _process`)
3. Po co jest `revision` w każdym zapisie i kiedy dostaniesz 409? (`services/editing.py`, `repository.py`)
4. Jak działa „Cofnij” – co dokładnie wysyła przeglądarka? (`history.ts`, `usePageSaving.ts`)
5. Kiedy backend pyta o zgodę i jak frontend ponawia prośbę? (`processing.py: plan_job`, `frontend/src/processing.ts`)
6. Co się dzieje z tekstem, gdy korektor nie działa? (`processing.py: _correct`)
7. Czym różni się `ocr_text`, `original_text` i `text` linii? (`processing.py: _recognize`, `LineText.tsx`)
8. Dlaczego obróbka kolorów (`photometric`) jest tylko dla detektora, a prostowanie dla wszystkiego? (`imaging/preprocess.py`)
9. Po czym aplikacja poznaje, że model jest „niedostępny”, a po czym że „niezaładowany”? (`models/client.py: status`)
10. Dlaczego ramki są w pikselach strony, a na ekranie mnożone przez `scale`? (`PageCanvas.tsx`)
