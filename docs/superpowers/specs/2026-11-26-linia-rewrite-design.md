# Linia — przepisanie aplikacji (projekt)

Data: 2026-11-26. Zastępuje kierunek z `2026-10-29-ocr-workbench-design.md`
w zakresie kodu i interfejsu; wymagania funkcjonalne stamtąd pozostają.

## Po co

Linia to aplikacja końcowa projektu inżynierskiego. Użytkownik wgrywa skan
lub PDF z notatkami (głównie odręcznymi, medycznymi, po polsku). Aplikacja
wykrywa na nim linie tekstu modelem detekcji (YOLO zespołu albo Surya),
odczytuje je modelem OCR (Surya z adapterem LoRA zespołu, Tesseract i inne
z benchmarku). Potem użytkownik czyta i poprawia cały tekst dokumentu
i go eksportuje.

Obecny kod powstał w całości z pomocą ChatGPT („vibe-coded”). Działa, ale
autor nie zna go na tyle, żeby go obronić. Celem jest aplikacja
**solidna, czytelna i w całości zrozumiała dla autora**: przepisana
od zera, kawałek po kawałku, z wyjaśnieniem każdej części. Ruch jest
mały (zespół, promotor, prezentacja na obronie), więc żadnej
infrastruktury ponad potrzebę.

Użytkownicy: zespół, promotor, komisja na prezentacji. Najważniejsze dla
użytkownika: **zobaczyć cały rozpoznany tekst dokumentu** i łatwo
porównać go ze skanem.

## Cele

- Wszystkie obecne funkcje zostają (lista w „Zakres funkcjonalny”).
- Nowy backend i nowy frontend w osobnym katalogu `ocr-app/linia/`;
  stara aplikacja `ocr-app/app/` działa bez zmian do momentu przełączenia.
- Kod, który autor potrafi wytłumaczyć linijka po linijce: mało warstw
  pośrednich, jawne SQL, brak „magii”.
- Testy dla każdej przeniesionej funkcji.
- Interfejs w stylu macOS (czysty, półprzezroczyste „Liquid Glass”
  panele), z tekstem dokumentu na pierwszym planie.

## Poza zakresem (non-goals)

- Oznaczanie „do sprawdzenia” na podstawie pewności modelu — odłożone.
  Sprawdzono: pewność linii Surya na 2782 liniach zespołu odróżnia błędne
  linie słabo (AUROC ≈ 0,66), pewność YOLO jeszcze słabiej. Do ewentualnego
  powrotu później.
- Żadnych funkcji, których modele nie dają (np. alternatywne odczytania).
- Konta, wieloużytkownikowość, hosting publiczny, chmura, trening,
  zapisy do DVC, sterowanie Dockerem z aplikacji.
- Zmiany w serwisach modeli zespołu (`benchmark/docker/*`) — kontrakt
  HTTP zostaje bez zmian.

## Anty-cele (porażka, nawet jeśli „działa”)

- Kod, którego autor nie rozumie albo nie umie uzasadnić.
- Utrata którejkolwiek obecnej funkcji.
- Pokazywanie informacji, które wyglądają na wynik modelu, a nim nie są.
- Krzykliwe animacje; interfejs ma być spokojny i funkcjonalny.

## Ograniczenia

- Serwisy modeli: zewnętrzne kontenery HTTP.
  - Detektor (nasz): `/health`, `/ready`, `/load`, `/detect`, wagi
    weryfikowane SHA-256 (`detection_service.py` — przenosimy).
  - OCR (benchmark zespołu): `/health`, `/load`, `/predict_batch`
    → `{"texts": [...]}`.
- Porty i katalog modeli jak dziś: aplikacja 8787, YOLO 8101, Surya
  detekcja 8102, Surya OCR 8008, Tesseract 8007; `models.yaml`
  (+ wersja dockerowa), OCR wykrywane z `benchmark/docker-compose.yml`.
- Preprocessing jak dziś: geometryczny (prostowanie) globalnie,
  fotometryczny (CLAHE, usuwanie kratki) tylko na wejściu detektora;
  PDF renderowany w 200 DPI; strony PDF z warstwą tekstu nie są prostowane.
- Bezpieczeństwo jak dziś: nasłuch na loopback domyślnie,
  TrustedHost + same-origin, potwierdzenie przed wysłaniem obrazów do
  zdalnego modelu, brak logowania treści dokumentów.
- Limity importu jak dziś: plik ≤ 25 MB, ≤ 100 stron, ≤ 30 Mpx/strona,
  ≤ 100 Mpx/dokument, bok ≥ 16 px.
- Python + FastAPI, React + TypeScript + Vite (to, co projekt już używa).

## Podejścia (rozważone)

1. **Nowa aplikacja obok starej, przenoszenie funkcja po funkcji —
   WYBRANE.** Czysty kod w jednym stylu, API projektowane pod nowy
   interfejs, stara wersja działa do przełączenia. Koszt: okres dwóch
   wersji i przełączenie compose/Dockera na końcu.
2. Przebudowa w miejscu, moduł po module, przy starym API. Odrzucone:
   stare decyzje (dokument jako jeden JSON, resztki Gradio, kształt API)
   przeciekają do nowego kodu i wiążą nowy frontend.
3. Sprzątanie bez przepisywania. Odrzucone: nie rozwiązuje problemu
   zrozumienia kodu, frontendu nie ratuje.

Autor wybrał podejście 1.

## Zakres funkcjonalny (wszystko zostaje)

- Import obrazu (PNG/JPG/…) lub PDF; dokumenty i wyniki trwałe między
  restartami; lista dokumentów; usuwanie dokumentu.
- PDF: odczyt warstwy tekstu i pól wyboru (checkboxów) przez PyMuPDF;
  akcja „auto” = strona z warstwą tekstu → tekst z PDF, inaczej
  detekcja + OCR.
- Wybór modelu detekcji i OCR niezależnie; statusy modeli: offline /
  niezaładowany / ładowanie / gotowy / błąd; ładowanie modelu na żądanie.
- Akcje: wykryj linie, rozpoznaj tekst, oba etapy, auto — dla całego
  dokumentu, wybranych stron albo wybranych linii; postęp zadania.
- Kolejka zadań: jedno zadanie naraz, maks. 8 w kolejce.
- Ochrona poprawek: ponowne OCR nie nadpisuje ręcznie poprawionego tekstu
  bez wyraźnej zgody; ponowna detekcja nie zastępuje istniejących ramek
  bez zgody; przesunięta ramka z tekstem oznaczana jako „nieaktualna”.
- Edycja: dodawanie, przesuwanie, zmiana rozmiaru, usuwanie ramek;
  edycja tekstu linii.
- Cofnij/ponów (historia wersji strony, maks. 60 na stronę); konflikt
  wersji przy równoczesnym zapisie wykrywany i zgłaszany.
- Eksport: TXT (kolejność czytania), TXT z zachowaniem układu, JSON.
- Potwierdzenie przed wysłaniem obrazu do zdalnego (nie-localhost) modelu.

## Architektura backendu

Pakiet `linia/backend/` (Python), warstwy z jednym kierunkiem zależności:

```
api/        endpointy FastAPI: walidacja wejścia (Pydantic), mapowanie błędów na HTTP
services/   logika: import, przetwarzanie stron, edycja, eksport
db/         SQLite przez moduł sqlite3, jawne zapytania SQL, migracja = plik schema.sql
models/     klienci HTTP serwisów detekcji i OCR + katalog modeli
jobs/       kolejka zadań w procesie (jeden wątek roboczy)
imaging/    preprocessing, render PDF, warstwa tekstu PDF, wycinanie linii
```

- **Baza:** znormalizowane tabele `documents`, `pages`, `lines`,
  `page_revisions` (migawka linii strony do cofania), `jobs`. Obrazy stron
  jako pliki na dysku, w bazie tylko ścieżki. Bez ORM — każde zapytanie
  widoczne wprost.
- **Wersjonowanie strony:** każdy zapis linii strony podnosi numer wersji
  i zapisuje migawkę; zapis z nieaktualnym numerem → 409 Conflict;
  cofnij/ponów = przywrócenie migawki o danym numerze.
- **Zadania:** zapisywane w tabeli `jobs` (status, etap, postęp, błąd);
  wykonywane przez jeden wątek; frontend odpytuje status.
  Po restarcie aplikacji niedokończone zadania oznaczane jako przerwane.
- **Klienci modeli:** walidują odpowiedź (liczba tekstów = liczba wycinków,
  poprawna geometria ramek), batchowanie wycinków jak dziś
  (16 sztuk / 8 Mpx).
- **Usuwamy:** resztki Gradio (`ui.py`, `pipeline.py`, `detectors.py`,
  `ocr_client.py`, `overlay.py`, `documents.py`, `services.py`); potrzebne
  funkcje (`crop_line`, wczytywanie katalogu) przepisujemy do nowych modułów.
- `detection_service.py` (serwis detekcji w kontenerze) przenosimy
  z porządkami, kontrakt bez zmian.

## Architektura frontendu

`linia/frontend/` — React 19 + TypeScript + Vite.

- **Dane z serwera:** TanStack Query (pobieranie, cache, odpytywanie
  statusu zadań, odświeżanie po zapisie) zamiast ręcznego kodu w
  jednym wielkim hooku.
- **Stan lokalny:** zwykły stan Reacta w komponentach; brak globalnego
  store'a, chyba że okaże się potrzebny.
- **Skan i ramki:** react-konva tylko w widoku skanu (rysowanie i edycja
  ramek).
- **Style:** zwykły CSS ze zmiennymi (tokeny kolorów, promieni, cieni,
  „szkła”), tryb jasny i ciemny; ikony lucide-react.

## Interfejs

Wzorzec wizualny: makieta
`.superpowers/brainstorm/96263-1795721744/content/macos-text.html`
(zaakceptowany kierunek), z poprawkami poniżej.

- Styl macOS: font systemowy (SF Pro) w interfejsie, szeryfowy
  (New York / Georgia) dla tekstu dokumentu; półprzezroczyste panele
  (blur + nasycenie + cienka krawędź); prostokąty z lekko zaokrąglonymi
  rogami zamiast „pigułek”; równe wyrównania.
- Układ: pasek boczny z dokumentami; górny pasek (tytuł + postęp,
  przełącznik widoku Skan / Obok siebie / Tekst, wybór modeli, przycisk
  „Przetwórz dokument”); obszar główny.
- **Kolumna tekstu (najważniejsza):** cały dokument, strona po stronie
  z nagłówkami „Strona N”; strony w trakcie przetwarzania jako szkielet;
  akcje Kopiuj / Eksport.
- **Powiązanie tekst ↔ skan:** najechanie na linię tekstu podświetla jej
  ramkę na skanie i odwrotnie; ramki domyślnie ukryte, przełącznik
  „Ramki”; tryb „Edytuj” do edycji ramek.
- **Edycja linii:** tekst edytowany bezpośrednio w kolumnie tekstu
  (jak w edytorze); nad edytowaną linią pojawia się wycinek skanu tej
  linii do porównania. Bez podpowiedzi i bez oznaczeń niepewności.
- Poprawione ręcznie linie i linie „nieaktualne” są widocznie oznaczone
  (to stan danych, nie wynik modelu).
- Przetwarzanie: spokojne — linie pojawiają się w miarę postępu,
  bez efektownych animacji.
- Potwierdzenia (zastąpienie ramek, nadpisanie poprawek, wysłanie do
  zdalnego modelu, usunięcie dokumentu) jako własne okna dialogowe
  w stylu aplikacji zamiast `window.confirm`.

## Kolejność prac

Każdy krok: kod (pisze Claude) + testy + krótkie wyjaśnienie dla autora.
Po każdym kroku przerwa: autor czyta kod i wyjaśnienie, następny krok
startuje dopiero po jego akceptacji.

0. Zapis obecnego stanu `ocr-app` (cała aplikacja jest dziś nieśledzona)
   na osobnej gałęzi git — za zgodą autora.
1. Szkielet backendu, schemat bazy, dokumenty (import obrazów, lista,
   pobieranie, usuwanie).
2. Import PDF, warstwa tekstu i checkboxy, preprocessing.
3. Katalog modeli, klienci HTTP, statusy i ładowanie modeli.
4. Kolejka zadań: detekcja, OCR, oba etapy, auto; ochrona poprawek.
5. Edycja linii, wersje, cofnij/ponów, konflikty.
6. Eksport.
7. Frontend: szkielet, lista dokumentów, kolumna tekstu.
8. Frontend: widok skanu, powiązanie ze skanem, edycja ramek i tekstu.
9. Frontend: przetwarzanie, modele, potwierdzenia, tryb ciemny.
10. Docker/compose dla nowej aplikacji, przełączenie, usunięcie `app/`
    za zgodą autora.

## Weryfikacja

- Backend: pytest z tymczasową bazą i podstawionym transportem HTTP
  (deterministyczne odpowiedzi modeli w testach, nigdy w produkcji).
  Pokrycie: import i limity, trwałość, PDF z warstwą tekstu, błędne ramki,
  ochrona poprawek, ramki nieaktualne, wersje i konflikty, błędne
  odpowiedzi modeli, awaria serwisu, postęp zadań, eksport, usuwanie.
- Frontend: typecheck i build; test Playwright głównego przepływu
  (import → przetwarzanie → edycja → eksport) na desktopie.
- Prawdziwe modele: ręczny test z kontenerami YOLO i Surya; jeśli
  niedostępne — jawnie to zgłosić.

## Decyzje projektanta (do sprawdzenia przez autora)

- **Stare dane:** bez migracji. W starej bazie jest jeden testowy
  dokument; nowa aplikacja startuje z pustą bazą, a stara zostaje
  do wglądu do czasu usunięcia.
- **Urządzenia:** desktop i laptop (od ~1024 px szerokości), bez
  układu na telefon — aplikacja jest do pracy przy komputerze
  i prezentacji z laptopa.
- **Funkcje, których makieta nie pokazuje** — w tym samym stylu:
  - status i ładowanie modelu w menu wyboru modelu (kropka statusu,
    „Załaduj”);
  - akcje dla wybranych stron/linii z menu kontekstowego (prawy klik
    na stronie w pasku bocznym lub na linii) i z paska narzędzi skanu;
  - dodawanie/usuwanie ramek w trybie „Edytuj” na skanie;
  - cofnij/ponów skrótami ⌘Z / ⇧⌘Z i przyciskami w pasku skanu;
  - akcja „auto” jest domyślna dla „Przetwórz dokument”.
  Makieta zostanie uzupełniona o te elementy przed krokiem 7.
- **Git (krok 0):** do repozytorium trafia tylko kod i konfiguracja;
  `data/`, wagi modeli (`*.pt`), `node_modules/`, wyniki i skany są
  w `.gitignore`.

## Zostawione budowniczemu

- Dokładne nazwy i kształt endpointów nowego API (REST, zasoby jak wyżej).
- Podział na pliki wewnątrz warstw.
- Szczegóły tokenów CSS (wartości z makiety jako punkt wyjścia).
