# Linia na serwerze — instrukcja krok po kroku

Wszystko (aplikacja, YOLO, Surya z adapterem, korekta po OCR) startuje jednym
poleceniem `docker compose up`. Z zewnątrz widać tylko aplikację; modele
rozmawiają z nią wewnątrz Dockera.

```
przeglądarka ──► app (8787) ──► detector-yolo   (wykrywanie linii)
                     │     ├──► ocr-surya       (odczyt tekstu, adapter zespołu)
                     │     └──► corrector       (korekta po OCR, słownik)
                     └── dane: wolumen linia-data (baza + obrazy stron)
```

## 1. Czego potrzebuje serwer

- Linux z Dockerem i wtyczką Compose (`docker compose version` ma działać).
- **RAM: min. 8 GB** (zmierzone: Surya 3,5 GB, korektor 1,3 GB, YOLO 0,3 GB, aplikacja 0,2 GB).
- **Dysk: ok. 10 GB** (obrazy Dockera ok. 6 GB + modele Suryi pobierane przy pierwszym użyciu).
- Internet przy pierwszym budowaniu (pakiety, słowniki korektora, wagi Suryi). Potem działa bez internetu.
- Karta NVIDIA nie jest wymagana. Na CPU strona trwa ok. 1–2 min, na GPU kilka sekund (krok 6).

## 2. Kod na serwer

Na serwerze, w dowolnym katalogu:

```bash
git clone <adres repo> ocr-app
cd ocr-app
git checkout linia-rewrite
```

(Gałąź `linia-rewrite` trzeba najpierw wypchnąć tam, skąd serwer ją pobierze.)

## 3. Pliki modeli (nie ma ich w git)

Z laptopa skopiuj na serwer dwie rzeczy do katalogu `ocr-app/models/`:

```bash
scp models/yolo_lines_best_iou_median.pt  user@serwer:ocr-app/models/
scp -r models/surya_adapter               user@serwer:ocr-app/models/
```

- `yolo_lines_best_iou_median.pt` — wagi YOLO (sprawdzane sumą SHA-256 przy starcie).
- `surya_adapter/` — adapter LoRA Suryi (`adapter_config.json`, `adapter_model.safetensors`).
  Korekta po OCR była dostrojona pod adapter `v4_200k_25k`; jeśli go macie, wstaw ten.
  Inny adapter też zadziała, tylko korekta będzie słabsza.

## 4. Ustawienia

```bash
cd linia
cp .env.example .env
nano .env
```

Najważniejsze: **kto może otworzyć aplikację.** Aplikacja nie ma logowania.

| chcę… | w `.env` |
|---|---|
| wchodzić tylko ja, przez tunel SSH (najbezpieczniej) | `LINIA_BIND=127.0.0.1` (domyślnie) |
| żeby weszli wszyscy w sieci uczelni / VPN | `LINIA_BIND=0.0.0.0` i `LINIA_ADDRESS=<IP albo nazwa serwera>` |

Nie wystawiaj `0.0.0.0` na serwerze dostępnym z całego internetu.

## 5. Start

```bash
docker compose up -d --build
```

Pierwszy raz trwa ok. 15–30 min (budowanie obrazów). Sprawdzenie:

```bash
docker compose ps                         # wszystkie usługi "healthy"
curl -s localhost:8787/api/health         # {"status":"ok"}
```

### Jak wejść

- **Tunel SSH** (gdy `LINIA_BIND=127.0.0.1`): na swoim laptopie
  `ssh -L 8787:127.0.0.1:8787 user@serwer`, potem w przeglądarce http://localhost:8787
- **Z sieci** (gdy `LINIA_BIND=0.0.0.0`): http://<LINIA_ADDRESS>:8787

W aplikacji: wybierz YOLO i Suryę w górnym pasku, przy pierwszym użyciu kliknij
„Załaduj” (Surya ładuje się 1–2 min na CPU), potem „Przetwórz”.

## 6. Z kartą graficzną (opcjonalnie)

Wymaga sterownika NVIDIA i NVIDIA Container Toolkit na serwerze.

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
```

## 7. Na co dzień

| co | polecenie (w `ocr-app/linia/`) |
|---|---|
| zatrzymać | `docker compose down` (dane zostają) |
| uruchomić | `docker compose up -d` |
| zaktualizować kod | `git pull && docker compose up -d --build` |
| zobaczyć logi | `docker compose logs -f app` (albo `ocr-surya`, `corrector`…) |
| kopia danych | `docker run --rm -v linia_linia-data:/data -v "$PWD":/backup alpine tar czf /backup/linia-backup.tgz -C /data .` |

Usługi wstają same po restarcie serwera (`restart: unless-stopped`).
`docker compose down -v` **usuwa dane** (dokumenty) — nie używaj bez kopii.

## 8. Gdy coś nie działa

| objaw | co zrobić |
|---|---|
| `docker compose up` mówi, że brakuje pliku wag / adaptera | krok 3: pliki muszą być w `ocr-app/models/` (albo ścieżki w `.env`) |
| przeglądarka: „Invalid host header” albo zapis zablokowany | adres z paska przeglądarki musi być w `LINIA_ADDRESS`, potem `docker compose up -d` |
| model „niedostępny” w aplikacji | `docker compose ps` i `docker compose logs <usługa>` |
| budowanie `corrector` kończy się błędem pobierania | serwery słowników bywają wolne: uruchom `docker compose build corrector` jeszcze raz |
| Surya: brak pamięci | serwer ma za mało RAM (min. 8 GB) albo użyj GPU (krok 6) |
| korekta po OCR nie działa | przełącznik w menu modelu OCR; `docker compose logs corrector`; bez korektora tekst z OCR i tak się zapisze |
