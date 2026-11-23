# Generator linii OCR v4: prawdziwe pismo zamiast fontów Google

Pilot v3 (`docs/wyniki_v3.md`) pokazał, że pomaga to, jak litery wyglądają
i jak się łączą, a nie zakłócenia obrazu. v4 idzie w tę stronę do końca:
zbiór pisze wyłącznie 50 fontów zrobionych z odręcznego pisma, razem z ich
ligaturami, a z augmentacji zostają te, które coś zmierzalnie dały.

Zbiór: `v4_200k` (200 000 linii, ziarno 2032, `src/build_ablation_sets.py`).
Bez ablacji: jeden zbiór, jeden pomiar. Stare zbiory (v2, v3) dalej odtwarzają
się co do bajta, bo każda zmiana v4 ma przełącznik i jest w nich wyłączona.

## Fonty (`resources/fonts_v4`, `scripts/build_v4_fonts.py`)

- 50 fontów z szablonów pisma odręcznego: 9 używanych od v1 (Marek_1–8,
  Pokladowski_1) i 41 nowych. Fonty Google wypadają w całości.
- Każdy font pisze tyle samo linii (`balanced_fonts`): linie idą w blokach po
  50, w bloku każdy font raz, kolejność tasowana z `(seed, blok)`.
- Fonty Jakub_1 i Tomek_2 mają ślady kresek szablonu. Zostają celowo, jako szum.
- Naprawy przy budowie folderu:
  - brakujące znaki złożone z kresek tego samego fontu: `ż`, `Ż` (Jakub_4,
    Jakub_23), `:` `;` (Jakub_8), `-` (Jakub_19), `,` (Tomek_2);
  - szerokość 30 znaków w 13 fontach: plamka ze skanu daleko z prawej robiła
    z litery znak szeroki na kilka liter i w słowie powstawała dziura.
    Szerokość wraca do samej litery, plamka zostaje.

## Nowe przełączniki (`V4_FAMILIES` w `src/line_glyphs.py`)

| przełącznik | co robi |
|---|---|
| `baseline` | litera stoi na wspólnej linii pisma i zaczyna się w miejscu pióra, tak jak w foncie. Do v3 każdy znak był środkowany w pionie i w poziomie: przecinki wisiały w połowie wysokości, „g” i „y” nie schodziły pod linię, a znak z plamką z boku lądował na sąsiednim |
| `ligatures` | łączone kształty z fontów (`ci`, `cz`, `rz`, `sz`, `ch`, `nie`, `się`, `tabl` …, zwykle 39 na font). Od lewej najdłuższy pasujący, użyty w 80% miejsc; w pozostałych litery osobno |
| `drawn_angles` | `<` i `>` rysowane dwiema kreskami (żaden font odręczny ich nie ma): losowe rozwarcie, wielkość, pochylenie i wygięcie, grubość pióra danego fontu. Dzięki temu zostają linie ze strzałką |
| `body_size` | rozmiar fontu skalowany tak, żeby małe litery miały tę samą wysokość w każdym foncie (w szablonach to 10–40% rozmiaru, w fontach Google ok. 49%) |
| `natural_spacing` | odstęp linii od −18% do +18% wysokości małych liter i szerokość liter 95–110%, zamiast rozstrzelenia dobranego pod ściśnięte fonty Google |
| `balanced_fonts` | równy udział fontów (wyżej) |
| `fewer_short_words` | linie z jednym słowem to 15% zbioru zamiast 34% |
| `plain_arrows` | strzałki tylko jako `->`, tak jak w etykietach testsetu v1.2 |

Ligatury i pozostałe rodziny glifów losują z własnych generatorów (klucz:
tekst, font, rozmiar), a ich użycie jest zapisane dla każdej linii
w `labels.jsonl` (`ligature_params`, `angle_params`, `baseline`).

## Co z v2 i v3 zostaje, a co wypada

| rodzina | zmierzony efekt po wyłączeniu | v4 |
|---|---|---|
| `anatomy_vocab` | +1,93 pkt | zostaje |
| `caps` | +1,75 pkt | zostaje |
| `cursive_joins` (v3) | +0,67 pkt | zostaje: ściśnięcie linii i pary bez ligatury |
| `neighbour_glyphs` | +0,47 pkt | zostaje |
| `diacritic_placement` (v3) | +0,29 pkt | zostaje |
| `grid_paper` | +0,16 pkt (granica szumu) | zostaje |
| `short_words` | brak ogółem, pomaga na liniach do 5 znaków | zostaje, mniejszy udział |
| `arrows_bullets` | brak | zostaje (testset v1.2 ma 189 linii z `->`) |
| `glyph_variants` (v3) | +0,12 pkt, poniżej szumu | wypada |
| `morphology`, `elastic`, `phone_photo` | brak, osobno i razem | wypadają |

## Uruchomienie

```bash
python scripts/build_v4_fonts.py --new <katalog z rozpakowanymi fontami>
python src/build_ablation_sets.py generate --only v4_200k --jobs 10
python src/build_ablation_sets.py pack --only v4_200k --dvc-repo <klon repo danych>
```

Trening i pomiar: gałąź `generator-v4` repo `ocr-pl-med`,
`training/ocr/surya/ablation/run_v4.sh` (dwa treningi: 10 000 kroków jak
wszystkie wcześniejsze zbiory 200k oraz 25 000 kroków, czyli jedno pełne
przejście po zbiorze; potem benchmark siedmiu modeli na `test/real/v1.2`).
