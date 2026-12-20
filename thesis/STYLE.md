# Style and consistency guide for the thesis

Wersja robocza do uzgodnienia przez wszystkich autorów. Obowiązuje po akceptacji. Zmiany
zasad wprowadzamy najpierw tutaj, dopiero potem w tekście pracy.

Zasady oparto na przeglądzie kilku zespołowych prac dyplomowych w języku angielskim
(z PP/WIiT) oraz na potrzebach naszego tematu. Tam, gdzie zasada jest naszą własną
decyzją, a nie utrwaloną praktyką, jest to zaznaczone.

## 1. Język i ton
- Praca po **angielsku**. Pisownia **amerykańska** (*behavior*, *labeling*,
  *normalization*, *color*), konsekwentnie jedna.
- Osoba: **„we”** dla pracy i decyzji autorów (*we fine-tuned*, *we decided*), *the thesis*
  dla struktury tekstu (*this thesis is organized as follows*). Bez „I”. Zasada
  „forma bezosobowa” z polskiego szablonu dotyczy tekstu po polsku i tu nie obowiązuje.
- Krótkie zdania, jedna myśl na zdanie. Bez potocyzmów i skrótów myślowych.
- Własne słowa; każde zapożyczone twierdzenie ma cytowanie. Żadnego cut&paste z notatek
  ani z artykułów (plagiat).
- Czas: opis metody i wyników w *past tense* („the model was fine-tuned”), definicje
  i fakty ogólne w *present tense*.
- Każde twierdzenie jakościowe ma liczbę, wykres albo źródło. Podajemy zbiór ewaluacji,
  liczbę próbek i niepewność.

## 2. Terminologia (jedna nazwa na pojęcie)
| Pojęcie | W pracy | Unikać |
|---|---|---|
| fragment tekstu w jednej linii | *text line* / *line crop* | snippet, wycinek |
| zbiór rzeczywistych stron do oceny końcowej | **testset vX** (X = wersja) | test set, real test, handlabeled |
| zbiór używany do wyboru decyzji | *development set* | validation (jeśli to nie jest val z treningu) |
| dostrajanie z LoRA | *LoRA adapter*, *fine-tuned with LoRA* | finetune/fine tune |
| generator danych | *Generator vN* | generator v.N |
| model bez dotrenowania | *zero-shot* | off-the-shelf, baseline (baseline zarezerwowany dla punktu odniesienia) |

- Skróty rozwijamy tylko raz, przy pierwszym użyciu w pracy (*character error rate (CER)*);
  dalej używamy samego skrótu, bez ponownego rozwijania.

Tabelę uzupełniamy w miarę pojawiania się pojęć. Numeracja testsetów: `testset v1`,
`testset v2`, … (mapowanie na katalogi `test/real/vX` w repo do potwierdzenia).

## 3. Metryki i liczby
Konwencje w tej sekcji to nasza decyzja dla tego tematu.
- CER i WER jako **ułamki** z 3–4 miejscami po przecinku (0.0773), nie w procentach.
  Różnice w **punktach procentowych** (p.p.). Jedna konwencja w całej pracy.
- Zawsze podajemy: zbiór, liczbę linii, przedziały ufności (bootstrap) tam, gdzie istnieją.
- Różnice mniejsze niż szum między ziarnami (~0.2 p.p.) opisujemy jako nierozstrzygnięte.
- Rozróżniamy zbiór dev (decyzje) i testset (jednorazowy pomiar końcowy); nie mieszamy.
- Separator dziesiętny: kropka. Tysiące: `\,` (np. 200\,000). Pakietu `siunitx` nie wymagamy.
- Oznaczenia matematyczne są unikatowe w całej pracy: jeden symbol (z indeksami i dopiskami)
  oznacza jedną rzecz. Spis symboli prowadzimy w `thesis/NOTATION.md`; przed wprowadzeniem
  nowego symbolu sprawdzamy spis i dopisujemy go tam.

## 4. Struktura plików LaTeX
- Jeden plik `.tex` na rozdział w `chapters/`; gdy rozdział przekracza ~500 linii,
  podsekcje w podkatalogu: `chapters/04-data/02-fonts.tex`.
- Etykiety z prefiksami: `chap:`, `sec:`, `fig:`, `tab:`, `eq:`, `alg:`, `app:`
  (np. `\label{chap:data}`, `\label{sec:fonts}`).
- Jedno zdanie = jedna linia w pliku `.tex` (czytelne diffy, mniej konfliktów).
  To nasza zasada współpracy.
- Komentarze redakcyjne: `% TODO(imię): ...`; nie zostawiamy ich w wersji oddawanej.
- Każdy autor edytuje głównie swoje sekcje (patrz *Division of work*); w cudzych
  zostawia komentarz/TODO albo wprowadza uzgodnioną zmianę.

## 5. Rysunki, tabele, kod
- Wykresy generowane skryptem z repo, wektorowo (PDF/SVG), spójna paleta i czcionka.
- Podpisy samodzielne: czytelnik rozumie rysunek lub tabelę bez czytania tekstu.
  Podpis opisuje, co widać, i podaje zbiór oraz metrykę. Przy rysunkach
  wieloczęściowych oznaczenia (**A**), (**B**) w podpisie; źródło cytowane,
  jeśli rysunek pochodzi z cudzej pracy.
- Tabele: bez pionowych linii i bez linii górnej i dolnej (`\toprule`, `\bottomrule`);
  zostaje tylko `\midrule` pod nagłówkiem i ewentualnie między grupami wierszy.
  Jednostki w nagłówku.
- Tabele wyników mają być czytelne bez szukania w tekście:
  - najlepszy wynik w każdej kolumnie metryki pogrubiony;
  - przy nazwie metryki strzałka, czy ją maksymalizujemy, czy minimalizujemy
    (CER $\downarrow$, $F_1$ $\uparrow$);
  - każda dodatkowa wartość (np. w nawiasach: przedział ufności, odchylenie, liczba linii)
    jest wyjaśniona w podpisie;
  - w tekście pod tabelą jedno-dwa zdania podsumowania: co z niej wynika.
- Architektury ważniejszych modeli (dotrenowane, korektor, detektory) pokazujemy na
  diagramie. Preferujemy czytelny diagram i krótszy tekst, który nie powtarza tego, co
  widać na rysunku. Dopiero gdy diagram musi być uproszczony, opisujemy go dokładniej w tekście.
- Tabele wyników eksportowane skryptami (np. do LaTeX) sprawdzamy pod kątem zgodności
  z konwencjami z pkt 3, zanim trafią do pracy.
- Odwołania z tyldą: `Section~\ref{...}`, `Table~\ref{...}`. Bez `cleveref`/`\autoref`.
- Kodu nie wklejamy w całości: krótkie fragmenty (`listings`) lub pseudokod;
  reszta w repo.
- Każdy rysunek i tabela jest przywołana w tekście i omówiona.

## 6. Cytowania
- Jeden plik `thesis/bibliografia.bib`; klucz `autorRok` (np. `puigcerver2017`).
  Dodajemy DOI/arXiv i nie duplikujemy wpisów (przed dodaniem szukamy w pliku).
- Cytujemy źródło pierwotne; blogi i dokumentacje tylko, gdy nie ma publikacji.
- Notatki w `notes/vault/` nie są źródłem: wracamy do oryginału.

## 7. Struktura rozdziału i sekcji
- Rozdział zaczyna się krótkim wprowadzeniem (co i po co), kończy podsumowaniem lub
  przejściem do następnego.
- Opis eksperymentu: **cel → dane → konfiguracja → wyniki → wnioski**, z odwołaniem
  do commita i konfiguracji w repo.
- Modele: szczegółowy opis dla dotrenowanych, jedno-dwa zdania dla pozostałych
  (zakres w `thesis/proposals/`).
- W spisie modeli dla każdego modelu podajemy źródło wag w jednej konwencji, np.
  *weights: model card / release file* albo *weights: from the publication*.
- Rozdział 2 (*Background*) tylko wspomina metryki; ich definicje są w rozdziale 5.
- Odwołania: „As shown in Section~\ref{...}”, nie „above/below”.
- Odwołujemy się głównie do innych rozdziałów. Zakładamy, że praca jest czytana po kolei,
  więc odwołania do wcześniejszych sekcji tego samego rozdziału zwykle są zbędne
  (zasada miękka: zostawiamy je, gdy naprawdę pomagają).
- Wstęp zawiera sekcje *Motivation*, *Problem statement*, *Division of work*
  i *Thesis structure*. *Division of work*: akapit lub lista na osobę (imię pogrubione,
  konkretne komponenty), osobno zadania wspólne.
- Rozdział o eksperymentach zawiera sekcję o tym, co nie zadziałało, i o ograniczeniach.

## 8. Praca z gitem
- Branch `praca`; krótkie commity z prefiksem rozdziału (`ch4: ...`).
- Tekst piszemy w Overleaf; repo jest źródłem kodu, wyników i notatek (pliki `.md`
  trzymamy tylko w repo).
- Nie commitujemy plików pomocniczych LaTeX (`.aux`, `.log`, `.pdf` builda).

## 9. Pytania otwarte
- Potwierdzenie pisowni amerykańskiej i „we” przez wszystkich autorów.
- Ostateczna numeracja testsetów.
