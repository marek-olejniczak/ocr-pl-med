# Praca dyplomowa: jak pracujemy

Krótka instrukcja dla autorów. Zasady pisania: [`STYLE.md`](STYLE.md). Kto co pisze: [`plan.md`](plan.md).

## Zasady
1. **Zacznij od** `STYLE.md` i `plan.md`. Piszesz w swoich sekcjach (nagłówek `% OWNER:`
   w pliku); w `plan.md` jest też legenda oznaczeń (`(?)`, `TBD`, `(opt.)`).
2. **Overleaf jest głównym miejscem pracy nad tekstem.** Repo jest lustrem plików LaTeX
   i musi być spójne z Overleafem: jeśli zmieniasz coś w Overleafie, zaktualizuj to też
   tutaj. Pliki `.md` (ten, `STYLE.md`, `plan.md`, szkice) są **tylko w repo**, nie w
   Overleafie. Jeśli zmieniasz plik `.tex` w repo, przenieś zmianę do Overleafa. Możesz tu
   trzymać szkice swoich sekcji, najlepiej we własnym folderze (np.
   `thesis/drafts/<imię>/`).
3. **Struktura może się zmieniać.** Jeśli uważasz, że nazwy rozdziałów lub sekcji, albo
   ich podział, powinny być inne, poinformuj pozostałych autorów i zaktualizuj `plan.md`
   oraz pliki w repo (`chapters/`, nagłówki `% OWNER:`).
4. **Każdy wynik ma punkt odniesienia i źródło.** Wynik podajemy zawsze razem z tym, do
   czego go porównujemy (baseline, poprzednia wersja, zbiór i liczba próbek). Źródło
   (ścieżka w repo, commit, plik z wynikami) zapisujemy co najmniej w komentarzu `% SRC:`.
5. **Cudze sekcje:** odsyłaj przez `\ref{}` albo zostaw `% TODO(imię): ...`; nie
   przepisuj ich treści.
6. **Własnymi słowami.** Notatki i szkice w `material/` są tylko surowcem (po polsku), nie
   tekstem do wklejenia. Źródła cytujemy z oryginału (`bibliografia.bib`).
7. **Rozkładaj swój wkład na rozdziały** zgodnie z `plan.md` zamiast opisywać wszystko
   w jednym miejscu.
8. **Przed końcem:** usuń swoje `% TODO` i sprawdź, czy każdy rysunek i tabela jest
   przywołana w tekście.

## Układ katalogu
- `main.tex`: spis rozdziałów, autorzy, tytuł.
- `chapters/`: rozdziały i sekcje, jeden plik na sekcję (`NN-rozdział/MM-sekcja.tex`).
  Szkielet ma rozdziały i sekcje; podsekcje dodajesz sam.
- `material/`: surowiec po polsku (szkice wkładu, przewodnik po LaTeX-u z szablonu), niekompilowany.
- `proposals/`: propozycje struktury z etapu ustalania zakresu.
- `bibliografia.bib`: wspólna bibliografia.
