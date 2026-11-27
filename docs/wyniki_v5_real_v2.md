# Generator v5: wyniki na testsecie `test/real/v2`

`v5_200k` = v4 z domieszką fontów Google: 20% linii pisze jeden z 26 fontów
Google, 80% jeden z 50 fontów odręcznych (po równo w obu grupach). Reszta
ustawień jak w v4. Powód: v4, uczony tylko na piśmie, przegrał z v3 na
kartach pacjenta (drukowany formularz), `docs/wyniki_v4_real_v2.md`.

Przebiegi: `ocr-v5-real-v2_20261127_020815` (oba modele v5) i
`ocr-v4-real-v2_20261126_205004` (pozostałe). `v5` = 10 000 kroków,
`v5_25k` = 25 000 kroków. Zmiana liczona linia po linii względem `v4_25k`;
`*` = przedział 95% nie obejmuje zera.

**Wynik:** v5 utrzymuje zysk v4 na notatkach (9,1% wobec 9,3% po 25k kroków,
różnica w granicy szumu) i odzyskuje karty pacjenta (5,2% po 10k kroków wobec
8,8% dla v4 i 5,6% dla v3). Na całym zbiorze v5 jest najlepszym modelem: 8,5%.

## notatki, wszystkie: 2543 linii, 138 stron

| model | CER | 95% CI | zmiana wzgl. v4_25k | 95% CI zmiany | lepiej / gorzej | linie bez błędu |
|---|---:|---|---:|---|---|---:|
| surya | 20.65% | 19.79% .. 21.53% | +11.34 pkt * | +10.57 .. +12.16 | 193 / 1714 | 18.4% |
| v1 | 18.25% | 17.36% .. 19.14% | +8.94 pkt * | +8.16 .. +9.73 | 208 / 1552 | 20.3% |
| v2 | 13.33% | 12.71% .. 13.94% | +4.02 pkt * | +3.55 .. +4.53 | 323 / 1213 | 25.7% |
| v3_base | 13.12% | 12.50% .. 13.72% | +3.81 pkt * | +3.34 .. +4.30 | 330 / 1201 | 25.1% |
| v3 | 12.55% | 11.96% .. 13.14% | +3.24 pkt * | +2.79 .. +3.70 | 352 / 1123 | 26.3% |
| v4 | 9.83% | 9.24% .. 10.48% | +0.52 pkt * | +0.09 .. +0.99 | 443 / 531 | 32.2% |
| v4_25k | 9.31% | 8.81% .. 9.83% | – | – | – | 32.6% |
| v5 | 9.76% | 9.24% .. 10.29% | +0.45 pkt * | +0.07 .. +0.81 | 466 / 592 | 33.0% |
| v5_25k | 9.13% | 8.62% .. 9.63% | -0.18 pkt | -0.52 .. +0.14 | 418 / 346 | 33.7% |

## notatki, strony z v1 (`in_v1=1`): 2008 linii, 108 stron

| model | CER | 95% CI | zmiana wzgl. v4_25k | 95% CI zmiany | lepiej / gorzej | linie bez błędu |
|---|---:|---|---:|---|---|---:|
| surya | 21.16% | 20.28% .. 22.11% | +11.44 pkt * | +10.62 .. +12.32 | 169 / 1461 | 11.4% |
| v1 | 18.67% | 17.78% .. 19.63% | +8.95 pkt * | +8.09 .. +9.85 | 185 / 1321 | 14.0% |
| v2 | 14.09% | 13.42% .. 14.76% | +4.37 pkt * | +3.78 .. +5.01 | 275 / 1032 | 20.1% |
| v3_base | 13.78% | 13.16% .. 14.41% | +4.07 pkt * | +3.51 .. +4.64 | 288 / 1022 | 19.3% |
| v3 | 13.08% | 12.47% .. 13.69% | +3.36 pkt * | +2.82 .. +3.89 | 305 / 956 | 20.7% |
| v4 | 10.17% | 9.55% .. 10.87% | +0.46 pkt | -0.01 .. +0.98 | 377 / 443 | 27.3% |
| v4_25k | 9.72% | 9.21% .. 10.23% | – | – | – | 27.9% |
| v5 | 10.07% | 9.58% .. 10.59% | +0.35 pkt | -0.07 .. +0.75 | 400 / 501 | 28.1% |
| v5_25k | 9.43% | 8.96% .. 9.91% | -0.28 pkt | -0.66 .. +0.07 | 350 / 294 | 28.7% |

## notatki, nowe (`in_v1=0`): 535 linii, 30 stron

| model | CER | 95% CI | zmiana wzgl. v4_25k | 95% CI zmiany | lepiej / gorzej | linie bez błędu |
|---|---:|---|---:|---|---|---:|
| surya | 18.71% | 16.34% .. 21.24% | +10.98 pkt * | +9.08 .. +13.13 | 24 / 253 | 44.5% |
| v1 | 16.61% | 14.21% .. 19.23% | +8.87 pkt * | +6.96 .. +10.93 | 23 / 231 | 44.1% |
| v2 | 10.43% | 8.84% .. 12.24% | +2.70 pkt * | +1.81 .. +3.71 | 48 / 181 | 46.9% |
| v3_base | 10.57% | 8.96% .. 12.36% | +2.84 pkt * | +2.09 .. +3.81 | 42 / 179 | 46.9% |
| v3 | 10.49% | 8.85% .. 12.34% | +2.76 pkt * | +1.91 .. +3.82 | 47 / 167 | 47.3% |
| v4 | 8.51% | 6.90% .. 10.36% | +0.77 pkt * | +0.15 .. +1.74 | 66 / 88 | 50.7% |
| v4_25k | 7.73% | 6.35% .. 9.38% | – | – | – | 50.5% |
| v5 | 8.57% | 6.96% .. 10.41% | +0.84 pkt * | +0.22 .. +1.83 | 66 / 91 | 51.2% |
| v5_25k | 7.98% | 6.49% .. 9.75% | +0.24 pkt | -0.30 .. +1.05 | 68 / 52 | 52.5% |

## karty pacjenta: 1185 linii, 27 stron

| model | CER | 95% CI | zmiana wzgl. v4_25k | 95% CI zmiany | lepiej / gorzej | linie bez błędu |
|---|---:|---|---:|---|---|---:|
| surya | 4.72% | 3.99% .. 5.53% | -4.92 pkt * | -8.33 .. -2.41 | 225 / 142 | 64.6% |
| v1 | 5.92% | 4.98% .. 6.92% | -3.72 pkt * | -6.86 .. -1.27 | 179 / 177 | 60.7% |
| v2 | 5.43% | 4.58% .. 6.33% | -4.22 pkt * | -7.59 .. -1.76 | 181 / 152 | 62.1% |
| v3_base | 5.53% | 4.61% .. 6.51% | -4.12 pkt * | -7.28 .. -1.77 | 171 / 152 | 61.9% |
| v3 | 5.64% | 4.47% .. 7.24% | -4.00 pkt * | -7.44 .. -1.27 | 172 / 143 | 62.1% |
| v4 | 8.79% | 6.74% .. 11.46% | -0.86 pkt | -4.07 .. +1.63 | 129 / 92 | 62.5% |
| v4_25k | 9.64% | 7.04% .. 13.11% | – | – | – | 60.5% |
| v5 | 5.19% | 4.34% .. 6.06% | -4.45 pkt * | -7.90 .. -2.06 | 147 / 94 | 63.6% |
| v5_25k | 7.15% | 4.82% .. 11.08% | -2.49 pkt | -6.39 .. +2.14 | 112 / 72 | 62.9% |

## cały zbiór: 3728 linii, 165 stron

| model | CER | 95% CI | zmiana wzgl. v4_25k | 95% CI zmiany | lepiej / gorzej | linie bez błędu |
|---|---:|---|---:|---|---|---:|
| surya | 16.13% | 15.40% .. 16.91% | +6.73 pkt * | +5.58 .. +7.67 | 418 / 1856 | 33.0% |
| v1 | 14.75% | 13.98% .. 15.56% | +5.35 pkt * | +4.26 .. +6.26 | 387 / 1729 | 33.2% |
| v2 | 11.09% | 10.57% .. 11.68% | +1.69 pkt * | +0.72 .. +2.50 | 504 / 1365 | 37.3% |
| v3_base | 10.97% | 10.45% .. 11.53% | +1.56 pkt * | +0.64 .. +2.32 | 501 / 1353 | 36.8% |
| v3 | 10.59% | 9.99% .. 11.22% | +1.18 pkt * | +0.23 .. +2.02 | 524 / 1266 | 37.7% |
| v4 | 9.53% | 8.77% .. 10.41% | +0.13 pkt | -0.80 .. +0.90 | 572 / 623 | 41.9% |
| v4_25k | 9.40% | 8.58% .. 10.43% | – | – | – | 41.5% |
| v5 | 8.46% | 8.01% .. 8.96% | -0.94 pkt * | -1.91 .. -0.17 | 613 / 686 | 42.7% |
| v5_25k | 8.57% | 7.77% .. 9.78% | -0.83 pkt | -1.95 .. +0.39 | 530 / 418 | 43.0% |

## Uwagi

- Karty, `v5_25k` 7,15%: 444 z 1989 błędów to jedna linia z etykietą `/`,
  na której model zwrócił długi wzór `<math>`. Bez trzech najgorszych linii
  jest 5,24% (`v5`: 4,87%). Benchmark nie usuwa znaczników `<math>`.
- Na kartach żaden douczony model nie jest lepszy od Suryi bez douczania
  (4,72%); v5 po 10k kroków jest od niej gorszy o 0,5 pkt, w granicy szumu.
- Różnice v5 – v4 na notatkach (-0,18 pkt po 25k, +0,45 pkt v5 10k wobec
  v4 25k) są małe; jeden trening na jednym ziarnie dla każdego wariantu.
