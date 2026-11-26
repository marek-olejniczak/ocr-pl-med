# Generator v4: wyniki na finalnym testsecie `test/real/v2`

Przebieg `ocr-v4-real-v2_20261126_205004` (serwer, RTX 3090): siedem modeli
na 3728 liniach z `crops.csv` (165 stron). Linie `#ignore`, `#unreadable`
i z `[?]` nie wchodzą do `crops.csv`, więc nic nie było filtrowane. Zbiór nie
ma podziału dev/test: wszystkie strony są testowe. Raport: `src/real_v2_report.py`.

`v4` = 10 000 kroków (budżet v2 i v3), `v4_25k` = 25 000 kroków.
Zmiana liczona linia po linii względem `v3`; `*` = przedział 95% nie obejmuje zera.

**Wynik:** na notatkach odręcznych v4 obniża CER z 12,6% do 9,8% (10k kroków)
i 9,3% (25k). Na kartach pacjenta (drukowany formularz) v4 jest gorsze od v3
(5,6% -> 8,8% / 9,6%), a najlepsza jest Surya bez douczania (4,7%).

## notatki, wszystkie: 2543 linii, 138 stron

| model | CER | 95% CI | zmiana wzgl. v3 | 95% CI zmiany | lepiej / gorzej | linie bez błędu |
|---|---:|---|---:|---|---|---:|
| surya | 20.65% | 19.79% .. 21.53% | +8.10 pkt * | +7.47 .. +8.82 | 256 / 1524 | 18.4% |
| v1 | 18.25% | 17.36% .. 19.14% | +5.70 pkt * | +5.05 .. +6.37 | 318 / 1232 | 20.3% |
| v2 | 13.33% | 12.71% .. 13.94% | +0.79 pkt * | +0.50 .. +1.08 | 327 / 595 | 25.7% |
| v3_base | 13.12% | 12.50% .. 13.72% | +0.58 pkt * | +0.33 .. +0.81 | 362 / 573 | 25.1% |
| v3 | 12.55% | 11.96% .. 13.14% | – | – | – | 26.3% |
| v4 | 9.83% | 9.24% .. 10.48% | -2.72 pkt * | -3.16 .. -2.22 | 1054 / 345 | 32.2% |
| v4_25k | 9.31% | 8.81% .. 9.83% | -3.24 pkt * | -3.70 .. -2.79 | 1123 / 352 | 32.6% |

## notatki, strony z v1 (`in_v1=1`): 2008 linii, 108 stron

| model | CER | 95% CI | zmiana wzgl. v3 | 95% CI zmiany | lepiej / gorzej | linie bez błędu |
|---|---:|---|---:|---|---|---:|
| surya | 21.16% | 20.28% .. 22.11% | +8.08 pkt * | +7.38 .. +8.84 | 231 / 1295 | 11.4% |
| v1 | 18.67% | 17.78% .. 19.63% | +5.59 pkt * | +4.88 .. +6.34 | 280 / 1037 | 14.0% |
| v2 | 14.09% | 13.42% .. 14.76% | +1.01 pkt * | +0.68 .. +1.36 | 279 / 515 | 20.1% |
| v3_base | 13.78% | 13.16% .. 14.41% | +0.70 pkt * | +0.43 .. +0.98 | 316 / 495 | 19.3% |
| v3 | 13.08% | 12.47% .. 13.69% | – | – | – | 20.7% |
| v4 | 10.17% | 9.55% .. 10.87% | -2.91 pkt * | -3.42 .. -2.30 | 907 / 291 | 27.3% |
| v4_25k | 9.72% | 9.21% .. 10.23% | -3.36 pkt * | -3.89 .. -2.82 | 956 / 305 | 27.9% |

## notatki, nowe (`in_v1=0`): 535 linii, 30 stron

| model | CER | 95% CI | zmiana wzgl. v3 | 95% CI zmiany | lepiej / gorzej | linie bez błędu |
|---|---:|---|---:|---|---|---:|
| surya | 18.71% | 16.34% .. 21.24% | +8.22 pkt * | +6.46 .. +10.23 | 25 / 229 | 44.5% |
| v1 | 16.61% | 14.21% .. 19.23% | +6.11 pkt * | +4.38 .. +7.88 | 38 / 195 | 44.1% |
| v2 | 10.43% | 8.84% .. 12.24% | -0.06 pkt | -0.80 .. +0.51 | 48 / 80 | 46.9% |
| v3_base | 10.57% | 8.96% .. 12.36% | +0.08 pkt | -0.56 .. +0.58 | 46 / 78 | 46.9% |
| v3 | 10.49% | 8.85% .. 12.34% | – | – | – | 47.3% |
| v4 | 8.51% | 6.90% .. 10.36% | -1.99 pkt * | -2.71 .. -1.33 | 147 / 54 | 50.7% |
| v4_25k | 7.73% | 6.35% .. 9.38% | -2.76 pkt * | -3.82 .. -1.91 | 167 / 47 | 50.5% |

## karty pacjenta: 1185 linii, 27 stron

| model | CER | 95% CI | zmiana wzgl. v3 | 95% CI zmiany | lepiej / gorzej | linie bez błędu |
|---|---:|---|---:|---|---|---:|
| surya | 4.72% | 3.99% .. 5.53% | -0.92 pkt | -2.31 .. +0.15 | 180 / 108 | 64.6% |
| v1 | 5.92% | 4.98% .. 6.92% | +0.28 pkt | -1.20 .. +1.45 | 124 / 146 | 60.7% |
| v2 | 5.43% | 4.58% .. 6.33% | -0.22 pkt | -1.52 .. +0.60 | 86 / 74 | 62.1% |
| v3_base | 5.53% | 4.61% .. 6.51% | -0.12 pkt | -1.52 .. +0.92 | 75 / 76 | 61.9% |
| v3 | 5.64% | 4.47% .. 7.24% | – | – | – | 62.1% |
| v4 | 8.79% | 6.74% .. 11.46% | +3.14 pkt * | +1.27 .. +5.63 | 133 / 124 | 62.5% |
| v4_25k | 9.64% | 7.04% .. 13.11% | +4.00 pkt * | +1.27 .. +7.44 | 143 / 172 | 60.5% |

## cały zbiór: 3728 linii, 165 stron

| model | CER | 95% CI | zmiana wzgl. v3 | 95% CI zmiany | lepiej / gorzej | linie bez błędu |
|---|---:|---|---:|---|---|---:|
| surya | 16.13% | 15.40% .. 16.91% | +5.54 pkt * | +4.90 .. +6.18 | 436 / 1632 | 33.0% |
| v1 | 14.75% | 13.98% .. 15.56% | +4.16 pkt * | +3.53 .. +4.78 | 442 / 1378 | 33.2% |
| v2 | 11.09% | 10.57% .. 11.68% | +0.50 pkt * | +0.08 .. +0.84 | 413 / 669 | 37.3% |
| v3_base | 10.97% | 10.45% .. 11.53% | +0.38 pkt | -0.04 .. +0.71 | 437 / 649 | 36.8% |
| v3 | 10.59% | 9.99% .. 11.22% | – | – | – | 37.7% |
| v4 | 9.53% | 8.77% .. 10.41% | -1.05 pkt * | -1.71 .. -0.28 | 1187 / 469 | 41.9% |
| v4_25k | 9.40% | 8.58% .. 10.43% | -1.18 pkt * | -2.02 .. -0.23 | 1266 / 524 | 41.5% |

## Uwagi

- Liczby są niższe niż na v1.2 (`docs/wyniki_v4.md`), bo zmienił się testset,
  nie modele: wypadły linie z etykietą `[BLANK]` na drukowanych rycinach
  i doszły karty pacjenta.
- Karty: v4 uczył się wyłącznie na fontach odręcznych i na części linii
  drukowanych nie czyta tekstu, tylko zwraca ciąg kropek, znaczników
  `<REG1><REG2>…` albo wzór `<math>`. Dziesięć takich linii to 716 z 1113
  dodatkowych błędów `v4_25k` względem v3. Bez nich na kartach jest 6,9%
  wobec 5,5% dla v3, czyli nadal gorzej.
- Benchmark nie usuwa znaczników `<math>` z odczytu; dotyczy to wszystkich
  modeli, ale v4 zwraca je częściej.
- Jeden trening na jednym ziarnie dla każdego wariantu v4.
