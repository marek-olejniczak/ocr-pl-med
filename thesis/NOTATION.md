# Spis oznaczeń (notation)

Jeden symbol oznacza w całej pracy jedną rzecz (zob. `STYLE.md`, pkt 3). Przed wprowadzeniem
nowego symbolu sprawdzamy ten spis i dopisujemy symbol tutaj, z sekcją, w której jest
zdefiniowany. Wielkość liter i indeksy się liczą: `w` i `W` to różne symbole.

## Symbole w tekście

| Symbol | Znaczenie | Zdefiniowany w | Używany też w |
|---|---|---|---|
| $W$ | macierz wag warstwy (zamrożona) | 2.5 (eq:lora) | |
| $W'$ | macierz wag po dodaniu poprawki LoRA | 2.5 | |
| $A$, $B$ | małe macierze LoRA ($r \times n$, $m \times r$) | 2.5 | ⚠ 5.2 (ramki w IoU) |
| $m$, $n$ | wymiary macierzy wag | 2.5 | |
| $r$ | rząd (rank) LoRA | 2.5 | 6.3 |
| $\alpha$ | współczynnik skali LoRA | 2.5 | 6.3 |
| $w$ | słowo poprawne / kandydat | 2.6 (eq:noisy-channel) | 6.4 |
| $s$ | słowo odczytane przez model | 2.6 | 6.4 |
| $\hat{w}$ | wybrana poprawka | 2.6 | |
| $D$ | słownik | 2.6 | |
| $P(w)$ | prawdopodobieństwo słowa w języku | 2.6 | 6.4 |
| $P(s \mid w)$ | model błędów | 2.6 | 6.4 |
| $d$ | odległość Levenshteina | 5.1 (eq:cer) | |
| $g_i$, $p_i$ | etykieta i predykcja linii $i$ | 5.1 | ⚠ 6.2 ($g$, $g_k$ = gradient) |
| $\lvert g_i \rvert$ | liczba znaków etykiety | 5.1 | |
| $\mathrm{IoU}(A, B)$ | intersection over union ramek | 5.2 (eq:iou) | |
| $F_1$ | miara F1 detekcji | 5.2 | 6.2, 7.2 |
| AP$_{50}$, AP$_{50:95}$ | average precision przy progach IoU | 5.2 | 6.2, 7.2 |
| $K$, $k$ | liczba części batcha, indeks części | 6.2 (eq:grad-accumulation) | |
| $g$, $g_k$ | gradient, gradient $k$-tej części | 6.2 | ⚠ 5.1 |
| $S(w)$ | końcowa ocena kandydata w korektorze | 6.4 (eq:corrector-score) | |
| $x_s$, $x_w$ | linia odczytana, linia z kandydatem $w$ | 6.4 | |
| $I$ | obraz linii | 6.4 | |
| $\lambda$ | waga częstości słowa | 6.4 | dodatek A |
| $\beta$ | waga oceny na obrazie | 6.4 | dodatek A |
| $\delta$ | próg przewagi nad odczytanym słowem | 6.4 | dodatek A |
| $\mu$ | próg przewagi nad drugim kandydatem | 6.4 | dodatek A |
| $L_{\min}$ | minimalna długość poprawianego słowa | dodatek A | |

## Konflikty do rozwiązania

- **$A$, $B$**: macierze LoRA w 2.5 i ramki w IoU w 5.2. Propozycja: ramki w 5.2 jako
  $b_p$ (predykcja) i $b_g$ (etykieta) albo $\hat{b}$ i $b$. Właściciel 5.2: Michał.
- **$g$**: etykieta linii $g_i$ w 5.1 i gradient $g_k$ w 6.2. Propozycja: etykieta jako
  $t_i$ (*transcription*) albo gradient jako $\nabla_k$. Do uzgodnienia: Marek, Michał.

## Zarezerwowane, jeszcze nieużywane

Symbole, które planujemy w sekcjach jeszcze nienapisanych (dopisujemy przed użyciem):

- 6.3: hiperparametry dostrajania Surya z LoRA (rank $r$ i $\alpha$ jak w 2.5).
- 5.4.2: bootstrap po grupach (liczba powtórzeń, poziom ufności).
