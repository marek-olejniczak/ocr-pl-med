# Konspekt wkładu do pracy inżynierskiej — Jakub

## 2.7 Datasets and related systems — Jakub

Przegląd zbiorów pisma odręcznego, zwłaszcza polskojęzycznych i medycznych, oraz narzędzi anotacji i systemów OCR/HTR. Wskazanie różnic względem naszego rozwiązania.

## 4.1 Real data and annotation — Jakub

Źródła i charakterystyka danych oraz narzędzie do ręcznej i wspomaganej modelami anotacji. Kontrola jakości, wersjonowanie zbioru w DVC/DagsHub i krótkie studium działania automatycznych podpowiedzi.

## 4.2 Test sets — Jakub; Michał: struktura i podział

Jakub opisze źródła, zakres, korekty i wersjonowanie testsetów v1.2 i v1.3. Michał opisze strukturę zbiorów, podział danych i zabezpieczenia przed przenikaniem danych między treningiem a testem.

## 6.3 Fine-tuned recognizers — Jakub: TrOCR, w uzgodnieniu z Markiem

Przygotowanie danych i konfiguracja dwóch wariantów fine-tuningu TrOCR do rozpoznawania linii notatek medycznych i anatomicznych. Integracja wytrenowanych modeli z pomocnikiem anotacji.

## 7.3 OCR fine-tuning — Jakub: wyniki TrOCR, w uzgodnieniu z Markiem

Wyniki wstępnych testów i walidacji modeli TrOCR, analiza przebiegu treningów oraz ograniczenia porównania obu wariantów. Oddzielenie tych wyników od oceny na końcowych testsetach.

## 7.8 Limitations and negative results — wspólnie; Jakub: anotacja i modele pomocnicze

Problemy anotacji, segmentacji i rozpoznawania oraz nieudane próby wykorzystania modeli pomocniczych.

## 8.1 System architecture — Jakub

Architektura aplikacji Linia: React, FastAPI, SQLite, kolejka zadań i oddzielne usługi modeli. Integracja komponentów, lokalne przechowywanie danych i odtwarzalne uruchamianie przez Docker Compose.

## 8.2 Web application — Jakub

Przepływ pracy użytkownika: import dokumentu, wybór modeli, detekcja, rozpoznawanie, ręczna korekta i eksport. Ochrona ręcznych zmian oraz weryfikacja działania aplikacji testami API i interfejsu.

## 8.3 Deployment and runtime — Jakub

Konfiguracja i uruchamianie aplikacji oraz usług modeli w kontenerach, testy automatyczne, wymagania sprzętowe i czasy przetwarzania strony.