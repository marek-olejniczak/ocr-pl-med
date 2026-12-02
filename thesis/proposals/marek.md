# Propozycja struktury pracy — Marek

Status: **propozycja do uzgodnienia** (nie wersja ostateczna). Język pracy: angielski.
Tytuły rozdziałów i sekcji po angielsku, opisy zakresu po polsku (robocze).
Autorzy: Marek, Michał, Tomasz, Jakub. Pominięte świadomie: Qwen3-VL/Ollama,
`licence_plates`, `noisy_synthetic_medical`, `messenger_data`.

Pole *Materiał* wskazuje, gdzie w repo leży surowiec. Pole *Autor?* to tylko sugestia
na podstawie historii commitów, do potwierdzenia w sekcji „Division of work”.

---

## 1. Introduction
- 1.1 Motivation — nieczytelne pismo lekarskie, błędy lekowe, cyfryzacja
- 1.2 Problem statement — polskie rękopisy medyczne: diakrytyki, OOV, skróty, nazwy leków
- 1.3 Constraints — RODO → brak autentycznych recept → dane syntetyczne i notatki studenckie
- 1.4 Objectives and scope — pipeline: preprocessing → line detection → OCR → postprocessing
- 1.5 Division of work (standard w pracach zespołowych; przy 4 autorach niezbędne)
- 1.6 Thesis structure

## 2. Literature review
Do uzupełnienia agentami (osobny krok). Materiał: `notes/vault/Prace_OCR.md`,
`Segmentacja_linii.md`, `postprocessing.md`, `Zbiory_danych.md`.
- 2.1 Handwritten text recognition: task and metrics (CER, WER, EMA)
- 2.2 Recognition architectures — CRNN/CTC, ViT seq2seq (TrOCR), PARSeq, Surya, VLM
- 2.3 Text line detection and segmentation — CNN, DETR, DBNet, Kraken, struck-out text
- 2.4 Synthetic data and writer adaptation — HWT, ScrabbleGAN, MetaWriter, PL-500k-synthetic
- 2.5 Parameter-efficient fine-tuning (LoRA)
- 2.6 OCR post-correction — noisy channel, lexicon, ByT5, LLM
- 2.7 Related work for Polish and medical text; available datasets (RxHandBD, PHCD, PG-HWLD, RPL)

## 3. Conceptual design
- 3.1 Requirements (functional, non-functional)
- 3.2 Pipeline overview and design decisions
- 3.3 Evaluation strategy (zbiór dev vs testset, co mierzymy i dlaczego)

## 4. Data
- 4.1 Real data — notatki anatomiczne, karty pacjenta, formularze; trudności (rysunki, kratka, nachodzące linie)
  - 4.1.1 Annotation tool and semi-automatic labelling — *Autor?* Jakub
  - 4.1.2 Dataset versioning (DVC, DagsHub), train/test layout, podział per strona
  - 4.1.3 Test sets: testset v1, v2, … (finalna numeracja do ustalenia) — *Autor?* Michał
- 4.2 Handwriting fonts — kroje z prawdziwego pisma (zbieranie od osób) + Google Fonts, dobór krojów
- 4.3 Synthetic data for line detection — generator formularzy (61 szablonów, COCO) — *Autor?* Tomasz
- 4.4 Synthetic data for OCR — generator linii, ewolucja v1→v5 napędzana analizą błędów — *Autor?* Tomasz
  - determinizm i parowanie zbiorów, karta pochodzenia, rejestr zbiorów
- 4.5 Handwritten page datasets (`hw-lines`) — *Autor?* Michał
- 4.6 Linguistic resources — RPL, PoliMorf, NKJP, listy medyczne

## 5. Evaluation methodology and infrastructure
- 5.1 OCR metrics and the benchmark harness (Docker/FastAPI, autorunner, `experiments.yaml`)
- 5.2 Line detection metrics (mAP, IoU, split/merge, line-count accuracy, ECE)
- 5.3 End-to-end evaluation
- 5.4 Statistical methodology — paired bootstrap, przedziały ufności, szum między ziarnami
- 5.5 Reproducibility — W&B, DVC, `GIT_COMMIT`, ograniczenia sprzętowe
- 5.6 Pitfall: synthetic validation loss anti-correlated with real CER

## 6. Models and methods
- 6.1 Zero-shot model landscape — modele grupowane wg architektury, opis krótki
- 6.2 Line detectors — YOLOv8/11, RT-DETR, Faster R-CNN, DBNet, Kraken, Surya-det; trening, HPO, preprocessing
- 6.3 Fine-tuned recognisers — opis szczegółowy
  - 6.3.1 Surya + LoRA
  - 6.3.2 PARSeq (docTR): 32×128 vs 32×512, pułapki biblioteki
  - 6.3.3 TrOCR
- 6.4 Postprocessing — model kanału, kandydaci z macierzy pomyłek, słownik, ocena kandydatów przez Suryę

## 7. Experiments and results
- 7.1 Zero-shot OCR benchmark (~12 modeli) i jego metodyka inżynieryjna
- 7.2 Line detection — porównanie rodzin, ablacja preprocessingu 2×2, ablacja round 2, porównanie z CRAFT/heurystyką
- 7.3 OCR fine-tuning — dobór datasetu (v2_200k), sweep HP bez zwycięzcy, PARSeq, TrOCR
- 7.4 Generator ablations (v2–v5)
- 7.5 Error analysis — pomyłki znakowe, wieloznakowe, diakrytyki, krótkie linie
- 7.6 Postprocessing results (testset v2: 0.0940 → 0.0773)
- 7.7 End-to-end pipeline results
- 7.8 Discussion and limitations (w tym: co nie zadziałało)

## 8. Application and stack
- 8.1 System architecture — usługi Docker/FastAPI, wybór modelu OCR
- 8.2 Web application — upload, preprocessing, detekcja, OCR, warstwa tekstu (SVG)
- 8.3 Deployment and runtime — GPU, zasoby, ograniczenia

## 9. Conclusions and future work
- GAN/diffusion do danych, adaptacja do autora, ByT5/LLM jako ranker

## Appendices
A. Hyperparameters · B. Benchmark details and full tables · C. Generator configuration

---

## Otwarte kwestie
1. Finalna numeracja testsetów (`testset vX`) i miejsce zbioru „handlabeled 2160 linii” (dev/validation).
2. Czy opis dotrenowanych modeli (6.3) i ich wyników (7.3) rozdzielać tak ostro, czy łączyć per model.
3. Podział autorstwa — do potwierdzenia przez każdego.
