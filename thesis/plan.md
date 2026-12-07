# Plan pisania: kto co opisuje

Robocza propozycja do potwierdzenia przez każdego autora. Rozpisane hasłowo, bez wiązania rąk:
sekcje można dzielić na podsekcje, a zakresy korygować. Nagłówki `% OWNER:` w plikach
`chapters/*/*.tex` kopiują ten plan; **źródłem prawdy jest ten plik**, przy zmianie
poprawiamy oba miejsca.

## Legenda
- **(?)**: wątek wątpliwy lub do ustalenia, czy w ogóle i jak szczegółowo go opisujemy.
- **TBD**: autor sekcji jeszcze nieustalony.
- **(opt.)**: wkład opcjonalny, jeśli autor będzie miał materiał i czas.

## Zasady podziału
- Każdy autor ma sekcje w co najmniej trzech rozdziałach. Nikt nie opisuje całego swojego
  wkładu w jednym miejscu: dane idą do rozdziału 4, metoda do 6, wyniki do 7, narzędzia
  i infrastruktura do 5 lub 8.
- Sekcja ma jednego autora głównego. Gdy ktoś inny wnosi część (np. TrOCR, opcjonalnie
  treningi Tomasza), dopisuje podsekcję w sekcji autora głównego.
- Gdy kilka osób robiło ten sam typ pracy, pierwszeństwo ma autor głównego kodu lub
  głównego zbioru. Reszta dopisuje akapit lub podsekcję.
- Kod, który ktoś tylko uruchamiał (np. trening LoRA na własnych zbiorach), opisujemy
  z podaniem autora kodu w sekcji *Division of work*.

## Podział sekcji
| Chapter / section | Owner | Scope |
|---|---|---|
| **1. Introduction** | | |
| 1.1 Motivation | All | Illegible handwriting in medical records, medication errors, digitization. |
| 1.2 Problem statement | All | Polish handwriting: diacritics, out-of-vocabulary words, abbreviations, drug names; why this is hard. |
| 1.3 Objectives and scope | All | GDPR constraint (no authentic prescriptions) and its consequences. Goal paragraph required by the faculty: 'The aim of this thesis is ...'. Scope of the pipeline. |
| 1.4 Division of work | All | One paragraph per author (bold name, concrete components), then tasks done jointly. Mention who wrote the training code of models that others only ran. |
| 1.5 Thesis structure | All | 'The remainder of this thesis is organized as follows ...' - one or two sentences per chapter. Write last. |
| **2. Background and related work** | | |
| 2.1 Handwritten text recognition and metrics | All | The HTR task; CER, WER, exact match; line vs. page level. |
| 2.2 Recognition architectures | Marek | CRNN/CTC, ViT encoder-decoder (TrOCR), PARSeq, Surya, vision-language models. Short. |
| 2.3 Text line detection and segmentation | Michał | CNN and transformer detectors, DBNet, Kraken, struck-out text. |
| 2.4 Synthetic data and writer adaptation | Tomasz | Synthetic handwriting (font-based, GAN-based), domain gap, writer adaptation, Polish synthetic HTR work. |
| 2.5 Parameter-efficient fine-tuning | Marek | LoRA and why it fits our data and compute budget. |
| 2.6 OCR post-correction | Marek | Noisy channel, lexicon constraints, ByT5, LLM correction, medical-name catalogues. |
| 2.7 Datasets and related systems | Jakub | Public handwriting and medical datasets (RxHandBD, PHCD, PG-HWLD, RPL), existing annotation tools and related OCR systems. |
| **3. Problem analysis and design** | | |
| 3.1 Requirements | Jakub | Functional and non-functional requirements of the whole system. |
| 3.2 Pipeline overview | Michał | Preprocessing, line detection, line recognition, post-processing; interfaces between stages. |
| 3.3 Design decisions | Marek | Why line-level recognition, why synthetic data, why these model families. Link to later chapters. |
| **4. Data** | | |
| 4.1 Real data and annotation | Jakub | Source documents, annotation tool, semi-automatic labeling, (?) data versioning (DVC), depth to be agreed. Include the table of all datasets: source, pages, lines, role, who uses it. |
| 4.2 Test sets | Jakub & Michał | Jakub: how testset vX (v1.2, v1.3) were built, labeled, corrected and versioned. Michał: train/test layout, splitting per page, leakage safeguards. Naming of dev set vs. testsets: see plan.md. |
| 4.3 Handwriting fonts | Tomasz | Fonts created from real people's handwriting (collected by the whole team) and fonts selected from public sources; selection criteria. |
| 4.4 Synthetic data for line detection | Tomasz | Form-filling generator, templates, paper artifacts, COCO output. |
| 4.5 Synthetic data for OCR | Tomasz | Line generator, its versions, determinism, dataset provenance and registry. |
| 4.6 Handwritten page data | Michał | Handwritten full-page data mixed with documents for detection training. |
| 4.7 Linguistic resources | Marek | Dictionaries and corpora: PoliMorf, NKJP, drug registry, medical lists. |
| **5. Evaluation methodology** | | |
| 5.1 Text recognition metrics | Marek | OCR metrics (CER, WER, exact and near-perfect match, edit distance), normalization, per-line vs. per-source aggregation. |
| 5.2 Line detection metrics | Michał | mAP, IoU, split/merge rates, calibration; coverage vs. 1:1 matching. |
| 5.3 End-to-end evaluation | Michał | Page-level ground truth, document-level metrics, detection-recognition interplay. |
| 5.4 Statistical methodology | Tomasz (5.4.1); Marek (5.4.2) | 5.4.1 Line-level comparisons (Tomasz): paired bootstrap over lines, confidence intervals, seed noise, ablation design. 5.4.2 Group-level comparisons and significance tests (Marek): paired bootstrap over groups (notebook, author), permutation test, sign test. |
| 5.5 Reproducibility and infrastructure | Michał (5.5.1); Marek (5.5.2) | 5.5.1 Line detection benchmark (Michał); 5.5.2 Text recognition benchmark (Marek): containerized model services, automated runner, saved outputs. Containers, experiment tracking, hardware constraints, pitfalls such as synthetic validation loss vs. real CER. (?) Data versioning (DVC): in detail or only mentioned; if in detail, Jakub, Tomasz and Michał contribute parts. |
| **6. Models and methods** | | |
| 6.1 Zero-shot models | Marek | Models grouped by architecture; short descriptions. |
| 6.2 Line detectors | Michał | YOLO, RT-DETR, Faster R-CNN, Kraken, Surya detection; training setup, preprocessing, HPO. |
| 6.3 Fine-tuned recognizers | Marek | Detailed: Surya + LoRA, PARSeq (input size, library pitfalls); Jakub adds TrOCR. |
| 6.4 Post-processing | Marek | Candidate generation from the confusion matrix, dictionary, ranking, scoring of candidates by the recognizer. |
| **7. Experiments and results** | | |
| 7.1 Zero-shot OCR benchmark | Marek | ~12 models, methodology, results, what was dropped and why. |
| 7.2 Line detection | Michał | Model-family comparison, preprocessing ablation, HPO. |
| 7.3 OCR fine-tuning | Marek | Dataset selection, hyperparameter sweep, PARSeq; Jakub adds TrOCR; (opt.) Tomasz adds a part on the many training runs he performed. |
| 7.4 Synthetic data: generator versions and ablations | Tomasz | Main results table of Generator v1-v5 adapters on the final testset (notes and patient cards reported separately), ablations of augmentation families, robustness control set. Section 7.3 refers here for generator-version results. |
| 7.5 Error analysis | Marek | Character and multi-character confusions, diacritics, error dependence on line length; (opt.) Tomasz adds confusions across adapters and generator versions. |
| 7.6 Post-processing results | Marek | Results on the testsets, ablations, risks of correcting rare valid words. |
| 7.7 End-to-end results | Michał | Whole pipeline vs. page-level ground truth. |
| 7.8 Limitations and negative results | All | Each author: what did not work and what remains unverified. |
| **8. Application** | | |
| 8.1 System architecture | Jakub | Architecture of the Linia application: backend, database, job queue, integration with model services. |
| 8.2 Web application | Jakub | User workflow: import, model selection, detection, recognition, manual correction, export; tests. |
| 8.3 Deployment and runtime | Jakub | Configuration, containers, automated tests, hardware, latency, resource use. |
| **9. Conclusions and future work** | | |
| 9.1 Summary | All | Main results against the objectives from Chapter 1. |
| 9.2 Future work | All | Generative synthesis, writer adaptation, learned correction. |
| **Appendices** | | |
| A. Hyperparameters | All | Training configurations of every fine-tuned model. |
| B. Full result tables | All | Complete tables referenced from Chapters 6-7. |

## Wątki każdego autora (hasłowo)
Surowiec do przepisania leży m.in. w `thesis/material/` (szkice po polsku), `notes/vault/`
oraz w README modułów (`benchmark/`, `line_benchmark/`, `e2e_benchmark/`, `app/`, `training/`).

**Marek**
- Przegląd literatury o rozpoznawaniu, LoRA i post-korekcie, decyzje projektowe.
- Benchmark zero-shot (~12 modeli) i jego harness; metryki OCR.
- Opis LoRA i Surya + LoRA (ablacja datasetów, sweep hiperparametrów), PARSeq, zasoby językowe.
- Analiza pomyłek, postprocessing i jego wyniki.

**Michał**
- Przegląd detekcji linii, pipeline, układ `train/`/`test/` i podział zbiorów testowych (część 4.2), dane pism odręcznych (`hw-lines`).
- Benchmark detekcji linii (modele, preprocessing, HPO, ablacje), metryki detekcji, e2e.
- Infrastruktura (kontenery, śledzenie eksperymentów).

**Tomasz**
- Dane syntetyczne w przeglądzie, kroje pisma, generator formularzy i generator linii (v1–v5).
- Ablacje danych, zbiór kontrolny odporności.
- (opt.) Część o wielu treningach w eksperymentach z fine-tuningu, część analizy pomyłek po wersjach generatora.
- Statystyka porównań (5.4.1): bootstrap parowany po liniach, przedziały ufności, szum ziaren, plan ablacji.

**Jakub**
- Przegląd zbiorów i systemów pokrewnych, wymagania (3.1), dane rzeczywiste, narzędzie do etykietowania, DVC.
- Zbiory testowe v1.2 i v1.3 (główny autor 4.2).
- TrOCR (6.3, 7.3).
- Aplikacja Linia (cały rozdział 8).
- Część *Limitations and negative results* o anotacji i modelach pomocniczych.
- (?) DVC: czy opisujemy szczegółowo, czy tylko wspominamy.
- Konspekt sekcji: `thesis/drafts/jakub/konspekt.md`.

**Wspólnie:** wstęp (1.1–1.3, 1.5), zadanie i metryki (2.1), *Division of work* (każdy swój akapit), *Limitations and negative results*,
podsumowanie, dodatki, krój pisma (pismo zebrał cały zespół).

## Kolizje i ustalenia
- **Detektory:** sekcje o detektorach (6.2, 7.2) i metrykach detekcji (5.2) w całości Michała. Wczesne porównanie detektorów (CRAFT, heurystyka) pomijamy.
- **Analiza błędów (7.5):** Marek, opcjonalnie część Tomasza. Błędy kadrowania pomijamy.
- **LoRA:** opis (2.5, 6.3) pisze Marek. Tomasz opcjonalnie dopisuje w 7.3 część o treningach, które uruchamiał.
- **Statystyka (5.4):** dwa podrozdziały: 5.4.1 Tomasz (bootstrap parowany po liniach, przedziały ufności, szum ziaren, plan ablacji) i 5.4.2 Marek (bootstrap po grupach, test permutacyjny, test znaków).
- **Aplikacja (rozdz. 8):** w całości Jakub (Linia).
- **Zbiory testowe (4.2):** Jakub (v1.2, v1.3) i Michał (układ i podział).
- **DVC (4.1, 5.5):** (?) do ustalenia, czy opisujemy szczegółowo; jeśli tak, Jakub (migracja i wersjonowanie), Tomasz (publikacja zbiorów, pliki powyżej 1 GiB), Michał (układ `train/`/`test/`).

## Do ustalenia
- Nazwy zbiorów: `testset vX` (zbiory rzeczywiste do oceny) oraz zbiór roboczy ręcznie
  oznaczonych linii (część robocza i zamrożona). Do rozstrzygnięcia przez Michała
  i Tomasza; do czasu decyzji sekcja 4.1 zawiera tabelę wszystkich zbiorów z opisem roli.
- 7.3: czy dodajemy (opt.) akapit i małą tabelę o modelu pomocniczym podpowiadającym
  transkrypcje w narzędziu do etykietowania (dopisane w Overleafie jako punkt zarysu).
- Pominięte wątki (poza zakresem pracy): Qwen3-VL przez Ollama, zbiory `licence_plates`,
  `noisy_synthetic_medical`, gałąź `messenger_data`.
