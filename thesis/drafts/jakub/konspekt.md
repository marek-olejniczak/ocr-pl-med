# Outline of Jakub's contribution to the thesis

## 2.7 Datasets and related systems — Jakub

A review of handwriting datasets, especially Polish-language and medical ones, and of annotation tools and OCR/HTR systems. We point out how they differ from our solution.

## 4.1 Real data and annotation — Jakub

The sources and characteristics of the data, and the tool for manual and model-assisted annotation. Quality control, dataset versioning with DVC/DagsHub, and a short study of how well the automatic suggestions work.

## 4.2 Test sets — Jakub; Michał: layout and split

Jakub describes the sources, scope, corrections, and versioning of testset v1.2 and testset v1.3. Michał describes the layout of the sets, the data split, and the safeguards against leakage between training and test data.

## 6.3 Fine-tuned recognizers — Jakub: TrOCR, in agreement with Marek

Data preparation and configuration of two TrOCR fine-tuning variants for recognizing text lines from medical and anatomical notes. Integration of the trained models with the annotation assistant.

## 7.3 OCR fine-tuning — Jakub: TrOCR results, in agreement with Marek

Results of the initial tests and validation of the TrOCR models, an analysis of the training runs, and the limits of comparing the two variants. These results are kept separate from the evaluation on the final testsets.

## 7.8 Limitations and negative results — shared; Jakub: annotation and auxiliary models

Problems with annotation, line detection, and recognition, and the failed attempts to use auxiliary models.

## 8.1 System architecture — Jakub

The architecture of the Linia application: React, FastAPI, SQLite, a job queue, and separate model services. Component integration, local data storage, and reproducible startup with Docker Compose.

## 8.2 Web application — Jakub

The user workflow: document import, model selection, detection, recognition, manual correction, and export. Protection of manual edits and verification of the application with API and UI tests.

## 8.3 Deployment and runtime — Jakub

Configuration and startup of the application and model services in containers, automated tests, hardware requirements, and per-page processing times.