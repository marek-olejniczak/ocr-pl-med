"""Fake model services for the end-to-end test. NOT a real model.

One small FastAPI app that answers like both of the team's services:
the detector (/ready, /load, /detect) and an OCR service (/predict_batch).
It always finds the same two lines and "reads" them as "linia 1", "linia 2".

Run: python -m uvicorn fake_models:app --port 8199   (from this folder)
"""

from fastapi import FastAPI

app = FastAPI()
state = {"loaded": False}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    return {"ready": state["loaded"]}


@app.post("/load")
def load():
    state["loaded"] = True
    return {"status": "loaded"}


@app.post("/detect")
def detect(payload: dict):
    # two boxes inside the sample page (600 x 400 px)
    return {"lines": [
        {"bbox": [40, 60, 420, 50], "score": 0.9},
        {"bbox": [40, 180, 420, 50], "score": 0.8},
    ]}


@app.post("/predict_batch")
def predict_batch(payload: dict):
    texts = []
    for index in range(len(payload["images_base64"])):
        texts.append(f"linia {index + 1}")
    return {"texts": texts}
