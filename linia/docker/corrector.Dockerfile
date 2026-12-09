# Correction after OCR: Marek's ocr-postprocess package, static mode (CPU only).
# Build context: ocr-app/. The dictionaries are downloaded while the image is
# built (ocr-postprocess setup), so the running container works offline.

FROM python:3.12-slim
WORKDIR /app
COPY postprocessing/package /tmp/ocr-postprocess
RUN pip install --no-cache-dir /tmp/ocr-postprocess && rm -rf /tmp/ocr-postprocess
ENV PP_CACHE=/opt/pp-cache PYTHONUNBUFFERED=1
# a second try: the dictionary servers are sometimes slow
RUN ocr-postprocess setup || ocr-postprocess setup
COPY linia/docker/corrector_serve.py /app/corrector_serve.py
RUN useradd --uid 10001 --create-home corrector
USER corrector
EXPOSE 5056
CMD ["python", "/app/corrector_serve.py"]
