FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app
COPY requirements.lock .
RUN --mount=type=cache,target=/root/.cache/pip pip install --disable-pip-version-check --require-hashes -r requirements.lock && useradd --create-home finshield
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr=5.3.0-2 tesseract-ocr-eng=1:4.1.0-2 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:04f0e55c26f58d17145b36045780fe1250d5bd2187543e11568e5141d05b3262 --chmod=0444 https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx /app/build/yolov5n.onnx
RUN chmod 0755 /app/build && chmod 0444 /app/build/yolov5n.onnx
COPY --chown=finshield:finshield finshield ./finshield
COPY --chown=finshield:finshield .streamlit ./.streamlit
COPY --chown=finshield:finshield tests ./tests
COPY --chown=finshield:finshield pytest.ini camera_probe.py ./
USER finshield
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s CMD python -c "from urllib.request import urlopen; urlopen('http://localhost:8501/_stcore/health',timeout=2).read()"
CMD ["streamlit", "run", "camera_probe.py", "--server.address=0.0.0.0"]
