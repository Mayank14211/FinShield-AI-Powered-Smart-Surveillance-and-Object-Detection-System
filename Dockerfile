FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app
COPY requirements.lock .
RUN --mount=type=cache,target=/root/.cache/pip pip install --disable-pip-version-check --require-hashes -r requirements.lock && useradd --create-home finshield
COPY --chown=finshield:finshield finshield ./finshield
COPY --chown=finshield:finshield .streamlit ./.streamlit
COPY --chown=finshield:finshield tests ./tests
COPY --chown=finshield:finshield pytest.ini camera_probe.py ./
USER finshield
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s CMD python -c "from urllib.request import urlopen; urlopen('http://localhost:8501/_stcore/health',timeout=2).read()"
CMD ["streamlit", "run", "camera_probe.py", "--server.address=0.0.0.0"]
