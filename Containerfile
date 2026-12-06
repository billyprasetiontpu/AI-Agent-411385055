FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    CLASSPREP_DB=/app/data/classprep.db \
    CLASSPREP_OUTPUT=/app/output

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY data/ data/
COPY tests/ tests/
COPY experiments/ experiments/
COPY pytest.ini .

# Build the jieba cache at build time so the first request is fast
RUN python -c "import jieba; jieba.initialize()"

EXPOSE 8501
# Default: web page. LLM_BASE_URL / LLM_API_KEY / LLM_MODEL are passed with `podman run -e`.
CMD ["streamlit", "run", "src/classprep/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
