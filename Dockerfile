FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt

COPY service/ ./service/
COPY artifacts/release.json ./artifacts/release.json
COPY artifacts/releases/ ./artifacts/releases/

RUN useradd --uid 10001 --create-home appuser

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["python", "-m", "uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
