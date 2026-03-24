# Build context is the repository root (see docker-compose.yml) so the benchmark
# package is available to run inside the container.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY apps/benchmark-ui/requirements.txt .
RUN pip install -r requirements.txt

COPY apps/benchmark-ui/app ./app
COPY benchmarks ./benchmarks

EXPOSE 8081
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8081"]
