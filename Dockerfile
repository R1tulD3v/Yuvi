# One command:  docker build -t voiceguard . && docker run --rm voiceguard
# Default CMD runs the full 100k-call demo (train -> generate -> audit -> evaluate) and prints the report.
FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app
COPY requirements.lock requirements-llm.lock ./
ARG WITH_LLM=0
RUN pip install --no-deps -r requirements.lock \
 && if [ "$WITH_LLM" = "1" ]; then pip install --no-deps -r requirements-llm.lock; fi \
 && pip check

COPY pyproject.toml ./
COPY config ./config
COPY schemas ./schemas
COPY src ./src
COPY tests ./tests

RUN useradd --create-home --uid 10001 vg && mkdir -p /app/work && chown -R vg /app/work
USER vg

EXPOSE 8000
ENTRYPOINT ["python", "-m", "voiceguard"]
CMD ["demo", "--workdir", "/app/work", "--reports", "/app/work/reports"]
