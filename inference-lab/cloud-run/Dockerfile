FROM python:3.12-slim AS cpu
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /lab
COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 && pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p experiments && useradd -m lab && chown -R lab models experiments
USER lab
CMD ["sh","-c","exec python -m uvicorn server:app --host 0.0.0.0 --port ${PORT:-8080} --limit-concurrency 16 --no-access-log"]
