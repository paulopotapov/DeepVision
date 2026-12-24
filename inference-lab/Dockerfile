FROM python:3.12-slim AS cpu
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /lab
COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 && pip install --no-cache-dir -r requirements.txt
COPY . .
# Recorded with every experiment. The image has no Git history of its own
ARG BIOVISION_COMMIT=
ENV BIOVISION_COMMIT=$BIOVISION_COMMIT
RUN useradd -m lab && chown -R lab models experiments
USER lab
CMD ["python","-m","uvicorn","server:app","--host","0.0.0.0","--port","8000"]
FROM cpu AS gpu
USER root
RUN pip uninstall -y torch onnxruntime && pip install --no-cache-dir torch==2.7.1 onnxruntime-gpu==1.22.0
USER lab
