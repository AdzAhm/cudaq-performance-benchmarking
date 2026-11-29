# CUDA-Q benchmark container.
#
# Build:      docker build -t cudaq-bench .
# Benchmark:  docker run --rm --gpus all -v "$PWD/data:/app/data" cudaq-bench
# Plots:      docker run --rm -v "$PWD/data:/app/data" -v "$PWD/reports:/app/reports" \
#               --entrypoint python3 cudaq-bench benchmarks/plot_results.py
# Dashboard:  docker run --rm -p 8501:8501 -v "$PWD/data:/app/data" --entrypoint streamlit \
#               cudaq-bench run dashboard/app.py --server.address=0.0.0.0

FROM nvidia/cuda:12.6.2-runtime-ubuntu24.04

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg

WORKDIR /app

# openmpi is only needed for MPI-distributed (mgpu) runs; kept so those work out of the box.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    openmpi-bin \
    libopenmpi-dev \
    openssh-client \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first so code changes don't invalidate this layer.
COPY requirements.txt /app/requirements.txt
RUN python3 -m pip install --no-cache-dir --break-system-packages -r requirements.txt

RUN useradd -m benchmark_user \
    && mkdir -p /app/data /app/reports \
    && chown -R benchmark_user:benchmark_user /app

COPY --chown=benchmark_user:benchmark_user config.yaml utils.py /app/
COPY --chown=benchmark_user:benchmark_user benchmarks/ /app/benchmarks/
COPY --chown=benchmark_user:benchmark_user dashboard/ /app/dashboard/

USER benchmark_user
EXPOSE 8501

ENTRYPOINT ["python3", "benchmarks/hybrid_scaling_test.py"]
CMD ["--config", "config.yaml"]
