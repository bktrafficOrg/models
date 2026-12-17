FROM python:3.10-slim AS build

WORKDIR /build
ENV PATH="/opt/venv/bin:${PATH}" \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.txt .
RUN python -m venv /opt/venv \
    && pip install --no-cache-dir --upgrade pip \
    && sed -n '/^torch==/p' requirements.txt > /tmp/torch-requirements.txt \
    && pip install --no-cache-dir --no-compile \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple -r /tmp/torch-requirements.txt \
    && pip install --no-cache-dir --no-compile -r requirements.txt

COPY src ./edge_agent/src
RUN python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. \
        edge_agent/src/network/proto/fl_service.proto \
    && pip uninstall -y grpcio-tools pytest pytest-asyncio \
    && torch_dir=/opt/venv/lib/python3.10/site-packages/torch \
    && rm -rf "$torch_dir/test" "$torch_dir/include" \
    && find "$torch_dir/bin" -maxdepth 1 -type f \( -name 'test_*' -o -name '*Test' \) -delete \
    && python -m compileall -b edge_agent/src \
    && find edge_agent/src -name "*.py" -delete

FROM python:3.10-slim AS runtime
WORKDIR /app
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    EDGE_CONFIG_PATH=/app/config/settings.yaml

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data /app/config \
    && chown -R appuser:appuser /app

COPY --from=build --chown=appuser:appuser /opt/venv /opt/venv
COPY --from=build --chown=appuser:appuser /build/edge_agent/src ./edge_agent/src

USER appuser

CMD ["python", "-m", "edge_agent.src.main"]