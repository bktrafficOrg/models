FROM python:3.11-slim AS build

WORKDIR /build
ENV PATH="/opt/venv/bin:${PATH}" \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.txt .
RUN python -m venv /opt/venv \
    && grep -E '^torch([<>=!~]|$)' requirements.txt > /tmp/torch-requirements.txt || true \
    && if [ -s /tmp/torch-requirements.txt ]; then \
         pip install --no-cache-dir --no-compile \
           --index-url https://download.pytorch.org/whl/cpu \
           --extra-index-url https://pypi.org/simple \
           -r /tmp/torch-requirements.txt; \
       fi \
    && pip install --no-cache-dir --no-compile -r requirements.txt

COPY src ./fl_server/src
RUN python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. \
        fl_server/src/network/proto/fl_service.proto \
    && pip uninstall -y grpcio-tools pytest pytest-asyncio \
    && torch_dir=/opt/venv/lib/python3.11/site-packages/torch \
    && rm -rf "$torch_dir/test" "$torch_dir/include" \
    && find "$torch_dir/bin" -maxdepth 1 -type f \( -name 'test_*' -o -name '*Test' \) -delete \
    && python -m compileall -b fl_server/src \
    && find fl_server/src -name "*.py" -delete

FROM python:3.11-slim AS runtime

WORKDIR /app
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    CHECKPOINT_DIR=/app/checkpoints \
    FL_INITIAL_WEIGHTS_PATH=/app/assets/initial_model.pt \
    FL_CONFIG_PATH=/app/config/server.yaml

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/checkpoints /app/config \
    && chown -R appuser:appuser /app

COPY --from=build --chown=appuser:appuser /opt/venv /opt/venv
COPY --from=build --chown=appuser:appuser /build/fl_server/src ./fl_server/src

COPY assets/initial_model.pt /app/assets/initial_model.pt

USER appuser

EXPOSE 50051
CMD ["python", "-m", "fl_server.src.main"]