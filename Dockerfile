FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

RUN useradd -m -u 1000 user

USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app
RUN mkdir -p /app/cache
ENV HF_HOME=/app/cache

ENV PYTHONUNBUFFERED=1
ENV UV_SYSTEM_PYTHON=1

COPY --chown=user pyproject.toml .
RUN uv pip install --no-cache .

COPY --chown=user . .

ENV PYTHONPATH=/app/src

CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]