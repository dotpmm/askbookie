FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

RUN useradd -m -u 1000 user

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV UV_SYSTEM_PYTHON=1

COPY pyproject.toml .
RUN uv pip install --no-cache .

RUN mkdir -p /app/cache && chown -R user:user /app
ENV HF_HOME=/app/cache

USER user
ENV PATH="/home/user/.local/bin:$PATH"

COPY --chown=user . .

ENV PYTHONPATH=/app/src

CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]