FROM python:3.12-slim

# Install uv, then the exact package versions recorded in uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/app/.venv UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project
COPY server.py .

# Run as a regular user, not root.
RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["/app/.venv/bin/python", "server.py"]
