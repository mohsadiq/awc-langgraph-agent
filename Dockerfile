FROM python:3.11-slim-bookworm

# Microsoft ODBC Driver 18 (used by sqlguard-mcp to reach SQL Server) and git (to install
# sqlguard-mcp from GitHub).
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl gnupg ca-certificates git unixodbc \
    && curl -fsSL https://packages.microsoft.com/keys/microsoft.asc \
        | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
    && curl -fsSL https://packages.microsoft.com/config/debian/12/prod.list \
        > /etc/apt/sources.list.d/mssql-release.list \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y --no-install-recommends msodbcsql18 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.10.6 /uv /uvx /usr/local/bin/

# sqlguard-mcp in its own environment, pinned to a commit so the demo can't change under us.
ARG SQLGUARD_REF=75802282af1fc26c5c57af5e31267fbab64cf07d
ENV UV_TOOL_DIR=/opt/uv-tools UV_TOOL_BIN_DIR=/usr/local/bin
RUN uv tool install "git+https://github.com/mohsadiq/sqlguard-mcp@${SQLGUARD_REF}"

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:${PATH}"

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY app ./app
COPY data ./data
COPY evals/retrieval.jsonl ./evals/
COPY .chainlit ./.chainlit
COPY chainlit.md ./
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN uv sync --frozen --no-dev

# The app user only owns what is written at runtime: /data, and Chainlit's upload and
# translation folders.
RUN useradd --create-home --uid 1000 awc \
    && mkdir -p /data /app/.files /app/.chainlit/translations \
    && chown awc /data /app/.files /app/.chainlit /app/.chainlit/translations
USER awc

# Writable state lives in /data (a volume), not in the image.
ENV CHROMA_DIR=/data/chroma \
    REPORTS_DIR=/data/reports \
    CHECKPOINT_DB=/data/checkpoints.db \
    ACTIONS_LOG=/data/actions.jsonl \
    GUARD_LOG=/data/guard.jsonl \
    SQLGUARD_AUDIT_LOG=/data/audit.jsonl \
    SQLGUARD_COMMAND=sqlguard-mcp

EXPOSE 8000
ENTRYPOINT ["entrypoint.sh"]
