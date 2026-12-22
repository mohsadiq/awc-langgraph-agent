#!/bin/sh
set -e

# Build or refresh the document index. Re-running is safe: chunks are upserted by ID.
awc-agent ingest

exec chainlit run app/chainlit_app.py --host 0.0.0.0 --port 8000 --headless
