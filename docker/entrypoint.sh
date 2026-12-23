#!/bin/sh
set -e

# Update the document index. Unchanged documents are skipped.
code=0
awc-docs-pipeline || code=$?

# Exit code 3: search on the new index missed too many questions, so it wasn't published.
if [ "$code" -eq 3 ] && [ -f "$CHROMA_DIR/chroma.sqlite3" ]; then
    echo "WARNING: the new document index was rejected. Starting on the previous one." >&2
elif [ "$code" -eq 3 ]; then
    echo "ERROR: the document index was rejected and there is no previous one to use." >&2
    exit "$code"
elif [ "$code" -ne 0 ]; then
    echo "ERROR: could not update the document index." >&2
    exit "$code"
fi

exec chainlit run app/chainlit_app.py --host 0.0.0.0 --port 8000 --headless
