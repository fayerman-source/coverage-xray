#!/usr/bin/env bash
cd "$(dirname "$0")"
unset GEMINI_API_KEY  # ~/.bashrc exports an old free-tier key; the app reads its own .env
exec uvicorn app:app --workers 4 --host 0.0.0.0 --port "${PORT:-8000}"
