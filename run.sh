#!/usr/bin/env bash
cd "$(dirname "$0")"
exec uvicorn app:app --workers 4 --host 0.0.0.0 --port "${PORT:-8000}"
