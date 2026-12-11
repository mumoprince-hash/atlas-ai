#!/bin/sh
set -e

# Build frontend with runtime env vars (Vite bakes VITE_* at build time)
if [ -d "/app/src/atlas/application/frontend" ]; then
  echo "Building frontend..."
  cd /app/src/atlas/application/frontend
  npm run build
  cd /app
fi

echo "Starting API..."
exec uvicorn atlas.application.api:app --host 0.0.0.0 --port ${PORT:-8000}
