# One image: FastAPI serves the API and the compiled React app.
FROM node:22-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 STATIC_DIR=/app/static
WORKDIR /app
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/api ./api
COPY backend/src ./src
COPY backend/prompts ./prompts
COPY backend/data ./data
COPY --from=frontend /build/dist ./static
RUN useradd --system app
USER app
# A single worker: the usage limits are kept in memory.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
