FROM nikolaik/python-nodejs:python3.12-nodejs20-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src
ENV PORT=8000

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY docs ./docs

# Install frontend deps (build happens at container start so runtime env vars are baked into Vite)
WORKDIR /app/src/atlas/application/frontend
RUN npm ci

WORKDIR /app

EXPOSE 8000

COPY docker-entrypoint.sh /app/docker-entrypoint.sh
RUN chmod +x /app/docker-entrypoint.sh

CMD ["/app/docker-entrypoint.sh"]
