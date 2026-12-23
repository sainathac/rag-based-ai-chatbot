# stage 1 — build the React frontend
FROM node:22-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# stage 2 — Python API + static files
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir \
    fastapi uvicorn httpx \
    chromadb langchain-chroma langchain-ollama langchain-community langchain-text-splitters \
    langchain-anthropic langgraph
COPY main.py backend.py ./
COPY chroma/ ./chroma/
COPY --from=web /web/dist ./static
EXPOSE 8000
CMD ["uvicorn", "backend:app", "--host", "0.0.0.0", "--port", "8000"]
