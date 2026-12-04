# DocSearch Service

Upload PDF, DOCX or TXT files, then search them by words, by meaning, or both.
Each user sees only their own documents.

## How it works

```
upload → saved to SeaweedFS → worker: extract (Docling) → chunk → embed → Qdrant
search → Qdrant (keyword + meaning) → reranker → best 5 chunks
```

| Service | Job |
|---|---|
| `api` | FastAPI: upload, status, search |
| `worker` / `beat` | Celery: ingests documents, requeues stuck ones |
| `postgres` | documents and their status |
| `qdrant` | chunk vectors |
| `seaweedfs` | original files and extracted text (S3) |
| `redis` | job queue and search caches |
| `keycloak` | login (JWT) |

## Quick start

```bash
cp .env.example .env
docker compose up -d --build     # first start downloads the models (a few minutes)
```

API docs: http://localhost:8000/docs. Get a token for the demo user:

```bash
curl -s http://localhost:8080/realms/docsearch/protocol/openid-connect/token \
  -d grant_type=password -d client_id=docsearch-cli \
  -d username=demo -d password=demo | jq -r .access_token
```

Send it as `Authorization: Bearer <token>`.

## Endpoints

All under `/api/v1/documents`:

| Endpoint | Does |
|---|---|
| `POST /upload` | upload files (field `files`); returns 202, ingestion runs in the worker |
| `GET /{id}/status` | `QUEUED` → `EXTRACTING` → … → `READY` (or `FAILED`) |
| `GET /search?query=...&type=hybrid` | `keyword`, `semantic` or `hybrid` (default); only `READY` documents |
| `GET /list`, `GET /{id}/metadata`, `DELETE /{id}` | list, details, delete |

`GET /health` and `GET /health/detailed` sit at the root.

## Commands

| Task | Command |
|---|---|
| Run tests | `uv run pytest` |
| Run slow tests (real models) | `uv run pytest -m slow` |
| Lint, format, type check | `uv run pre-commit run --all-files` |
| Evaluate search quality | `docker compose exec -e APP_LOG_FORMAT=console worker python -m scripts.evaluate_retrieval` (documents: `eval/SOURCES.md`) |
| Re-index with another model | `docker compose exec worker python -m scripts.reindex --model BAAI/bge-small-en-v1.5` |
| New migration | `uv run alembic revision --autogenerate -m "..."` |

## Configuration

Every setting is in `app/settings.py`; the field name is the env var name.
`.env.example` lists them with defaults. The ones you'll most likely touch:

| Setting | Default | Meaning |
|---|---|---|
| `EMBEDDING_DENSE_MODEL` | `BAAI/bge-base-en-v1.5` | meaning model (change it with `scripts.reindex`) |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | orders the final candidates |
| `RERANKER_CANDIDATES` / `RERANKER_TOP_K` | 20 / 5 | chunks the reranker reads / returns |
| `MMR_DUPLICATE_SIMILARITY` | 0.95 | at or above this, two chunks count as copies |
| `UPLOAD_MAX_FILE_SIZE_MB` / `UPLOAD_MAX_FILES` | 50 / 10 | upload limits |

## Project layout

```
app/
├── controllers/   HTTP only
├── services/      business logic (upload, ingestion, search, evaluation)
├── helpers/       reusable rules: chunking, embedding, reranking, MMR
├── clients/       Postgres, Redis, Qdrant, S3, Mongo connections
├── workers/       Celery app and tasks
├── db/            tables and queries
└── schemas/       request/ and response/ models
scripts/           evaluate_retrieval.py, reindex.py
eval/              evaluation documents and labelled questions
```

Responses always have the shape `{ "message", "payload", "status", "detail" }`.
`mongo` and `ollama` in `docker-compose.yml` are for upcoming features.
