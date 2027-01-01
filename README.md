# PaperLens

PaperLens is a Streamlit research assistant that uploads PDF papers, retrieves relevant passages with vector search, generates grounded answers, and displays page-level citations.

## Features

- Multi-PDF upload and per-session paper selection
- Page-preserving text extraction and overlap chunking
- MiniLM embeddings stored in Qdrant
- Document-filtered semantic retrieval
- Cited chat answers and insufficient-evidence fallback
- Canonical and Unicode citation normalization
- Paper comparison and structured summaries
- Research-gap exploration
- Optional retrieval diagnostics

## Architecture

```mermaid
flowchart LR
    PDF[PDF upload] --> Extract[PyMuPDF extraction]
    Extract --> Chunk[Page-aware chunking]
    Chunk --> Embed[all-MiniLM-L6-v2]
    Embed --> Qdrant[(Qdrant)]
    Question[User question] --> Rewrite[Follow-up handling]
    Rewrite --> Search[Filtered vector search]
    Search --> Qdrant
    Qdrant --> Context[Retrieved context]
    Context --> Groq[Groq model]
    Groq --> Validate[Citation validation]
    Validate --> UI[Streamlit answer and evidence]
```

## Technology stack

- Python 3.11 or 3.12
- Streamlit
- PyMuPDF
- Sentence Transformers and `all-MiniLM-L6-v2`
- Qdrant
- Groq
- Pytest

## Project layout

- `app.py`: Streamlit interface and session state
- `config.py`: environment configuration
- `services/pdf_processor.py`: PDF extraction
- `services/chunking.py`: page-preserving chunking
- `services/vector_store.py`: embeddings and Qdrant operations
- `services/rag.py`: retrieval, prompting, and citation validation
- `services/llm_service.py`: Groq client
- `tests/test_app.py`: unit and integration-style tests
- `data/sample_paper.pdf`: optional synthetic sample
- `docker-compose.yml`: optional local Qdrant server

## Prerequisites

- Python 3.11 or 3.12
- A Groq API key
- Optional Docker for a local Qdrant server

## Environment setup

Copy the safe example file:

### Windows PowerShell

```powershell
Set-Location D:\paperlens
Copy-Item .env.example .env
```

### Linux

```bash
cd /path/to/paperlens
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env`. Never commit `.env` or paste credentials into source files.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | empty | Required Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq chat model |
| `QDRANT_URL` | empty | Leave empty for local storage; set URL for server/cloud |
| `QDRANT_API_KEY` | empty | Required for authenticated Qdrant |
| `QDRANT_COLLECTION_NAME` | `paperlens` | Qdrant collection name |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence Transformer model |
| `CHUNK_SIZE` | `900` | Maximum chunk size |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `TOP_K` | `5` | Initial passages per paper |
| `MIN_SCORE` | `0.1` | Initial similarity threshold |
| `MAX_FILE_MB` | `20` | Maximum PDF size |
| `DEBUG_MODE` | `false` | Enables retrieval debug by default |

## Local installation

### Windows

```powershell
Set-Location D:\paperlens
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

If script execution is disabled:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

### Linux

```bash
cd /path/to/paperlens
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Open the URL shown by Streamlit, normally `http://localhost:8501`.

## Qdrant configuration

### Local disk storage

Leave `QDRANT_URL` empty. PaperLens uses `data/qdrant` and creates one local client per process. Existing collections and embeddings are reused.

Only one local Qdrant client can open a storage directory at a time. Run one Streamlit instance and stop existing instances before restarting.

### Optional local Qdrant server

```bash
docker compose up -d
```

Set:

```env
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
```

The Docker volume is separate from `data/qdrant`.

### Qdrant Cloud

Set `QDRANT_URL` to the cluster URL and `QDRANT_API_KEY` to the cluster API key.

Changing the embedding model or chunk settings may require a separate collection because existing vectors are dimension- and chunk-dependent.

## Running tests

```bash
python -m pytest -q
```

Windows:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Real embedding-model tests are optional:

```bash
RUN_MODEL_TESTS=1 python -m pytest -q
```

## Retrieval debugging

Enable **Retrieval debug** in the Streamlit sidebar or set:

```env
DEBUG_MODE=true
```

The panel shows original and rewritten questions, initial and fallback retrieval, document IDs, names, pages, scores, passage text, final Groq context, raw response, and citation validation. API keys and environment secrets are never shown.

## Streamlit deployment

For Streamlit Community Cloud or another Streamlit host:

1. Use `app.py` as the entry point.
2. Configure `GROQ_API_KEY`, `GROQ_MODEL`, and optional Qdrant settings in Streamlit secrets.
3. Use an authenticated Qdrant server or Qdrant Cloud for deployed storage.
4. Do not upload `.env` or `data/qdrant`.

Example Streamlit secrets:

```toml
GROQ_API_KEY = "set-in-the-host-secret-manager"
GROQ_MODEL = "openai/gpt-oss-120b"
QDRANT_URL = "https://your-qdrant-cluster.example"
QDRANT_API_KEY = "set-in-the-host-secret-manager"
QDRANT_COLLECTION_NAME = "paperlens"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEBUG_MODE = "false"
```

Local `data/qdrant` storage is not portable to ephemeral hosted deployments.

## Security and privacy

- `.env`, `.streamlit/secrets.toml`, and local Qdrant storage are excluded from Git.
- Never commit API keys or credentials.
- Revoke a key immediately if it may have been exposed.
- Uploaded PDF vectors remain in the configured Qdrant collection.
- Do not upload confidential papers to a public deployment.

## Troubleshooting

- `GROQ_API_KEY is not set`: add the key to `.env` or host secrets.
- `Storage folder already accessed`: stop the older Streamlit process; only one local client should run.
- Scanned PDF rejected: run OCR first.
- Changed chunk or embedding settings: use a separate collection.
