import os
from dotenv import load_dotenv
load_dotenv()
def get(k, d=""): return os.getenv(k) or d
def settings():
    return dict(
        groq_key=get("GROQ_API_KEY"), groq_model=get("GROQ_MODEL", "openai/gpt-oss-120b"),
        qdrant_url=get("QDRANT_URL"), qdrant_key=get("QDRANT_API_KEY"),
        collection=get("QDRANT_COLLECTION_NAME", "paperlens"),
        embed_model=get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        chunk_size=int(get("CHUNK_SIZE", "900")), overlap=int(get("CHUNK_OVERLAP", "150")),
        top_k=int(get("TOP_K", "5")), min_score=float(get("MIN_SCORE", "0.1")),
        max_mb=int(get("MAX_FILE_MB", "20")),
        debug_mode=get("DEBUG_MODE", "false").lower() in ("1", "true", "yes", "on"))
