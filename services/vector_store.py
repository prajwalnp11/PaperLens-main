import atexit
import os
import threading
import uuid
from qdrant_client import QdrantClient, models


_local_clients = {}
_local_clients_lock = threading.Lock()


def _get_local_client(path):
    """Reuse one local Qdrant client per storage path in this process."""
    absolute_path = os.path.abspath(path)
    with _local_clients_lock:
        client = _local_clients.get(absolute_path)
        if client is None:
            try:
                client = QdrantClient(path=absolute_path)
            except RuntimeError as exc:
                if "already accessed" in str(exc).lower():
                    raise RuntimeError(
                        "Another Streamlit process already has this local Qdrant storage open "
                        "(port 8501). Stop the older PaperLens process and restart one instance."
                    ) from exc
                raise
            _local_clients[absolute_path] = client
        return client


@atexit.register
def _close_local_clients():
    with _local_clients_lock:
        for client in _local_clients.values():
            close = getattr(client, "close", None)
            if close:
                try:
                    close()
                except Exception:
                    pass
        _local_clients.clear()


class Embedder:
    def __init__(self, name):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)
    def __call__(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).tolist()

class VectorStore:
    def __init__(self, embed, collection, url="", key="", path="data/qdrant", dim=384):
        self.embed, self.name = embed, collection
        if url: self.db = QdrantClient(url=url, api_key=key or None, timeout=60)
        elif path == ":memory:": self.db = QdrantClient(":memory:")
        else: self.db = _get_local_client(path)
        if not self.db.collection_exists(collection):
            self.db.create_collection(collection, vectors_config=models.VectorParams(
                size=dim, distance=models.Distance.COSINE))
        if url:  # required for filtering on Qdrant Cloud
            self.db.create_payload_index(collection, "doc_id", models.PayloadSchemaType.KEYWORD)

    def _filter(self, ids):
        return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(ids)))])

    def count(self, doc_id):
        return self.db.count(self.name, count_filter=self._filter([doc_id]), exact=True).count

    def add(self, chunks):
        """Returns False if this exact document is already fully stored."""
        if not chunks or self.count(chunks[0]["doc_id"]) >= len(chunks):
            return False
        for i in range(0, len(chunks), 64):
            batch = chunks[i:i + 64]
            vectors = self.embed([c["text"] for c in batch])
            self.db.upsert(self.name, points=[models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["doc_id"] + c["chunk_id"])),
                vector=v, payload=c) for c, v in zip(batch, vectors)])
        return True

    def search(self, query, doc_ids, k=5, min_score=0.0):
        if not doc_ids: return []
        res = self.db.query_points(self.name, query=self.embed([query])[0],
                                   query_filter=self._filter(doc_ids), limit=k, with_payload=True)
        return [{**p.payload, "score": p.score} for p in res.points if p.score >= min_score]
