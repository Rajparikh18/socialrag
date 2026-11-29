# ---------- Section 1: setup ----------
import hashlib
import json
import logging
import os
from importlib.metadata import version
from threading import Lock

from dotenv import load_dotenv
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models
from loader import load_posts

load_dotenv()

logger = logging.getLogger(__name__)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_SIZE = 384
COLLECTION = os.getenv("QDRANT_COLLECTION", "social").strip() or "social"
model = None
client = None
_model_lock = Lock()
_client_lock = Lock()
_index_lock = Lock()


def _get_model():
    global model
    with _model_lock:
        if model is None:
            cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or os.path.join(
                os.path.dirname(__file__), ".cache", "fastembed"
            )
            model = TextEmbedding(EMBEDDING_MODEL, cache_dir=cache_dir, threads=2)
        return model


def _get_client():
    global client
    with _client_lock:
        if client is None:
            url = os.getenv("QDRANT_URL", "").strip()
            if url:
                client = QdrantClient(
                    url=url, api_key=os.getenv("QDRANT_API_KEY") or None, timeout=15
                )
            else:
                client = QdrantClient(path="qdrant_db")
        return client


def close_client():
    global client
    with _client_lock:
        if client is not None:
            try:
                client.close()
            finally:
                client = None


def _ensure_type_index(database, payload_schema=None):
    existing = (payload_schema or {}).get("type")
    if existing is not None:
        if existing.data_type != models.PayloadSchemaType.KEYWORD:
            raise RuntimeError("The collection's 'type' payload index must use the keyword schema.")
        return
    database.create_payload_index(
        COLLECTION, field_name="type", field_schema=models.PayloadSchemaType.KEYWORD, wait=True
    )


def _collection_metadata(posts):
    dataset = json.dumps(posts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return {"socialrag": {
        "dataset_sha256": hashlib.sha256(dataset.encode("utf-8")).hexdigest(),
        "embedding_model": EMBEDDING_MODEL,
        "fastembed_version": version("fastembed"),
        "chunk_schema": 1,
    }}


# ---------- Section 2: building the chunks ----------
def build_chunks(posts):
    ids, docs, metas = [], [], []
    for p in posts:
        # one post = one chunk
        ids.append(p["id"])
        docs.append(p["text"] + " " + " ".join(p.get("hashtags", [])))
        metas.append({"type": "post", "post_id": p["id"], "likes": p["likes"],
                      "author": p["author"], "date": p["date"]})
        # each comment = its own chunk, linked back by post_id
        for c in p["comments"]:
            ids.append(c["id"])
            docs.append(c["text"])
            metas.append({"type": "comment", "post_id": p["id"], "likes": c["likes"],
                          "author": c["author"], "date": p["date"]})
    return ids, docs, metas


# ---------- Section 3: embedding and storing ----------
def index_posts(posts, force_reindex=False):
    force_reindex = force_reindex or os.getenv(
        "SOCIALRAG_FORCE_REINDEX", "false"
    ).strip().lower() == "true"
    with _index_lock:
        database = _get_client()
        exists = database.collection_exists(COLLECTION)
        metadata = _collection_metadata(posts)
        if exists and force_reindex and os.getenv("RENDER", "").lower() == "true":
            raise RuntimeError(
                "Do not force-reindex a live Render collection. Deploy with a new versioned "
                "QDRANT_COLLECTION instead; this keeps the previous deployment's index intact."
            )
        if exists and not force_reindex:
            info = database.get_collection(COLLECTION)
            vectors = info.config.params.vectors
            if (not isinstance(vectors, models.VectorParams) or vectors.size != VECTOR_SIZE
                    or vectors.distance != models.Distance.COSINE):
                raise RuntimeError(
                    "The existing collection must use 384-dimensional cosine vectors. "
                    "Use a new QDRANT_COLLECTION or explicitly force reindexing."
                )
            expected_chunks = sum(1 + len(post["comments"]) for post in posts)
            if database.count(COLLECTION, exact=True).count != expected_chunks:
                raise RuntimeError(
                    "The existing collection's chunk count does not match the dataset. "
                    "Use a new versioned QDRANT_COLLECTION."
                )
            if (info.config.metadata or {}).get("socialrag") != metadata["socialrag"]:
                raise RuntimeError(
                    "The existing collection has an unknown or different dataset/model manifest. "
                    "Use a new versioned QDRANT_COLLECTION, or explicitly reindex offline."
                )
            _ensure_type_index(database, info.payload_schema)
            logger.info("Reusing collection %s; indexing and model loading skipped", COLLECTION)
            return

        ids, docs, metas = build_chunks(posts)
        embedding_model = _get_model() if docs else None
        if exists:
            database.delete_collection(COLLECTION)
        database.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
            metadata=metadata,
        )
        try:
            _ensure_type_index(database)
            points = []
            indexed = 0
            embeddings = embedding_model.embed(docs, batch_size=64) if docs else []
            for n, vector in enumerate(embeddings):
                points.append(models.PointStruct(
                    id=n,
                    vector=vector.tolist(),
                    payload={**metas[n], "chunk_id": ids[n], "text": docs[n]},
                ))
                indexed += 1
                if len(points) == 64:
                    database.upsert(COLLECTION, points=points, wait=True)
                    points = []
            if points:
                database.upsert(COLLECTION, points=points, wait=True)
            if indexed != len(ids):
                raise RuntimeError("The embedding model did not produce one vector per chunk.")
        except Exception:
            # A failed first index must not be mistaken for a reusable, complete collection.
            try:
                database.delete_collection(COLLECTION)
            except Exception:
                logger.exception("Could not remove an incomplete collection")
            raise
        logger.info("Indexed %d chunks into %s", len(ids), COLLECTION)


# ---------- Section 4: semantic search ----------
def semantic_search(query, k=5, chunk_type="post"):
    if k <= 0:
        return []
    database = _get_client()
    if not database.collection_exists(COLLECTION):
        return []
    q = next(iter(_get_model().embed([query]))).tolist()

    flt = None
    if chunk_type:
        flt = models.Filter(must=[
            models.FieldCondition(key="type", match=models.MatchValue(value=chunk_type))
        ])

    hits = database.query_points(COLLECTION, query=q, limit=k, query_filter=flt).points
    return [
        {
            "id": h.payload["chunk_id"],
            "text": h.payload["text"],
            "post_id": h.payload["post_id"],
            "type": h.payload["type"],
            "score": round(h.score, 3),
        }
        for h in hits
    ]


# ---------- Section 5: test ----------
if __name__ == "__main__":
    try:
        posts = load_posts()
        index_posts(posts)
        for r in semantic_search("complaints about the company", k=3, chunk_type="post"):
            print(r["id"], r["score"], r["text"][:80])
    finally:
        close_client()
