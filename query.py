import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "docs")

model = SentenceTransformer(EMBED_MODEL)
client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

while True:
    q = input("\nQuery (blank to exit): ").strip()
    if not q:
        break
    qvec = model.encode(q).tolist()
    hits = client.search(collection_name=COLLECTION, query_vector=qvec, limit=5)
    for i, h in enumerate(hits, start=1):
        print(f"\n[{i}] score={h.score:.4f} source={h.payload.get('source')}")
        print(h.payload.get("text")[:400], "...")
