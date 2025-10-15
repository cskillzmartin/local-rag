import os, glob, re, uuid
from dataclasses import dataclass
from typing import Iterable, List

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "docs")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

@dataclass
class DocChunk:
    text: str
    source: str

def read_txt_md(path: str) -> str:
    return open(path, "r", encoding="utf-8", errors="ignore").read()

def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = []
    for p in reader.pages:
        pages.append(p.extract_text() or "")
    return "\n".join(pages)

def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    tokens = text.split()
    chunks = []
    i = 0
    while i < len(tokens):
        chunk = tokens[i:i+size]
        chunks.append(" ".join(chunk))
        i += size - overlap
    return chunks

def load_docs(data_dir="data") -> Iterable[DocChunk]:
    for path in glob.glob(os.path.join(data_dir, "**", "*"), recursive=True):
        if os.path.isdir(path):
            continue
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext in [".txt", ".md"]:
                raw = read_txt_md(path)
            elif ext == ".pdf":
                raw = read_pdf(path)
            else:
                continue
            text = normalize_ws(raw)
            if not text:
                continue
            for c in chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP):
                yield DocChunk(text=c, source=os.path.basename(path))
        except Exception as e:
            print(f"Skip {path}: {e}")

def main():
    print("Loading embedding model...")
    model = SentenceTransformer(EMBED_MODEL)
    dim = model.get_sentence_embedding_dimension()
    print(f"Model: {EMBED_MODEL} | Dim: {dim}")

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    # (Re)create collection
    print(f"Creating collection '{COLLECTION}'...")
    client.recreate_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    points = []
    batch = 512
    count = 0

    print("Indexing...")
    for doc in load_docs("data"):
        vec = model.encode(doc.text).tolist()
        pid = str(uuid.uuid4())
        points.append(PointStruct(
            id=pid,
            vector=vec,
            payload={"text": doc.text, "source": doc.source}
        ))
        if len(points) >= batch:
            client.upsert(collection_name=COLLECTION, points=points)
            count += len(points)
            print(f"Upserted {count} chunks")
            points = []

    if points:
        client.upsert(collection_name=COLLECTION, points=points)
        count += len(points)
        print(f"Upserted {count} chunks total.")

    print("Done.")

if __name__ == "__main__":
    main()
