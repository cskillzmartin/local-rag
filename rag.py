import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "docs")
TOP_K = int(os.getenv("TOP_K", "6"))

# ---- Generation client (OpenAI-compatible) ----
# If you prefer Azure OpenAI or another provider, adapt the client here.
from openai import OpenAI
client_llm = OpenAI(api_key=OPENAI_API_KEY)

embedder = SentenceTransformer(EMBED_MODEL)
store = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

def retrieve(query: str, k: int = TOP_K):
    qvec = embedder.encode(query).tolist()
    hits = store.search(collection_name=COLLECTION, query_vector=qvec, limit=k)
    return hits

def build_prompt(query: str, contexts: list[str]) -> str:
    joined = "\n\n".join([f"- {c}" for c in contexts])
    return (
        "Answer the user's question *using only the provided context*. "
        "If the answer is not contained in the context, say you don't have enough information.\n\n"
        f"Context:\n{joined}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )

def generate(prompt: str) -> str:
    resp = client_llm.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()

def rag_answer(query: str) -> str:
    hits = retrieve(query, TOP_K)
    contexts = [h.payload["text"] for h in hits]
    prompt = build_prompt(query, contexts)
    return generate(prompt)

if __name__ == "__main__":
    while True:
        q = input("\nRAG question (blank to exit): ").strip()
        if not q:
            break
        print("\n--- Answer ---")
        print(rag_answer(q))
