import os
from dotenv import load_dotenv
from litellm import embedding

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini/gemini-embedding-001")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1536"))


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate 1536-d embeddings for a batch of text chunks."""
    if not texts:
        return []
    resp = embedding(
        model=EMBEDDING_MODEL,
        input=texts,
        dimensions=EMBEDDING_DIM,
    )
    return [item["embedding"] for item in resp.data]


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
