import faiss
import numpy as np
from embeddings import embed_text

def build_faiss_index(chunks):
    """Builds FAISS index from text chunks."""
    embeddings = [embed_text(chunk) for chunk in chunks]
    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype("float32"))
    return index, embeddings, chunks

def search_index(query: str, index, chunks, top_k: int = 3):
    """Search FAISS index for relevant chunks."""
    query_embedding = np.array([embed_text(query)]).astype("float32")
    distances, indices = index.search(query_embedding, top_k)
    return [chunks[i] for i in indices[0]]

