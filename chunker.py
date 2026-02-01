def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50):
    """
    Splits text into chunks for embeddings.
    chunk_size = words per chunk
    overlap = repeated words to maintain context
    """
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

