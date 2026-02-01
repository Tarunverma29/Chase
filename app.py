from pdf_loader import extract_text_from_pdf
from chunker import chunk_text
from vectorstore import build_faiss_index
from chatbot import ask_gemini

# List of PDFs you want to load
pdf_files = ["doc1.pdf"]

# Step 1: Extract & chunk
all_chunks = []
for pdf in pdf_files:
    text = extract_text_from_pdf(pdf)
    all_chunks.extend(chunk_text(text))

# Step 2: Build FAISS index
index, embeddings, chunks = build_faiss_index(all_chunks)

# Step 3: Test query
query = "What does the document say about AI regulation?"
print("Q:", query)
print("A:", ask_gemini(query, index, chunks))

