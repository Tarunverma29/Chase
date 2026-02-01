import google.generativeai as genai
from vectorstore import search_index

genai.configure(api_key="gemini_api")

def ask_gemini(query: str, index, chunks):
    """Query Gemini with context retrieved from FAISS index."""
    retrieved_chunks = search_index(query, index, chunks)
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
    You are a helpful assistant. Use the following context to answer:

    Context:
    {context}

    Question: {query}
    """

    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text

