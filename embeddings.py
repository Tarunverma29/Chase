import google.generativeai as genai

# Configure Gemini API once here
genai.configure(api_key="AIzaSyDNpnFppPz6uCtOF_Jpe7XvrEyxL63W6ak")

EMBEDDING_MODEL = "models/embedding-001"

def embed_text(text: str):
    """Get embedding vector for given text using Gemini."""
    response = genai.embed_content(model=EMBEDDING_MODEL, content=text)
    return response["embedding"]

