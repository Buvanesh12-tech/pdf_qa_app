import streamlit as st
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from openai import OpenAI
import os

# OpenRouter client (uses OPENAI_API_KEY env var)
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

st.set_page_config(page_title="PDF Q&A Bot", layout="centered")
st.title("📄 Smart PDF Question Answering Bot")

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

def extract_text(pdf):
    reader = PdfReader(pdf)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def chunk_text(text, size=400):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    text = extract_text(uploaded_file)
    chunks = chunk_text(text)

    embeddings = embed_model.encode(chunks)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))

    question = st.text_input("Ask a question:")

    if st.button("Get Answer"):
        if not os.getenv("OPENAI_API_KEY"):
            st.error("OPENAI_API_KEY not set.")
        elif question:
            q_emb = embed_model.encode([question])
            _, I = index.search(np.array(q_emb), k=3)

            relevant_chunks = "\n".join([chunks[i] for i in I[0]])

            prompt = f"""
            Use ONLY the context below to answer.
            If not found, say "Not found in document".

            Context:
            {relevant_chunks}

            Question:
            {question}
            """

            response = client.chat.completions.create(
                model="openai/gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )

            st.success(response.choices[0].message.content.strip())
        else:
            st.warning("Please enter a question.")
