import streamlit as st
from pypdf import PdfReader
from google import genai
import numpy as np
import requests

# Page Configuration
st.set_page_config(page_title="DocuMind AI - PDF Q&A Chatbot", page_icon="📄", layout="wide")
st.title("📄 DocuMind AI: Smart PDF & Notes Q&A Chatbot (RAG)")
st.markdown("Upload any PDF (textbook, lecture notes, or syllabus) and ask questions answered strictly from your document.")

# Sidebar for API Keys and PDF Upload
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Enter Google Gemini API Key (for PDF search)", type="password")
    groq_api_key = st.text_input("Enter Groq API Key (for chat answers)", type="password")
    st.markdown("[Get Gemini Key](https://aistudio.google.com/) | [Get Groq Key](https://console.groq.com/keys)")
    st.divider()
    
    st.header("📂 Upload Document")
    uploaded_file = st.file_uploader("Upload your PDF file", type=["pdf"])
    process_btn = st.button("Process PDF", type="primary")

# Helper Function 1: Extract Text from PDF
def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

# Helper Function 2: Split Text into Overlapping Chunks
def chunk_text(text, chunk_size=800, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# Helper Function 3: Generate Embeddings
def get_embedding(client, text):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return np.array(response.embeddings[0].values)

# Helper Function 4: Cosine Similarity Search (Retrieval)
def find_relevant_chunks(client, query, chunks, embeddings, top_k=3):
    query_emb = get_embedding(client, query)
    similarities = []
    for emb in embeddings:
        sim = np.dot(query_emb, emb) / (np.linalg.norm(query_emb) * np.linalg.norm(emb))
        similarities.append(sim)
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    return [chunks[i] for i in top_indices]

# Initialize Session State
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "embeddings" not in st.session_state:
    st.session_state.embeddings = []
if "messages" not in st.session_state:
    st.session_state.messages = []

# Process PDF when button is clicked
if process_btn:
    if not api_key:
        st.sidebar.error("Please enter your Gemini API Key first.")
    elif not uploaded_file:
        st.sidebar.error("Please upload a PDF file first.")
    else:
        with st.spinner("Reading PDF and generating vector embeddings..."):
            try:
                client = genai.Client(api_key=api_key)
                raw_text = extract_text_from_pdf(uploaded_file)
                chunks = chunk_text(raw_text)
                
                # Limit to 40 chunks for high-speed demo
                chunks = chunks[:40]
                embeddings = [get_embedding(client, c) for c in chunks]
                
                st.session_state.chunks = chunks
                st.session_state.embeddings = embeddings
                st.session_state.messages = []
                st.sidebar.success(f"Processed! Created {len(chunks)} text chunks.")
            except Exception as e:
                st.sidebar.error(f"Error processing PDF: {e}")

# Display Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat Input & RAG Generation
if user_query := st.chat_input("Ask a question about your PDF..."):
    if not api_key:
        st.error("Please enter your Gemini API Key in the sidebar.")
    elif not groq_api_key:
        st.error("Please enter your Groq API Key in the sidebar.")
    elif not st.session_state.chunks:
        st.warning("Please upload and process a PDF first.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching document and generating answer..."):
                try:
                    # 1. Retrieve top context chunks
                    client = genai.Client(api_key=api_key)
                    relevant_chunks = find_relevant_chunks(
                        client, user_query, st.session_state.chunks, st.session_state.embeddings
                    )
                    context = "\n\n---\n\n".join(relevant_chunks)

                    # 2. Strict grounding prompt
                    prompt = f"""You are a helpful academic assistant. Answer the user's question using ONLY the provided context from their uploaded PDF. If the answer is not in the context, say "I could not find that information in the uploaded document."

Context:
{context}

Question: {user_query}
Answer:"""

                    # 3. Dynamic Groq Model Selection (avoids 404 deprecated model errors)
                    models_res = requests.get(
                        "https://api.groq.com/openai/v1/models",
                        headers={"Authorization": f"Bearer {groq_api_key}"},
                        timeout=15
                    )
                    models_res.raise_for_status()
                    all_models = [m["id"] for m in models_res.json().get("data", [])]
                    skip_words = ("whisper", "tts", "guard", "embed", "audio", "vision")
                    chat_models = [m for m in all_models if not any(w in m.lower() for w in skip_words)]
                    selected_model = chat_models[0] if chat_models else "llama-3.3-70b-versatile"

                    # 4. Fast Generation Request
                    groq_res = requests.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {groq_api_key}",
                            "Content-Type": "application/json"
                        },
                        json={
                            "model": selected_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.2
                        },
                        timeout=30
                    )
                    if not groq_res.ok:
                        st.error(f"Groq API error ({selected_model}): {groq_res.text}")
                        st.stop()
                        
                    answer = groq_res.json()["choices"][0]["message"]["content"]
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"Error generating response: {e}")