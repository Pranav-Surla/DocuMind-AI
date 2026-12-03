# 📄 DocuMind AI: Smart PDF & Notes Q&A Chatbot (RAG)

An end-to-end Retrieval-Augmented Generation (RAG) system engineered to index, retrieve, and synthesize answers from private academic documents, lecture notes, and question banks with zero external hallucinations.

Developed by **Pranav Surla** (Reg. No: `324506402600`), Department of Computer Science and Systems Engineering, **Andhra University College of Engineering (A)**, during the **Skilldzire Short-Term Internship Programme** (*Generative AI with LLMs*, organized in collaboration with **APSCHE**).

---

## 🌟 Key Features

- **Sliding-Window Document Chunking:** Splits extracted PDF text into 800-character windows with a 150-character overlap using `pypdf`, preserving semantic context across sentence and paragraph boundaries.
- **Dense Vector Embeddings:** Leverages Google's `gemini-embedding-001` to map academic terminology into high-dimensional semantic vector spaces.
- **In-Memory Cosine Similarity Retrieval:** Uses optimized `NumPy` vector arithmetic to calculate cosine distances between query and chunk vectors on the fly, retrieving top-$k$ relevant passages without external vector database overhead.
- **Sub-Second LLM Generation:** Integrates Groq LPUs (Language Processing Units) running low-temperature Llama-3 models for near-instant inference and answer synthesis.
- **Strict Anti-Hallucination Guardrails:** Prompt-engineered boundaries enforce that answers are derived *exclusively* from retrieved context passages. If information is absent, the system explicitly returns: *"I could not find that information in the uploaded document."*
- **Dynamic Model Fallback:** Queries Groq's model discovery endpoint automatically, avoiding hardcoded endpoint deprecations.

---

## 🏗️ System Architecture & Workflow

```text
[ Academic PDF Document ]
           │
           ▼
[ PyPDF Text Ingestion ] ──► [ Sliding-Window Chunking (800 chars / 150 overlap) ]
                                              │
                                              ▼
[ Google Gemini API ] ──────► [ Vector Embeddings (gemini-embedding-001) ]
                                              │
                                              ▼
[ User Query ] ──────────────► [ Query Embedding & NumPy Cosine Similarity ]
                                              │
                                              ▼
                                 [ Top-3 Context Retrieval ]
                                              │
                                              ▼
[ Groq API (Llama 3.3) ] ◄─── [ Strict Grounding System Prompt + Context ]
           │
           ▼
[ Synthesized, Hallucination-Free Answer ]
