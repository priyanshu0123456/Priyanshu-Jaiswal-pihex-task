
# Semantic Search API Architecture and Trade-offs

This document outlines the architecture, key decisions, and trade-offs for a semantic search API designed to answer natural language queries using a knowledge base of Markdown documents.

---

## 1. Core Architecture Overview

### Retrieve-and-Rank Pattern
- The system uses a retrieve-and-rank model to extract relevant answers from Markdown documents.

### Knowledge Base Preprocessing
- **Function**: Loads `.md` files and splits content into chunks using `\n\n`.
- **Purpose**: Enables granular search by identifying only the most relevant parts.

### Embedding Generation
- **Model**: `all-MiniLM-L6-v2` from `sentence-transformers`.
- **Purpose**: Converts text into embeddings to measure semantic similarity.

### In-Memory Vector Store
- **Storage**: Embeddings + metadata stored in memory (NumPy array + Python list).
- **Purpose**: Enables fast similarity calculations.

### Semantic Search
- **Mechanism**: Cosine similarity used to compare query vs. document embeddings.
- **Purpose**: Returns top-k semantically closest chunks.

### Response Generation
- **Output**: Structured JSON including answer, sources, category, and confidence.
- **Source**: Top cosine match used as primary answer.

### API Layer (FastAPI)
- **Purpose**: Provides `/ask` endpoint with interactive documentation.
- **Tech**: FastAPI + Pydantic for input/output validation.

---

## 2. Key Design Decisions and Trade-offs

### a. Sentence Transformer Model
- **Choice**: `all-MiniLM-L6-v2`
- ✅ Fast & efficient
- ❌ Less accurate than larger models like `mpnet`

### b. Vector Store: In-Memory
- ✅ Fast and easy to implement
- ❌ Not scalable or persistent

### c. Chunking Strategy: Paragraph-based (`\n\n`)
- Simple and coherent for most Markdown documents
- May split or group irrelevant content

### d. Category Determination: Heuristic-based
- No need for additional models
- Prone to misclassification

### e. Confidence Score: Cosine Similarity
- Easy to compute, reflects semantic closeness
- Not always human-aligned

### f. API Framework: FastAPI
- Fast, async, excellent docs, strong typing
- Slight overhead for small scripts

---

## 3. Future Improvements

- **Advanced Chunking**: Use recursive/semantic strategies.
- **Hybrid Search**: Combine BM25 + semantic similarity.
- **Persistent Vector Store**: Pinecone, Faiss, ChromaDB, etc.
- **Robust Category Classifier**: Use a trained classifier (e.g., BERT).
- **Retrieval-Augmented Generation (RAG)**: Context-based LLM response.
- **Logging & Error Handling**: Improve stability for production.
- **API Security**: Add API key auth.
- **Performance Optimization**: Profile embedding and search latency.

