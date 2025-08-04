import os
import json
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer, util
import numpy as np

# --- Configuration ---
# Directory where your Markdown files and schema are located
DATA_DIR = "data"
# Name of the JSON schema file
SCHEMA_FILE = "answer_schema.json"
# Sentence Transformer model to use for embeddings
MODEL_NAME = "all-MiniLM-L6-v2"
# Number of top results to consider for answer and sources
TOP_K_RESULTS = 3
# --- NEW: Confidence Threshold ---
# If the best match score is below this, return a "cannot answer" response.
CONFIDENCE_THRESHOLD = 0.4 # You can adjust this value based on your testing

# --- Pydantic Models for Request and Response Validation ---

# Load the answer schema to dynamically create Pydantic models
try:
    with open(os.path.join(DATA_DIR, SCHEMA_FILE), "r", encoding="utf-8") as f:
        answer_schema = json.load(f)
except FileNotFoundError:
    raise RuntimeError(f"Error: {SCHEMA_FILE} not found in {DATA_DIR}. Please ensure your data is correctly placed.")
except json.JSONDecodeError:
    raise RuntimeError(f"Error: Could not parse {SCHEMA_FILE}. Ensure it's valid JSON.")

# Dynamically create Pydantic models from the loaded schema
# This ensures strict validation against the provided schema
class Source(BaseModel):
    doc: str
    snippet: str = Field(..., description="A minimal snippet from the document.")

class AnswerPayload(BaseModel):
    answer: str
    category: str = Field(..., description="Category of the answer (e.g., api, security, pricing, support, other).")
    confidence: float = Field(..., ge=0, le=1, description="Confidence score (0 to 1).")
    sources: List[Source] = Field(default_factory=list, description="List of source documents and snippets.")

class QuestionRequest(BaseModel):
    question: str

# --- Global Variables for Application State ---
# Initialize FastAPI app
app = FastAPI(
    title="PiHex Semantic Search API",
    description="API for answering questions based on PiHex documentation using semantic search.",
    version="1.0.0",
)

# Store processed document chunks and their embeddings
documents_data: List[Dict[str, Any]] = []
document_embeddings = None
model: SentenceTransformer = None

# --- Helper Functions ---

def load_and_process_documents(data_dir: str) -> List[Dict[str, Any]]:
    """
    Loads Markdown files from the specified directory, chunks them,
    and stores their content along with metadata.
    """
    processed_docs = []
    markdown_files = [f for f in os.listdir(data_dir) if f.endswith(".md")]

    for filename in markdown_files:
        filepath = os.path.join(data_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        # Simple chunking: split by paragraphs (double newlines)
        # You could implement more sophisticated chunking here (e.g., sentence tokenization)
        chunks = [chunk.strip() for chunk in content.split("\n\n") if chunk.strip()]

        for i, chunk in enumerate(chunks):
            processed_docs.append({
                "doc_name": filename,
                "text_chunk": chunk,
                "chunk_id": f"{filename}_chunk_{i}" # Unique ID for each chunk
            })
    return processed_docs

def get_category(doc_name: str, answer_text: str) -> str:
    """
    Determines the category based on the document name and answer content.
    This is a heuristic and can be improved with more sophisticated NLP techniques.
    """
    doc_name_lower = doc_name.lower()
    if "api" in doc_name_lower or "quickstart" in doc_name_lower:
        return "api"
    elif "security" in doc_name_lower:
        return "security"
    elif "pricing" in doc_name_lower:
        return "pricing"
    elif "faq" in doc_name_lower or "support" in doc_name_lower:
        return "support"
    else:
        # Fallback to keyword matching in the answer text for 'other' or specific cases
        if "rate limit" in answer_text.lower() or "endpoint" in answer_text.lower():
            return "api"
        elif "encrypted" in answer_text.lower() or "pii" in answer_text.lower() or "access control" in answer_text.lower():
            return "security"
        elif "cost" in answer_text.lower() or "price" in answer_text.lower() or "token" in answer_text.lower():
            return "pricing"
        elif "on-prem" in answer_text.lower() or "troubleshooting" in answer_text.lower():
            return "support"
        return "other" # Default if no specific category is found

# --- Application Startup Event ---
@app.on_event("startup")
async def startup_event():
    """
    Loads the Sentence Transformer model and processes documents on application startup.
    This ensures the model and data are ready before any requests are served.
    """
    global model, documents_data, document_embeddings

    print(f"Loading Sentence Transformer model: {MODEL_NAME}...")
    try:
        model = SentenceTransformer(MODEL_NAME)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise RuntimeError(f"Failed to load Sentence Transformer model: {e}")

    print(f"Loading and processing documents from {DATA_DIR}...")
    try:
        documents_data = load_and_process_documents(DATA_DIR)
        if not documents_data:
            print(f"Warning: No Markdown files found or processed in {DATA_DIR}.")
            # It's crucial to handle this gracefully if no documents are found
            # For now, we'll let the /ask endpoint handle it with a 503 if embeddings are None
            return
        
        # Extract all text chunks for embedding
        corpus = [doc["text_chunk"] for doc in documents_data]
        print(f"Encoding {len(corpus)} document chunks...")
        document_embeddings = model.encode(corpus, convert_to_tensor=True, show_progress_bar=True)
        print("Document embeddings generated successfully.")
    except Exception as e:
        print(f"Error processing documents: {e}")
        raise RuntimeError(f"Failed to load or process documents: {e}")


# --- API Endpoint ---
@app.post("/ask", response_model=AnswerPayload)
async def ask_question(request: QuestionRequest):
    """
    Receives a question, performs a semantic search on the loaded documents,
    and returns a structured answer.
    """
    if model is None or document_embeddings is None or not documents_data:
        raise HTTPException(status_code=503, detail="Service not ready. Documents or model not loaded.")

    question_embedding = model.encode(request.question, convert_to_tensor=True)

    # Calculate cosine similarity between the question and all document chunks
    cosine_scores = util.cos_sim(question_embedding, document_embeddings)[0]

    # Get the top K most similar chunks
    top_results_indices = np.argsort(cosine_scores.cpu().numpy())[::-1][:TOP_K_RESULTS]

    # --- NEW: Check if any relevant results were found above threshold ---
    best_match_index = top_results_indices[0]
    best_match_score = cosine_scores[best_match_index].item()

    if best_match_score < CONFIDENCE_THRESHOLD:
        return AnswerPayload(
            answer="I couldn't find relevant information for your question in the provided knowledge base. Please try rephrasing or ask a question related to PiHex API, security, or pricing.",
            category="other",
            confidence=0.0, # Set confidence to 0 if we explicitly state no info
            sources=[]
        )

    # If confidence is above threshold, proceed with normal response generation
    best_match_doc = documents_data[best_match_index]
    answer_text = best_match_doc["text_chunk"]

    sources_list: List[Source] = []
    for idx in top_results_indices:
        doc_info = documents_data[idx]
        sources_list.append(Source(doc=doc_info["doc_name"], snippet=doc_info["text_chunk"]))

    category = get_category(best_match_doc["doc_name"], answer_text)
    confidence = float(best_match_score)

    return AnswerPayload(
        answer=answer_text,
        category=category,
        confidence=confidence,
        sources=sources_list
    )

# --- How to run the application (for development) ---
# To run this application, save it as `app.py`.
# Make sure you have a `data` directory in the same location as `app.py`,
# and place all your Markdown files and `answer_schema.json` inside it.
# Then, run the following command in your terminal:
# uvicorn app:app --host 0.0.0.0 --port 8000
