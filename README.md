# **PiHex Semantic Search API**

This project provides a RESTful API for performing semantic search over a knowledge base of Markdown documents. It uses sentence-transformers for generating document embeddings and FastAPI for exposing the API endpoint.

## **Features**

* **Semantic Search**: Answers questions by finding semantically similar content in the documentation.  
* **Structured Output**: Responses adhere to a predefined JSON schema, including answer, category, confidence, and source snippets.  
* **FastAPI**: Provides a robust and performant API with automatic interactive documentation (Swagger UI).

## **Project Structure**

.  
├── data/  
│   ├── policy\_api.md  
│   ├── policy\_security.md  
│   ├── policy\_pricing.md  
│   ├── product\_quickstart.md  
│   ├── support\_faq.md  
│   ├── troubleshooting.md  
│   ├── changelog.md  
│   └── answer\_schema.json  
├── app.py  
├── requirements.txt  
├── README.md  
├── NOTES.md  
└── Dockerfile (Optional)

## **Setup and Installation**

1. Clone the repository (or create the files manually):  
   If you have a Git repository, clone it. Otherwise, create the files as described in the "Project Structure" section.  
2. Place Data Files:  
   Create a directory named data in the root of your project. Place all the provided Markdown files (.md) and the answer\_schema.json file inside this data directory.  
3. **Create a Virtual Environment (Recommended):**  
   python \-m venv venv  
   source venv/bin/activate  \# On Windows: \`venv\\Scripts\\activate\`

4. **Install Dependencies:**  
   pip install \-r requirements.txt

## **Running the Application**

1. **Start the FastAPI server:**  
   uvicorn app:app \--host 0.0.0.0 \--port 8000 \--reload

   The \--reload flag is useful for development as it automatically restarts the server on code changes. For production, you might remove it.  
2. Access the API Documentation:  
   Once the server is running, open your web browser and navigate to:  
   * **Swagger UI**: http://127.0.0.1:8000/docs  
   * **ReDoc**: http://127.0.0.1:8000/redoc

You can test the /ask endpoint directly from the Swagger UI.

## **API Endpoint**

### **POST /ask**

**Description**: Accepts a natural language question and returns a semantically relevant answer from the knowledge base.

**Request Body**:

{  
  "question": "What are the rate limits on Pro and do 429s include retry hints?"  
}

**Response Body (Example)**:

{  
  "answer": "Pro plan has a rate limit of 60 requests/min and 200k tokens/day. HTTP 429 (Too Many Requests) responses will include a \`Retry-After\` header indicating how long to wait before retrying.",  
  "category": "api",  
  "confidence": 0.85,  
  "sources": \[  
    {  
      "doc": "policy\_api.md",  
      "snippet": "- Pro: 60 req/min, 200k tokens/day.\\n- 429s include a \`Retry-After\` header (seconds)."  
    }  
  \]  
}

## **Testing with eval\_questions.jsonl**

The eval\_questions.jsonl file contains a set of test queries. You can write a separate Python script to read this file, send requests to your /ask endpoint, and validate the responses against the expected\_category and expected\_contains fields.

\# Example of a simple test script (not part of the main API)  
import requests  
import json

api\_url \= "http://127.0.0.1:8000/ask"  
eval\_file \= "data/eval\_questions.jsonl" \# Adjust path if needed

with open(eval\_file, "r", encoding="utf-8") as f:  
    for line in f:  
        test\_case \= json.loads(line)  
        question \= test\_case\["question"\]  
        expected\_category \= test\_case\["expected\_category"\]  
        expected\_contains \= test\_case\["expected\_contains"\]

        print(f"\\nQuestion: {question}")  
        try:  
            response \= requests.post(api\_url, json={"question": question})  
            response.raise\_for\_status() \# Raise an exception for bad status codes  
            result \= response.json()

            print(f"  Answer: {result\['answer'\]}")  
            print(f"  Category: {result\['category'\]} (Expected: {expected\_category})")  
            print(f"  Confidence: {result\['confidence'\]}")  
            print(f"  Sources: {result\['sources'\]}")

            \# Basic validation  
            assert result\["category"\] \== expected\_category, f"Category mismatch\!"  
            for expected\_text in expected\_contains:  
                assert expected\_text in result\["answer"\] or any(expected\_text in s\["snippet"\] for s in result\["sources"\]), f"Missing expected text: {expected\_text}"  
            print("  Validation: PASSED")

        except requests.exceptions.RequestException as e:  
            print(f"  Error making request: {e}")  
        except AssertionError as e:  
            print(f"  Validation: FAILED \- {e}")  
        except Exception as e:  
            print(f"  An unexpected error occurred: {e}")

