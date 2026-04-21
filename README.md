# DocuMind: Semantic AI Document QA System

DocuMind is a high-performance document-based question-answering system that leverages vector similarity search and large language models (LLMs) to provide context-aware answers from your private documents.

## Key Features
- **Multi-Format Ingestion**: Support for PDF, TXT, and Markdown files.
- **Advanced Semantic Search**: Powered by Google's Gemini Embeddings and FAISS for efficient vector indexing.
- **Context-Aware Answers**: Utilizes Google Gemini models for rapid and precise response generation.
- **Real-Time Streaming**: Support for token-by-token streaming of answers in both API and UI.
- **Interactive UI**: A modern Streamlit-based dashboard for document management and chat interactions.
- **API Security**: Optional header-based authentication (`X-API-Key`) for securing sensitive endpoints.

## Tech Stack
- **Backend**: Flask (Python)
- **Frontend**: Streamlit
- **Embeddings**: Google Gemini API (`models/embedding-001`)
- **Vector Database**: FAISS (Facebook AI Similarity Search)
- **LLM**: Google Gemini (`gemini-1.5-flash` / `gemini-3-flash-preview`)
- **Document Processing**: `pypdf` for PDF parsing.

## Setup & Installation

### 1. Prerequisites
- Python 3.9+
- A Google Gemini API Key ([Get one here](https://aistudio.google.com/app/apikey))

### 2. Installation
```bash
# Navigate to the project directory
cd Ai-Assessment#2

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### 3. Configuration
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_gemini_api_key_here

# Optional: Secure your API
# If set, all POST/DELETE requests require 'X-API-Key' header
API_AUTH_TOKEN=your-secure-access-token
```

### 4. Running the Application

You need to run two separate processes:

#### Part A: Start the Flask API
```bash
python app.py
```
The backend will be available at `http://localhost:5000`.

#### Part B: Start the Streamlit Dashboard
Open a new terminal and run:
```bash
streamlit run streamlit_app.py
```
The UI will be accessible at `http://localhost:8501`.

## API Documentation

### Document Endpoints
- **`GET /documents`**: Returns a list of all currently indexed documents.
- **`POST /documents`**: 
    - **Upload Files**: `multipart/form-data` with `file` key (supports multiple files).
    - **JSON Data**: `[{"title": "Doc Title", "content": "Raw text content"}]`
- **`DELETE /documents/<doc_id>`**: Removes a document and all its associated vector embeddings.

### Query Endpoints
- **`POST /query`**:
    - **Payload**: `{"question": "How do I...", "stream": true}`
    - **Returns**: 
        - If `stream: false`: JSON with `answer` and `sources` list.
        - If `stream: true`: A stream of raw text fragments.

## Project Structure
- `app.py`: Flask API entry point and routing logic.
- `streamlit_app.py`: Frontend chat and management interface.
- `core/`:
  - `document_processor.py`: Logic for text cleaning, splitting, and embedding.
  - `vector_store.py`: FAISS index management and metadata persistence.
  - `llm_manager.py`: Gemini LLM configuration and response generation.
- `uploads/`: Storage for processed documents.

---
*Developed for AI Assessment Portfolio.*
