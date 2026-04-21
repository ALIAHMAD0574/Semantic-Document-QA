from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS
import os
import uuid
from werkzeug.utils import secure_filename
from core.document_processor import DocumentProcessor
from core.vector_store import VectorStore
from core.llm_manager import LLMManager
from pypdf import PdfReader
from functools import wraps
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)

# Simple Auth (Bonus)
API_KEY = os.getenv("API_AUTH_TOKEN", "default-secret-token")

def require_auth(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get('X-API-Key')
        if token != API_KEY:
            if os.getenv("API_AUTH_TOKEN"):
                return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated

# Configuration
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'txt', 'pdf', 'md'}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Initialize Core components
llm_manager = LLMManager() # Configures genai globaly
doc_processor = DocumentProcessor()
vector_store = VectorStore(dimension=3072)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_file(filepath):
    ext = filepath.rsplit('.', 1)[1].lower()
    if ext == 'pdf':
        reader = PdfReader(filepath)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    elif ext in ['txt', 'md']:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    return ""

@app.route('/documents', methods=['POST'])
@require_auth
def add_documents():
    # Handle JSON input
    if request.is_json:
        data = request.json
        if data and isinstance(data, list):
            for doc in data:
                title = doc.get('title', 'Untitled')
                content = doc.get('content', '')
                if not content: continue
                doc_id = str(uuid.uuid4())
                chunks = doc_processor.split_text(content)
                embeddings = doc_processor.embed_text(chunks)
                vector_store.add_vectors(embeddings, chunks, doc_id, title)
            return jsonify({"message": f"Successfully indexed {len(data)} documents"}), 201

    # Handle file uploads
    if 'file' in request.files:
        files = request.files.getlist('file')
        indexed_count = 0
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                content = extract_text_from_file(filepath)
                doc_id = str(uuid.uuid4())
                chunks = doc_processor.split_text(content)
                embeddings = doc_processor.embed_text(chunks)
                vector_store.add_vectors(embeddings, chunks, doc_id, filename)
                indexed_count += 1
        return jsonify({"message": f"Successfully indexed {indexed_count} files"}), 201

    return jsonify({"error": "No valid data or file provided"}), 400

@app.route('/query', methods=['POST'])
@require_auth
def query():
    data = request.json
    question = data.get('question')
    stream = data.get('stream', False)
    
    if not question:
        return jsonify({"error": "Question is required"}), 400
    
    query_embedding = doc_processor.embed_text(question)[0]
    results = vector_store.search(query_embedding, k=5)
    
    if not results:
        return jsonify({"answer": "I couldn't find any relevant information in the documents.", "sources": []})

    context_chunks = [res['content'] for res in results]
    sources = list(set([res['title'] for res in results]))

    if stream:
        def generate():
            for chunk in llm_manager.generate_answer_stream(question, context_chunks):
                yield chunk
        return Response(stream_with_context(generate()), mimetype='text/plain')
    else:
        answer = llm_manager.generate_answer(question, context_chunks)
        return jsonify({"answer": answer, "sources": sources})

@app.route('/documents', methods=['GET'])
def list_documents():
    docs = vector_store.get_all_documents()
    return jsonify(docs)

@app.route('/documents/<doc_id>', methods=['DELETE'])
@require_auth
def delete_document(doc_id):
    success = vector_store.delete_document(doc_id)
    if success:
        return jsonify({"message": f"Document {doc_id} deleted successfully"})
    else:
        return jsonify({"error": "Document not found"}), 404

if __name__ == '__main__':
    app.run(debug=True, port=5000)
