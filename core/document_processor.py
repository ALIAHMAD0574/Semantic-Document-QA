import google.generativeai as genai
import re
import os

class DocumentProcessor:
    def __init__(self, model_name='gemini-embedding-001'):
        self.model_name = model_name
        # Note: genai should be configured before calling embed_text
        # app.py or LLMManager usually handles configuration

    def split_text(self, text, chunk_size=500, chunk_overlap=50):
        # Clean text
        text = re.sub(r'\s+', ' ', text).strip()
        
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - chunk_overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
            if i + chunk_size >= len(words):
                break
        return chunks

    def embed_text(self, texts, task_type="retrieval_document"):
        if isinstance(texts, str):
            texts = [texts]
            
        # Gemini embedding API
        result = genai.embed_content(
            model=self.model_name,
            content=texts,
            task_type=task_type
        )
        
        return result['embedding']
