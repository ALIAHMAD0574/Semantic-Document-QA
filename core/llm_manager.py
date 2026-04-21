import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

class LLMManager:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            print("Warning: GEMINI_API_KEY not found in environment.")
        else:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel('gemini-3-flash-preview')

    def generate_answer(self, question, context_chunks):
        if not self.api_key:
            return "Error: Gemini API key not configured. Please check your .env file."
            
        context = "\n\n".join([f"Source {i+1}:\n{chunk}" for i, chunk in enumerate(context_chunks)])
        
        prompt = f"""
You are a helpful assistant. Answer the following question based on the provided document context.
If the answer is not in the context, say that you don't know based on the provided sources, but try to be as helpful as possible with what is available.

Context:
{context}

Question: {question}

Answer:
"""
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error generating answer: {str(e)}"

    def generate_answer_stream(self, question, context_chunks):
        if not self.api_key:
            yield "Error: Gemini API key not configured."
            return
            
        context = "\n\n".join([f"Source {i+1}:\n{chunk}" for i, chunk in enumerate(context_chunks)])
        prompt = f"""
You are a helpful assistant. Answer the following question based on the provided document context.
If the answer is not in the context, say that you don't know based on the provided sources.

Context:
{context}

Question: {question}

Answer:
"""
        try:
            response = self.model.generate_content(prompt, stream=True)
            for chunk in response:
                yield chunk.text
        except Exception as e:
            yield f"Error in stream: {str(e)}"
