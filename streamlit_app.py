import streamlit as st
import requests
import json
import os
from dotenv import load_dotenv

load_dotenv()

# Configuration
API_BASE_URL = "http://localhost:5000"
API_AUTH_TOKEN = os.getenv("API_AUTH_TOKEN")

st.set_page_config(page_title="DocuMind AI", page_icon="🧠", layout="wide")

st.title("🧠 DocuMind: Semantic Document QA")
st.markdown("Ask questions about your documents using Vector Search & Gemini AI.")

# Helper for API calls
def get_headers():
    headers = {}
    if API_AUTH_TOKEN:
        headers["X-API-Key"] = API_AUTH_TOKEN
    return headers

# Sidebar: Document Management
st.sidebar.header("📁 Document Management")

# Upload Section
uploaded_files = st.sidebar.file_uploader("Upload Documents (PDF, TXT, MD)", accept_multiple_files=True)
if st.sidebar.button("Index Documents"):
    if uploaded_files:
        files_to_send = [("file", (f.name, f.getvalue())) for f in uploaded_files]
        try:
            with st.spinner("Indexing..."):
                response = requests.post(f"{API_BASE_URL}/documents", files=files_to_send, headers=get_headers())
                if response.status_code == 201:
                    st.sidebar.success("Documents indexed successfully!")
                    st.rerun()
                else:
                    st.sidebar.error(f"Error indexing documents: {response.text}")
        except Exception as e:
            st.sidebar.error(f"Failed to connect to API: {str(e)}")
    else:
        st.sidebar.warning("Please select files first.")

st.sidebar.divider()

# List Section
st.sidebar.subheader("Indexed Documents")
try:
    response = requests.get(f"{API_BASE_URL}/documents", headers=get_headers())
    if response.status_code == 200:
        documents = response.json()
        if not documents:
            st.sidebar.info("No documents indexed yet.")
        for doc in documents:
            col1, col2 = st.sidebar.columns([4, 1])
            col1.text(doc['title'])
            if col2.button("🗑️", key=doc['id']):
                requests.delete(f"{API_BASE_URL}/documents/{doc['id']}", headers=get_headers())
                st.rerun()
    else:
        st.sidebar.error("Failed to fetch documents.")
except Exception:
    st.sidebar.error("API is offline.")

# Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message:
            st.caption(f"Sources: {', '.join(message['sources'])}")

# Chat Input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Clear session state if needed or keep history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # Prepare request
        stream = st.toggle("Stream response", value=True)
        payload = {"question": prompt, "stream": stream}
        
        try:
            res = requests.post(
                f"{API_BASE_URL}/query", 
                json=payload, 
                headers=get_headers(),
                stream=stream
            )
            
            if stream:
                for chunk in res.iter_content(chunk_size=None, decode_unicode=True):
                    if chunk:
                        full_response += chunk
                        message_placeholder.markdown(full_response + "▌")
                message_placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            else:
                data = res.json()
                if "error" in data:
                    full_response = f"Error: {data['error']}"
                    message_placeholder.error(full_response)
                else:
                    full_response = data.get("answer", "")
                    sources = data.get("sources", [])
                    message_placeholder.markdown(full_response)
                    if sources:
                        st.caption(f"Sources: {', '.join(sources)}")
                        st.session_state.messages.append({"role": "assistant", "content": full_response, "sources": sources})
                    else:
                        st.session_state.messages.append({"role": "assistant", "content": full_response})
        except Exception as e:
            st.error(f"Error: {str(e)}")

st.sidebar.divider()
st.sidebar.caption("DocuMind Assessment Tool")
