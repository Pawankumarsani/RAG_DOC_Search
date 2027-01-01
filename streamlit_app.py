"""Streamlit UI for RAG System"""

import streamlit as st
from pathlib import Path
import sys
import time
import requests
import json

#Add src to path
sys.path.append(str(Path(__file__).parent))

API_URL="http://127.0.0.1:8000"

#Page configuration
st.set_page_config(
    page_title="RAG SEARCH",
    page_icon="📃🔍",
    layout="centered"
)

#simple CSS
st.markdown("""
    <style>
    .stButton > button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True
)

def init_session_state():
    """Initialize session state variables"""
    if 'initialized' not in st.session_state:
        st.session_state.initialized=False
    if 'history' not in st.session_state:
        st.session_state.history=[]
        
@st.cache_resource
def check_api():
    """Check the FastAPI backend is up and return its health"""
    try:
        response=requests.get(f"{API_URL}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        st.error(
            f"API not reachable at {API_URL}: {e}. "
            "Start it in another terminal: uv run uvicorn api:app --reload"
        )
        return None
    
def ask_api(question:str)->dict:
    """Send a question to the backend and return its answer"""
    response=requests.post(
        f"{API_URL}/ask",
        json={"question": question},
        timeout=120
    )
    response.raise_for_status()
    return response.json()

def stream_answer(question:str):
    """Yield events from the streaming endpoint as they arrive"""
    with requests.post(
        f"{API_URL}/ask/stream",
        json={"question": question},
        stream=True,
        timeout=120
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            payload=line[len("data: "):]
            if payload=="[DONE]":
                break
            yield json.loads(payload)

def main():
    """Main application"""
    init_session_state()
    
    #Title
    st.title("🔍RAG Document Search")
    st.markdown("Ask questions about the loaded documents")
    
    #Initialize system
    if not st.session_state.initialized:
        with st.spinner("Connecting to API..........."):
            health=check_api()
            if health:
                st.session_state.initialized=True
                st.success(f"✔💾 System Ready! ({health["num_documents"]} document chunks loaded)")
    
    st.markdown("--")
    
    #Search interface
    with st.form("search_form"):
        question=st.text_input(
            "Enter your question:",
            placeholder="what would you like to know?"
        )
        submit=st.form_submit_button("🔍 Search")
        
    #Process search
    if submit and question:
        if st.session_state.initialized:
            with st.spinner("Searching..."):
                start_time=time.time()
                sources=[]
                
                def tokens():
                    for event in stream_answer(question):
                        if event["type"]=="sources":
                            sources.extend(event["sources"])
                        elif event["type"]=="token":
                            yield event["text"]
                
                #Display answer as it streams
                st.markdown("##### Answer")
                try:
                    answer=st.write_stream(tokens())
                except requests.RequestException as e:
                    st.error(f"API request failed: {e}")
                    return
                
                elapsed_time=time.time() - start_time
                
                # Add history
                st.session_state.history.append({
                    'question': question,
                    'answer': answer,
                    'time': elapsed_time
                })
                
                
                #show retrieved docs in expander
                with st.expander("Source Documents"):
                    for i, source in enumerate(sources, 1):
                        st.text_area(
                            f"Document {i}",
                            source[:300] + ".....",
                            height=100,
                            disabled=True
                        )
                        
                st.caption(f"⏰ Response time: {elapsed_time:.2f} seconds")
                
    #Show history
    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 📃 Recent Searches")
        for item in reversed(st.session_state.history[-3:]):
            with st.container():
                st.markdown(f"**Q:** {item['question']}")
                st.markdown(f"**A:** {item['answer'][:200]}...")
                st.caption(f"Time: {item['time']:.2f}s")
                st.markdown("")
                
if __name__=="__main__":
    main()