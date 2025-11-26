import streamlit as st
import os
import tempfile
import torch
import requests
from bs4 import BeautifulSoup
import re
import numpy as np
import pandas as pd
import time
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from functools import lru_cache
import json

# ML Imports
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Import our custom modules
from modules.QA import EnhancedQAEngine
from modules.AudioSum import EnhancedAudioGenerator
from modules.Mindmap import EnhancedMindMapGenerator

# --- CONFIGURATION ---
st.set_page_config(
    page_title="DocuMind AI - Document Analysis",
    layout="wide",
    page_icon="🧠"
)

# Initialize State
if "processed" not in st.session_state:
    st.session_state.processed = False
    st.session_state.chat_history = []
    st.session_state.performance_data = []
    st.session_state.models_loaded = False
    st.session_state.collection = None
    st.session_state.page_mapping = {}
    st.session_state.document_summary = ""
    st.session_state.audio_file = None
    st.session_state.mind_map_data = None
    st.session_state.full_document_text = ""
    st.session_state.document_concepts = None
    
    # API State
    st.session_state.api_provider = "None"
    st.session_state.api_key = ""

# --- WEB SEARCH FUNCTION ---
@lru_cache(maxsize=100)
def search_web(query, num_results=3):
    """Search web for additional context"""
    try:
        url = f"https://html.duckduckgo.com/html/?q={query.replace(' ', '+')}"
        headers = {'User-Agent': 'Mozilla/5.0'}
        
        response = requests.get(url, headers=headers, timeout=5)
        soup = BeautifulSoup(response.text, 'html.parser')
        
        results = []
        for result in soup.find_all('div', class_='result__body')[:num_results]:
            snippet = result.find('a', class_='result__snippet')
            title_elem = result.find('a', class_='result__a')
            
            if snippet and title_elem:
                text = snippet.get_text().strip()
                title = title_elem.get_text().strip()
                source_url = title_elem.get('href', '')
                
                if len(text) > 30:
                    results.append({
                        "title": title,
                        "text": text,
                        "source": source_url,
                        "type": "web_search"
                    })
        return results
    except Exception as e:
        print(f"Web search error: {e}")
        return []

# --- OPTIMIZED MODEL LOADER ---
@st.cache_resource
def load_models():
    """Load optimized models for document analysis"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Fast embedder for retrieval (Always needed for context)
    embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=device)
    
    # FLAN-T5 for fallback generation
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            "google/flan-t5-base",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            low_cpu_mem_usage=True
        )
    except ImportError:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            "google/flan-t5-base",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
    
    model = model.to(device)
    model.eval()
    
    return {
        "embedder": embedder,
        "tokenizer": tokenizer,
        "model": model,
        "device": device
    }

# --- STREAMLIT APP ---
def main():
    st.title("🧠 DocuMind AI - Intelligent Document Analysis")
    st.markdown("*Integrated Q&A, Audio Summaries, and Mind Maps*")
    
    # Initialize models
    if not st.session_state.models_loaded:
        with st.spinner("🔧 Loading AI models..."):
            try:
                st.session_state.models = load_models()
                st.session_state.qa_engine = EnhancedQAEngine(st.session_state.models)
                st.session_state.audio_generator = EnhancedAudioGenerator()
                st.session_state.mind_map_generator = EnhancedMindMapGenerator()
                st.session_state.models_loaded = True
            except Exception as e:
                st.error(f"Error loading models: {e}")
                return
    
    # Sidebar
    with st.sidebar:
        st.header("🔑 API Configuration (Optional)")
        st.info("Add an API key for higher accuracy and better summaries. If left blank, local models will be used.")
        
        api_provider = st.selectbox(
            "Select Provider", 
            ["None", "OpenAI (GPT-4/3.5)", "Google (Gemini)", "Anthropic (Claude)"]
        )
        
        api_key_input = st.text_input("API Key", type="password", help="Paste your API key here")
        
        # Save to session state
        st.session_state.api_provider = api_provider
        st.session_state.api_key = api_key_input

        st.divider()

        st.header("📄 Document Setup")
        uploaded_file = st.file_uploader("Upload PDF Document", type="pdf")
        
        if uploaded_file and st.button("🚀 Process Document", type="primary"):
            process_document(uploaded_file)
        
        st.header("⚙️ Settings")
        web_research = st.checkbox("Enable Web Research", value=False)

    # Main interface
    if not st.session_state.processed:
        show_welcome()
    else:
        # Display active model info
        if st.session_state.api_key:
            st.success(f"⚡ Powered by **{st.session_state.api_provider}** API")
        else:
            st.info("⚡ Powered by Local **FLAN-T5** Model")

        # Three modality tabs
        tab1, tab2, tab3, tab4 = st.tabs([
            "💬 Intelligent Q&A",
            "🎧 Audio Summary",
            "🗺️ Mind Map",
            "📊 Performance"
        ])
        
        with tab1:
            show_qa_interface(web_research)
        
        with tab2:
            show_audio_summary()
        
        with tab3:
            show_mind_map()
        
        with tab4:
            show_evaluation()

def process_document(uploaded_file):
    with st.spinner("Processing document..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        
        try:
            # 1. Process PDF with enhanced Q&A engine
            collection, chunks, chunk_to_page, total_pages, document_concepts, full_text = \
                st.session_state.qa_engine.process_pdf(tmp_path)
            
            st.session_state.collection = collection
            st.session_state.chunk_to_page = chunk_to_page
            st.session_state.document_concepts = document_concepts
            st.session_state.full_document_text = full_text
            st.session_state.page_mapping = st.session_state.qa_engine.page_mapping # Ensure mapping is saved
            st.session_state.processed = True
            
            # 2. Generate Audio Summary
            # Pass API info to generator
            with st.spinner("Generating audio summary..."):
                summary_text = st.session_state.audio_generator.generate_document_summary(
                    full_text,
                    document_concepts,
                    api_key=st.session_state.api_key,
                    provider=st.session_state.api_provider
                )
                st.session_state.document_summary = summary_text
                
                audio_fp = st.session_state.audio_generator.create_audio_summary(
                    summary_text,
                    title=uploaded_file.name
                )
                st.session_state.audio_file = audio_fp
            
            # 3. Generate Mind Map
            # Pass API info to generator
            with st.spinner("Creating mind map..."):
                concepts = st.session_state.mind_map_generator.extract_hierarchical_concepts(
                    full_text,
                    document_concepts,
                    api_key=st.session_state.api_key,
                    provider=st.session_state.api_provider
                )
                
                graph = st.session_state.mind_map_generator.create_hierarchical_tree(
                    concepts,
                    doc_title=uploaded_file.name[:30]
                )
                
                st.session_state.mind_map_data = graph
                st.session_state.mind_map_concepts = concepts
            
            st.success(f"✅ Complete! {total_pages} pages analyzed.")
            
        except Exception as e:
            st.error(f"Error: {e}")
            import traceback
            st.error(traceback.format_exc())
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

def show_welcome():
    """Welcome screen"""
    st.markdown("""
    ## 🎯 DocuMind AI
    
    **Upload a PDF to begin.**
    
    **New Feature: API Integration** 🚀
    You can now paste your OpenAI, Gemini, or Claude API key in the sidebar.
    - **With API Key:** State-of-the-art accuracy, perfect summaries, and intelligent mind maps.
    - **Without API Key:** Fully functional offline mode using local FLAN-T5 models.
    """)

def show_qa_interface(web_research):
    """Q&A Interface"""
    st.header("💬 Ask Questions")
    
    question = st.text_area("Your question:", height=100)
    
    if st.button("🚀 Generate Answer", type="primary") and question:
        generate_answer(question, web_research)

def generate_answer(question, web_research):
    total_start = time.time()
    
    with st.spinner("Generating answer..."):
        try:
            # Document retrieval (Local Vector DB)
            doc_start = time.time()
            document_context, pages_used = st.session_state.qa_engine.retrieve_context(
                question,
                st.session_state.collection
            )
            doc_time = time.time() - doc_start
            
            # Web research
            web_context = ""
            web_sources = []
            if web_research:
                web_sources = search_web(question)
                if web_sources:
                    web_context = "Additional research:\n" + "\n".join([f"{s['title']}: {s['text']}" for s in web_sources])
            
            # Generate Answer (API or Local)
            if st.session_state.api_key and st.session_state.api_provider != "None":
                answer, gen_time = st.session_state.qa_engine.generate_answer_with_api(
                    query=question,
                    document_context=document_context,
                    web_context=web_context,
                    provider=st.session_state.api_provider,
                    api_key=st.session_state.api_key
                )
            else:
                answer, gen_time = st.session_state.qa_engine.generate_conceptual_answer(
                    question,
                    document_context,
                    st.session_state.document_concepts,
                    web_context
                )
            
            total_time = time.time() - total_start
            
            # Display
            st.markdown("### 🤖 Answer")
            st.write(answer)
            
            # Citations
            if pages_used:
                st.caption(f"Sources: Pages {', '.join(map(str, pages_used))}")
            
            if web_sources:
                with st.expander("Web Sources"):
                    for s in web_sources:
                        st.write(f"- [{s['title']}]({s['source']})")

        except Exception as e:
            st.error(f"Error: {e}")

# ... (Include show_audio_summary, show_mind_map, show_evaluation, format_answer_display functions as in original code) ...
# Note: Ensure all other display functions are present.
def show_audio_summary():
    """Audio summary interface"""
    st.header("🎧 Audio Summary")
    if st.session_state.audio_file:
        st.audio(st.session_state.audio_file.getvalue(), format='audio/mp3')
        with st.expander("Read Transcript"):
            st.write(st.session_state.document_summary)
        
        st.download_button("Download Audio", st.session_state.audio_file.getvalue(), "summary.mp3", "audio/mp3")
    else:
        st.warning("Process a document first.")

def show_mind_map():
    """Mind map interface"""
    st.header("🗺️ Mind Map")
    if st.session_state.mind_map_data:
        fig = st.session_state.mind_map_generator.graph_to_hierarchical_plotly(
            st.session_state.mind_map_data
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Process a document first.")

def show_evaluation():
    st.header("📊 Performance")
    st.write("Performance metrics will appear here after Q&A usage.")

if __name__ == "__main__":
    main()