#!/usr/bin/env python3
"""
PDF RAG Chatbot - Main Streamlit Application
"""
import streamlit as st
import logging
from pathlib import Path
import tempfile
import os
import sys

# Add src to path - Fix the import paths
sys.path.append(str(Path(__file__).parent / "src"))
sys.path.append(str(Path(__file__).parent / "utils"))

# Import our modules with correct paths
from src.pdf_processor import PDFProcessor
from src.content_extractor import ContentExtractor
from src.rag_system import LocalRAGSystem
from src.llm_client import OllamaClient
from utils.helpers import setup_logging, validate_pdf_file

# Configure logging
setup_logging("INFO")
logger = logging.getLogger(__name__)


def initialize_session_state():
    """Initialize Streamlit session state variables"""
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'llm_client' not in st.session_state:
        st.session_state.llm_client = None
    if 'processed_files' not in st.session_state:
        st.session_state.processed_files = []
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []


def setup_rag_system():
    """Initialize RAG system and LLM client"""
    if st.session_state.rag_system is None:
        with st.spinner("Initializing RAG system..."):
            st.session_state.rag_system = LocalRAGSystem()
            st.session_state.rag_system.load_index()  # Try to load existing index

    if st.session_state.llm_client is None:
        with st.spinner("Connecting to local LLM..."):
            st.session_state.llm_client = OllamaClient(model="phi:2.7b")

            # Check if service is available
            if not st.session_state.llm_client.is_available():
                st.error("Ollama service is not running. Please start it with: `ollama serve`")
                st.stop()


def process_pdf(uploaded_file):
    """Process uploaded PDF file"""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = tmp_file.name

        # Validate PDF
        validation = validate_pdf_file(tmp_path)
        if not validation['valid']:
            st.error(f"Invalid PDF: {', '.join(validation['errors'])}")
            os.unlink(tmp_path)
            return False

        with st.spinner("Processing PDF... This may take a moment."):
            # Process PDF
            processor = PDFProcessor(tmp_path, output_dir="data/processed")
            extracted_content = processor.extract_all_content()

            # Get chunks
            chunks = processor.get_text_chunks(chunk_size=500, overlap=50)

            if not chunks:
                st.warning("No text could be extracted from the PDF")
                return False

            # Add to RAG system
            success = st.session_state.rag_system.add_documents(chunks)

            if success:
                # Save the updated index
                st.session_state.rag_system.save_index()
                st.session_state.processed_files.append(uploaded_file.name)
                st.success(f"Successfully processed {uploaded_file.name}")
                st.info(f"Extracted {len(chunks)} text chunks")

                # Show debug info about chunks
                text_chunks = len([c for c in chunks if c['type'] == 'text'])
                table_chunks = len([c for c in chunks if c['type'] == 'table'])
                st.info(f"Text chunks: {text_chunks}, Table chunks: {table_chunks}")

                return True
            else:
                st.error("Failed to add document to RAG system")
                return False

    except Exception as e:
        st.error(f"Error processing PDF: {e}")
        logger.error(f"PDF processing error: {e}")
        return False

    finally:
        if 'tmp_path' in locals():
            try:
                os.unlink(tmp_path)
            except:
                pass


def chat_interface():
    """Chat interface for asking questions"""
    st.subheader("💬 Ask Questions About Your Documents")

    if not st.session_state.processed_files:
        st.info("Please upload and process a PDF document first.")
        return

    # Display processed files
    st.write("**Processed Documents:**")
    for file in st.session_state.processed_files:
        st.write(f"📄 {file}")

    # Chat input
    question = st.text_input("Ask a question about your documents:", key="question_input")

    if st.button("Ask", type="primary") and question:
        with st.spinner("Searching and generating answer..."):
            # FIXED: Search for more relevant chunks (increased from 3 to 8)
            results = st.session_state.rag_system.search(question, top_k=8)

            if not results:
                st.warning("No relevant information found for your question.")
                return

            # Show debug info
            st.write(f"**Debug:** Found {len(results)} relevant chunks")
            for i, result in enumerate(results[:3]):  # Show first 3 for debugging
                chunk_type = result['metadata'].get('type', 'unknown')
                st.write(f"Chunk {i + 1}: {chunk_type} (Score: {result['score']:.3f})")

            # Extract context
            context_chunks = [result['text'] for result in results]

            # Generate response
            response = st.session_state.llm_client.generate_response(
                context_chunks, question
            )

            # Add to chat history
            st.session_state.chat_history.append({
                'question': question,
                'answer': response,
                'sources': results
            })

    # Display chat history
    if st.session_state.chat_history:
        st.subheader("📝 Chat History")
        for i, chat in enumerate(reversed(st.session_state.chat_history)):
            with st.expander(
                    f"Q: {chat['question'][:100]}..." if len(chat['question']) > 100 else f"Q: {chat['question']}"):
                st.write("**Answer:**")
                st.write(chat['answer'])

                st.write("**Sources:**")
                for j, source in enumerate(chat['sources'][:3]):  # Show top 3 sources
                    st.write(f"Source {j + 1} (Score: {source['score']:.3f}):")
                    st.write(source['text'][:300] + "..." if len(source['text']) > 300 else source['text'])
                    st.write(
                        f"*Page: {source['metadata'].get('page', 'Unknown')} | Type: {source['metadata'].get('type', 'text')}*")


def main():
    """Main Streamlit application"""
    st.set_page_config(
        page_title="PDF RAG Chatbot",
        page_icon="📚",
        layout="wide"
    )

    st.title("📚 PDF RAG Chatbot")
    st.markdown("Upload PDF documents and ask questions about their content using local AI!")

    # Initialize
    initialize_session_state()
    setup_rag_system()

    # Sidebar for file upload
    with st.sidebar:
        st.header("📤 Upload Documents")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Upload a PDF document to analyze"
        )

        if uploaded_file is not None:
            if st.button("Process PDF", type="primary"):
                success = process_pdf(uploaded_file)
                if success:
                    st.rerun()

        st.markdown("---")
        st.header("ℹ️ System Info")

        # System status
        if st.session_state.llm_client and st.session_state.llm_client.is_available():
            st.success("🟢 LLM Service: Connected")
        else:
            st.error("🔴 LLM Service: Disconnected")

        if st.session_state.rag_system:
            chunk_count = len(st.session_state.rag_system.chunks)
            st.info(f"📊 Indexed Chunks: {chunk_count}")

        # Clear data button
        if st.button("🗑️ Clear All Data"):
            st.session_state.processed_files = []
            st.session_state.chat_history = []
            st.session_state.rag_system = None
            st.rerun()

    # Main chat interface
    chat_interface()


if __name__ == "__main__":
    main()
