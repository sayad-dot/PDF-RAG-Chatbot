import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = Path("/media/sayad/Ubuntu-Data/ollama-models")

PDFS_DIR = DATA_DIR / "pdfs"
PROCESSED_DIR = DATA_DIR / "processed"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"

# Create directories if they don't exist
for dir_path in [DATA_DIR, PDFS_DIR, PROCESSED_DIR, VECTOR_STORE_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Model configurations
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Sentence transformer model
LOCAL_LLM_MODEL = "mistral:7b-instruct"

OLLAMA_BASE_URL = "http://localhost:11434"

# API configurations (for PDF extraction only)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")  # You'll set this in .env

# RAG settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
MAX_RETRIEVED_CHUNKS = 5

# UI settings
STREAMLIT_PORT = 8501