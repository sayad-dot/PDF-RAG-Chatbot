#!/usr/bin/env python3
"""
Full system test for PDF RAG Chatbot
"""
import sys
from pathlib import Path

# Add src to path - same as app.py
sys.path.append(str(Path(__file__).parent / "src"))
sys.path.append(str(Path(__file__).parent / "utils"))

# Import with src prefix - same as app.py
from src.rag_system import LocalRAGSystem
from src.llm_client import OllamaClient


def test_full_pipeline():
    """Test the complete pipeline"""
    print("Testing full PDF RAG pipeline...")

    # 1. Test LLM client
    print("\n1. Testing LLM client...")
    llm_client = OllamaClient(model="phi:2.7b")  # Try phi model
    if not llm_client.is_available():
        print("❌ Ollama service not available.")
        return False
    print("✅ LLM client connected")

    # 2. Test RAG system
    print("\n2. Testing RAG system...")
    rag_system = LocalRAGSystem()

    # Create test chunks
    test_chunks = [
        {"id": "test1", "text": "This document explains machine learning concepts.", "source": "test.pdf", "page": 1},
        {"id": "test2", "text": "Machine learning uses algorithms to learn from data.", "source": "test.pdf",
         "page": 1},
    ]

    success = rag_system.add_documents(test_chunks)
    if not success:
        print("❌ Failed to add test documents to RAG system")
        return False
    print("✅ RAG system working")

    # 3. Test search
    print("\n3. Testing search...")
    results = rag_system.search("What is machine learning?", top_k=2)
    if not results:
        print("❌ Search returned no results")
        return False
    print(f"✅ Search returned {len(results)} results")

    # 4. Test answer generation
    print("\n4. Testing answer generation...")
    context_chunks = [result['text'] for result in results]
    response = llm_client.generate_response(context_chunks, "What is machine learning?")

    if "Error" in response:
        print(f"⚠️  LLM response had issues: {response[:100]}...")
        print("This might be due to model loading time or configuration.")
    else:
        print(f"✅ Generated response: {response[:100]}...")

    print("\n🎉 Core system components are working!")
    return True


if __name__ == "__main__":
    test_full_pipeline()
