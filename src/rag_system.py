#!/usr/bin/env python3
"""
Local RAG System using FAISS and SentenceTransformers
"""
import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import pickle

logger = logging.getLogger(__name__)


class LocalRAGSystem:
    def __init__(self,
                 embedding_model_name: str = "all-MiniLM-L6-v2",
                 vector_store_path: str = "data/vector_store"):
        """Initialize Local RAG System"""
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.vector_store_path = Path(vector_store_path)
        self.vector_store_path.mkdir(parents=True, exist_ok=True)

        # FAISS index
        self.index = None
        self.chunks = []
        self.chunk_metadata = []

        logger.info(f"Initialized RAG system with model: {embedding_model_name}")

    def add_documents(self, chunks: List[Dict[str, Any]]) -> bool:
        """Add document chunks to the vector store"""
        try:
            texts = [chunk['text'] for chunk in chunks]

            # Generate embeddings
            logger.info(f"Generating embeddings for {len(texts)} chunks...")
            embeddings = self.embedding_model.encode(texts, show_progress_bar=True)

            # Create or update FAISS index
            if self.index is None:
                dimension = embeddings.shape[1]
                self.index = faiss.IndexFlatIP(dimension)  # Inner product for similarity

            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)

            # Add to index
            self.index.add(embeddings.astype('float32'))

            # Store chunks and metadata
            self.chunks.extend(chunks)
            self.chunk_metadata.extend([{
                'id': chunk.get('id', i),
                'source': chunk.get('source', ''),
                'page': chunk.get('page', ''),
                'type': chunk.get('type', 'text'),
                'method': chunk.get('method', ''),
                'accuracy': chunk.get('accuracy', 'N/A')
            } for i, chunk in enumerate(chunks)])

            logger.info(f"Added {len(chunks)} chunks to vector store")
            return True

        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            return False

    def search(self, query: str, top_k: int = 8) -> List[Dict[str, Any]]:  # Increased default top_k
        """Search for relevant chunks with enhanced table prioritization"""
        if self.index is None or len(self.chunks) == 0:
            return []

        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query])
            faiss.normalize_L2(query_embedding)

            # Search with higher k to get more candidates
            search_k = min(top_k * 2, len(self.chunks))  # Search more, then filter
            scores, indices = self.index.search(query_embedding.astype('float32'), search_k)

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.chunks):
                    chunk = self.chunks[idx]
                    metadata = self.chunk_metadata[idx]

                    # Boost table chunks for academic queries
                    final_score = float(score)
                    if metadata.get('type') == 'table':
                        # Check if query is asking about academic data
                        academic_keywords = ['gpa', 'cgpa', 'grade', 'score', 'marks', 'result']
                        if any(keyword in query.lower() for keyword in academic_keywords):
                            final_score *= 1.5  # Boost table relevance for academic queries

                    result = {
                        'text': chunk['text'],
                        'metadata': metadata,
                        'score': final_score
                    }
                    results.append(result)

            # Re-sort by boosted scores and return top_k
            results.sort(key=lambda x: x['score'], reverse=True)
            final_results = results[:top_k]

            logger.info(f"Search returned {len(final_results)} results for query: {query[:50]}...")
            logger.debug(f"Result types: {[r['metadata'].get('type', 'text') for r in final_results[:3]]}")

            return final_results

        except Exception as e:
            logger.error(f"Search error: {e}")
            return []

    def save_index(self) -> bool:
        """Save FAISS index and metadata to disk"""
        try:
            if self.index is not None:
                # Save FAISS index
                index_path = self.vector_store_path / "faiss.index"
                faiss.write_index(self.index, str(index_path))

                # Save chunks and metadata
                data_path = self.vector_store_path / "chunks_metadata.pkl"
                with open(data_path, 'wb') as f:
                    pickle.dump({
                        'chunks': self.chunks,
                        'metadata': self.chunk_metadata
                    }, f)

                logger.info(f"Saved vector store to {self.vector_store_path}")
                return True
        except Exception as e:
            logger.error(f"Error saving index: {e}")
            return False

    def load_index(self) -> bool:
        """Load FAISS index and metadata from disk"""
        try:
            index_path = self.vector_store_path / "faiss.index"
            data_path = self.vector_store_path / "chunks_metadata.pkl"

            if index_path.exists() and data_path.exists():
                # Load FAISS index
                self.index = faiss.read_index(str(index_path))

                # Load chunks and metadata
                with open(data_path, 'rb') as f:
                    data = pickle.load(f)
                    self.chunks = data['chunks']
                    self.chunk_metadata = data['metadata']

                logger.info(f"Loaded vector store from {self.vector_store_path}")
                return True
            else:
                logger.info("No existing vector store found")
                return False
        except Exception as e:
            logger.error(f"Error loading index: {e}")
            return False
