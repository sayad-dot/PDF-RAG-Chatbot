#!/usr/bin/env python3
"""
Enhanced Local RAG System using FAISS and SentenceTransformers
with hybrid search, re-ranking, and better chunk management
"""
import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, util
import pickle
from collections import defaultdict
import re

logger = logging.getLogger(__name__)


class LocalRAGSystem:
    def __init__(self,
                 embedding_model_name: str = "all-MiniLM-L6-v2",
                 vector_store_path: str = "data/vector_store"):
        """Initialize Enhanced Local RAG System"""
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.vector_store_path = Path(vector_store_path)
        self.vector_store_path.mkdir(parents=True, exist_ok=True)

        # FAISS indices
        self.index = None
        self.table_index = None  # Separate index for tables

        # Storage
        self.chunks = []
        self.table_chunks = []
        self.chunk_metadata = []
        self.table_metadata = []

        # Cache for embeddings
        self.embedding_cache = {}

        logger.info(f"Initialized enhanced RAG system with model: {embedding_model_name}")

    def add_documents(self, chunks: List[Dict[str, Any]]) -> bool:
        """Add document chunks to the vector store with type-aware indexing"""
        try:
            # Separate text and table chunks
            text_chunks = [c for c in chunks if c.get('type') != 'table']
            table_chunks = [c for c in chunks if c.get('type') == 'table']

            # Process text chunks
            if text_chunks:
                texts = [chunk['text'] for chunk in text_chunks]
                logger.info(f"Generating embeddings for {len(texts)} text chunks...")
                text_embeddings = self.embedding_model.encode(
                    texts,
                    show_progress_bar=True,
                    convert_to_numpy=True,
                    normalize_embeddings=True
                )

                # Create or update main FAISS index
                if self.index is None:
                    dimension = text_embeddings.shape[1]
                    # Use HNSW for better performance
                    self.index = faiss.IndexHNSWFlat(dimension, 32)
                    self.index.hnsw.efConstruction = 40

                # Add to index
                self.index.add(text_embeddings.astype('float32'))
                self.chunks.extend(text_chunks)
                self.chunk_metadata.extend(self._create_metadata(text_chunks))

            # Process table chunks separately
            if table_chunks:
                table_texts = [chunk['text'] for chunk in table_chunks]
                logger.info(f"Generating embeddings for {len(table_texts)} table chunks...")
                table_embeddings = self.embedding_model.encode(
                    table_texts,
                    show_progress_bar=True,
                    convert_to_numpy=True,
                    normalize_embeddings=True
                )

                # Create separate table index
                if self.table_index is None:
                    dimension = table_embeddings.shape[1]
                    self.table_index = faiss.IndexFlatIP(dimension)

                # Add to table index
                self.table_index.add(table_embeddings.astype('float32'))
                self.table_chunks.extend(table_chunks)
                self.table_metadata.extend(self._create_metadata(table_chunks))

            logger.info(f"Added {len(chunks)} chunks to vector store")
            logger.info(f"Text chunks: {len(text_chunks)}, Table chunks: {len(table_chunks)}")
            return True

        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            return False

    def search(self, query: str, top_k: int = 8) -> List[Dict[str, Any]]:
        """Enhanced hybrid search with re-ranking and query expansion"""
        if (self.index is None or len(self.chunks) == 0) and \
                (self.table_index is None or len(self.table_chunks) == 0):
            return []

        try:
            # Query expansion for better recall
            expanded_queries = self._expand_query(query)

            # Generate embeddings for all queries
            query_embeddings = self.embedding_model.encode(
                expanded_queries,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            all_results = []

            # Search in text chunks
            if self.index is not None and len(self.chunks) > 0:
                for q_emb in query_embeddings:
                    search_k = min(top_k * 2, len(self.chunks))
                    scores, indices = self.index.search(
                        q_emb.reshape(1, -1).astype('float32'),
                        search_k
                    )

                    for score, idx in zip(scores[0], indices[0]):
                        if idx < len(self.chunks) and idx >= 0:
                            all_results.append({
                                'text': self.chunks[idx]['text'],
                                'metadata': self.chunk_metadata[idx],
                                'score': float(score),
                                'source_type': 'text'
                            })

            # Search in table chunks with boost for table-related queries
            if self.table_index is not None and len(self.table_chunks) > 0:
                table_boost = self._get_table_boost(query)

                for q_emb in query_embeddings:
                    search_k = min(top_k, len(self.table_chunks))
                    scores, indices = self.table_index.search(
                        q_emb.reshape(1, -1).astype('float32'),
                        search_k
                    )

                    for score, idx in zip(scores[0], indices[0]):
                        if idx < len(self.table_chunks) and idx >= 0:
                            all_results.append({
                                'text': self.table_chunks[idx]['text'],
                                'metadata': self.table_metadata[idx],
                                'score': float(score) * table_boost,
                                'source_type': 'table'
                            })

            # Remove duplicates and re-rank
            unique_results = self._deduplicate_results(all_results)
            reranked_results = self._rerank_results(unique_results, query, top_k)

            logger.info(f"Search returned {len(reranked_results)} results for query: {query[:50]}...")

            # Log result distribution
            text_count = sum(1 for r in reranked_results if r['source_type'] == 'text')
            table_count = sum(1 for r in reranked_results if r['source_type'] == 'table')
            logger.debug(f"Results: {text_count} text chunks, {table_count} table chunks")

            return reranked_results

        except Exception as e:
            logger.error(f"Search error: {e}")
            return []

    def _expand_query(self, query: str) -> List[str]:
        """Expand query with variations for better recall"""
        expanded = [query]

        # Add question variations
        if not query.endswith('?'):
            expanded.append(query + '?')

        # Add keyword extraction for academic queries
        academic_patterns = {
            'cgpa': ['cumulative grade point average', 'CGPA', 'cumulative GPA'],
            'gpa': ['grade point average', 'GPA', 'grades'],
            'score': ['marks', 'results', 'performance'],
            'table': ['data', 'information', 'statistics']
        }

        query_lower = query.lower()
        for key, expansions in academic_patterns.items():
            if key in query_lower:
                for exp in expansions[:1]:  # Limit expansions
                    expanded.append(query.replace(key, exp))

        return expanded[:3]  # Limit to 3 variations

    def _get_table_boost(self, query: str) -> float:
        """Calculate boost factor for table results based on query"""
        query_lower = query.lower()

        # Strong table indicators
        strong_indicators = ['table', 'data', 'statistics', 'numbers', 'values',
                             'cgpa', 'gpa', 'score', 'grade', 'marks', 'percentage']

        # Check for indicators
        if any(ind in query_lower for ind in strong_indicators):
            return 1.5

        # Check for numeric queries
        if re.search(r'\d+\.?\d*', query):
            return 1.3

        return 1.0

    def _deduplicate_results(self, results: List[Dict]) -> List[Dict]:
        """Remove duplicate or near-duplicate results"""
        unique = []
        seen_texts = set()

        for result in results:
            # Create a simplified text key for deduplication
            text_key = result['text'][:100].lower().strip()

            if text_key not in seen_texts:
                unique.append(result)
                seen_texts.add(text_key)

        return unique

    def _rerank_results(self, results: List[Dict], query: str, top_k: int) -> List[Dict]:
        """Re-rank results using cross-encoder style scoring"""
        if not results:
            return []

        # Calculate semantic similarity more precisely
        query_emb = self.embedding_model.encode(query, convert_to_tensor=True)

        for result in results:
            # Get embedding for result text
            result_emb = self.embedding_model.encode(result['text'][:512], convert_to_tensor=True)

            # Calculate cosine similarity
            cos_sim = util.cos_sim(query_emb, result_emb).item()

            # Combine with original score
            result['final_score'] = (result['score'] * 0.7) + (cos_sim * 0.3)

            # Boost for exact matches
            if query.lower() in result['text'].lower():
                result['final_score'] *= 1.2

        # Sort by final score
        results.sort(key=lambda x: x['final_score'], reverse=True)

        return results[:top_k]

    def _create_metadata(self, chunks: List[Dict]) -> List[Dict]:
        """Create metadata for chunks"""
        metadata = []
        for i, chunk in enumerate(chunks):
            meta = {
                'id': chunk.get('id', f"chunk_{i}"),
                'source': chunk.get('source', ''),
                'page': chunk.get('page', ''),
                'type': chunk.get('type', 'text'),
                'method': chunk.get('method', ''),
                'accuracy': chunk.get('accuracy', 'N/A'),
                'chunk_size': len(chunk.get('text', ''))
            }
            metadata.append(meta)
        return metadata

    def save_index(self) -> bool:
        """Save FAISS indices and metadata to disk"""
        try:
            # Save main index
            if self.index is not None:
                index_path = self.vector_store_path / "faiss_main.index"
                faiss.write_index(self.index, str(index_path))

            # Save table index
            if self.table_index is not None:
                table_index_path = self.vector_store_path / "faiss_table.index"
                faiss.write_index(self.table_index, str(table_index_path))

            # Save all data
            data_path = self.vector_store_path / "rag_data.pkl"
            with open(data_path, 'wb') as f:
                pickle.dump({
                    'chunks': self.chunks,
                    'table_chunks': self.table_chunks,
                    'chunk_metadata': self.chunk_metadata,
                    'table_metadata': self.table_metadata
                }, f)

            logger.info(f"Saved vector store to {self.vector_store_path}")
            return True

        except Exception as e:
            logger.error(f"Error saving index: {e}")
            return False

    def load_index(self) -> bool:
        """Load FAISS indices and metadata from disk"""
        try:
            index_path = self.vector_store_path / "faiss_main.index"
            table_index_path = self.vector_store_path / "faiss_table.index"
            data_path = self.vector_store_path / "rag_data.pkl"

            # Load main index
            if index_path.exists():
                self.index = faiss.read_index(str(index_path))
                logger.info(f"Loaded main index from {index_path}")

            # Load table index
            if table_index_path.exists():
                self.table_index = faiss.read_index(str(table_index_path))
                logger.info(f"Loaded table index from {table_index_path}")

            # Load data
            if data_path.exists():
                with open(data_path, 'rb') as f:
                    data = pickle.load(f)
                    self.chunks = data.get('chunks', [])
                    self.table_chunks = data.get('table_chunks', [])
                    self.chunk_metadata = data.get('chunk_metadata', [])
                    self.table_metadata = data.get('table_metadata', [])

                logger.info(f"Loaded {len(self.chunks)} text chunks and {len(self.table_chunks)} table chunks")
                return True

            logger.info("No existing vector store found")
            return False

        except Exception as e:
            logger.error(f"Error loading index: {e}")
            return False

    def clear_index(self):
        """Clear all indices and data"""
        self.index = None
        self.table_index = None
        self.chunks = []
        self.table_chunks = []
        self.chunk_metadata = []
        self.table_metadata = []
        self.embedding_cache = {}
        logger.info("Cleared all indices and data")