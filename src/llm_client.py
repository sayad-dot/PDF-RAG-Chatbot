#!/usr/bin/env python3
"""
Local LLM Client using Ollama
"""
import requests
import json
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "phi:2.7b"):
        """Initialize with your available model"""
        self.base_url = base_url.rstrip('/')
        self.model = model
        logger.info(f"Initialized Ollama client with model: {model}")

    def is_available(self) -> bool:
        """Check if Ollama service is available"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False

    def generate_response(self,
                          context_chunks: List[str],
                          question: str,
                          max_tokens: int = 400) -> str:
        """Generate response using retrieved context with enhanced table interpretation"""
        try:
            # Build context with better formatting and prioritize tables
            context_parts = []
            table_parts = []
            text_parts = []

            for i, chunk in enumerate(context_chunks[:6]):  # Use top 6 chunks
                chunk_clean = chunk.strip()

                # Separate table chunks from text chunks
                if "Table" in chunk_clean and ("|" in chunk_clean or "accuracy:" in chunk_clean):
                    table_parts.append(f"TABLE DATA {len(table_parts) + 1}:\n{chunk_clean}")
                else:
                    text_parts.append(f"TEXT DATA {len(text_parts) + 1}:\n{chunk_clean}")

            # Combine with tables first (higher priority)
            context_parts.extend(table_parts)
            context_parts.extend(text_parts[:3])  # Limit text parts to avoid token overflow

            context = "\n\n".join(context_parts)

            # ENHANCED PROMPT: Specifically designed for extracting data from tables
            prompt = f"""You are a data extraction specialist. Your job is to find specific information from the provided context.

IMPORTANT INSTRUCTIONS:
1. Look CAREFULLY at table data first - it contains structured information
2. When you see table data with "|" separators, parse each row and column carefully
3. For questions about CGPA, GPA, grades, or academic scores, look for exact numerical values
4. If you find the requested information, state it clearly with the exact number
5. Table format example: "Name | Age | CGPA" means columns separated by |
6. Pay attention to headers and data rows in tables

Context Information:
{context}

Question: {question}

Instructions for answering:
- If you find the specific information (like CGPA/GPA), state: "The [requested info] is [exact value]"
- If the information is not in the context, respond: "I don't have that information"
- Be precise and direct

Answer:"""

            # Make request with optimized settings for factual extraction
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": 0.05,  # Very low temperature for precise extraction
                    "top_k": 10,
                    "top_p": 0.7,
                    "repeat_penalty": 1.2,
                    "stop": ["\n\n", "Context:", "Question:"]  # Stop generation at these tokens
                }
            }

            logger.info(f"Sending request to Ollama with {len(context_parts)} context parts")
            logger.debug(f"Context preview: {context[:200]}...")

            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=120
            )

            if response.status_code == 200:
                result = response.json()
                answer = result.get('response', 'No response generated')

                # Clean up the response
                answer = answer.strip()

                # Remove any repeated parts or artifacts
                if "Answer:" in answer:
                    answer = answer.split("Answer:")[-1].strip()

                logger.info(f"Generated answer: {answer}")
                return answer
            else:
                error_msg = f"Ollama API error {response.status_code}"
                try:
                    error_detail = response.json()
                    error_msg += f": {error_detail.get('error', 'Unknown error')}"
                except:
                    error_msg += f": {response.text}"
                logger.error(error_msg)
                return f"Error: {error_msg}"

        except requests.exceptions.Timeout:
            logger.error("Request timeout")
            return "Error: Request timed out. The model might be taking too long to respond."
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"Error generating response: {str(e)}"
