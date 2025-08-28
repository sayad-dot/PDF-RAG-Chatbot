#!/usr/bin/env python3
"""
Enhanced Local LLM Client using Ollama with improved prompting and response handling
"""
import requests
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
import re
import time

logger = logging.getLogger(__name__)


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "phi:2.7b"):
        """Initialize with your available model"""
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.model_info = self._get_model_info()
        logger.info(f"Initialized Ollama client with model: {model}")

    def _get_model_info(self) -> Dict[str, Any]:
        """Get information about the model"""
        try:
            response = requests.get(f"{self.base_url}/api/show",
                                    json={"name": self.model},
                                    timeout=5)
            if response.status_code == 200:
                return response.json()
        except:
            pass
        return {}

    def is_available(self) -> bool:
        """Check if Ollama service is available"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'] for m in models]
                if self.model not in model_names:
                    logger.warning(f"Model {self.model} not found. Available: {model_names}")
                return True
        except:
            return False

    def generate_response(self,
                          context_chunks: List[str],
                          question: str,
                          max_tokens: int = 500,
                          response_type: str = "default") -> str:
        """Enhanced response generation with better context handling and prompting"""
        try:
            # Analyze question type
            q_type = self._analyze_question_type(question)

            # Prepare context with intelligent filtering
            prepared_context = self._prepare_context(context_chunks, question, q_type)

            # Generate prompt based on question type
            prompt = self._create_prompt(prepared_context, question, q_type, response_type)

            # Make request with optimized settings
            payload = self._create_payload(prompt, q_type, max_tokens)

            logger.info(f"Sending request for {q_type} question type")
            logger.debug(f"Using {len(prepared_context)} context sections")

            # Make the request with retry logic
            response = self._make_request_with_retry(payload)

            if response and response.status_code == 200:
                result = response.json()
                answer = result.get('response', 'No response generated')

                # Post-process the answer
                answer = self._post_process_answer(answer, q_type)

                logger.info(f"Generated answer: {answer[:100]}...")
                return answer
            else:
                return self._handle_error(response)

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"Error generating response: {str(e)}"

    def _analyze_question_type(self, question: str) -> str:
        """Analyze the type of question being asked"""
        q_lower = question.lower()

        # Data extraction patterns
        data_patterns = ['what is', 'what are', 'how much', 'how many', 'when', 'where',
                         'cgpa', 'gpa', 'score', 'grade', 'marks', 'percentage', 'number',
                         'value', 'amount', 'total', 'average', 'statistics']

        # Explanation patterns
        explain_patterns = ['explain', 'describe', 'how does', 'why', 'what does',
                            'elaborate', 'discuss', 'analyze']

        # List patterns
        list_patterns = ['list', 'enumerate', 'name all', 'what are all', 'show all']

        # Yes/No patterns
        yesno_patterns = ['is', 'are', 'can', 'does', 'do', 'will', 'would', 'should']

        if any(pattern in q_lower for pattern in data_patterns):
            return "data_extraction"
        elif any(pattern in q_lower for pattern in explain_patterns):
            return "explanation"
        elif any(pattern in q_lower for pattern in list_patterns):
            return "listing"
        elif q_lower.split()[0] in yesno_patterns and '?' in question:
            return "yes_no"
        else:
            return "general"

    def _prepare_context(self, chunks: List[str], question: str, q_type: str) -> List[Dict[str, str]]:
        """Prepare and structure context based on question type"""
        prepared = []

        for i, chunk in enumerate(chunks[:8]):  # Process top 8 chunks
            chunk_clean = chunk.strip()

            # Classify chunk content
            chunk_type = "text"
            if "Table" in chunk_clean or "|" in chunk_clean:
                chunk_type = "table"
            elif any(keyword in chunk_clean.lower() for keyword in ['figure', 'image', 'chart']):
                chunk_type = "figure"

            # Calculate relevance score
            relevance = self._calculate_chunk_relevance(chunk_clean, question)

            prepared.append({
                'content': chunk_clean,
                'type': chunk_type,
                'relevance': relevance,
                'index': i
            })

        # Sort by relevance for data extraction questions
        if q_type == "data_extraction":
            prepared.sort(key=lambda x: x['relevance'], reverse=True)

        return prepared[:6]  # Return top 6 most relevant

    def _calculate_chunk_relevance(self, chunk: str, question: str) -> float:
        """Calculate relevance score between chunk and question"""
        chunk_lower = chunk.lower()
        q_lower = question.lower()

        # Extract keywords from question
        q_words = set(q_lower.split())
        important_words = {w for w in q_words if len(w) > 3}

        # Count matches
        matches = sum(1 for word in important_words if word in chunk_lower)

        # Boost for exact phrase matches
        if any(phrase in chunk_lower for phrase in [q_lower[:20], q_lower[-20:]]):
            matches += 3

        return matches

    def _create_prompt(self, context: List[Dict], question: str, q_type: str, response_type: str) -> str:
        """Create optimized prompt based on question type"""

        # Format context sections
        context_parts = []
        for ctx in context:
            if ctx['type'] == 'table':
                context_parts.append(f"[TABLE DATA]\n{ctx['content']}\n[END TABLE]")
            else:
                context_parts.append(f"[TEXT DATA]\n{ctx['content']}\n[END TEXT]")

        formatted_context = "\n\n".join(context_parts)

        # Create type-specific prompts
        if q_type == "data_extraction":
            prompt = f"""You are a precise data extraction assistant. Extract ONLY the specific information requested.

CONTEXT:
{formatted_context}

QUESTION: {question}

INSTRUCTIONS:
1. Look for the EXACT information requested
2. If it's in a table, extract the precise value
3. If found, state: "The [requested item] is [exact value]"
4. If not found, state: "This information is not available in the provided context"
5. Do NOT add explanations unless specifically asked
6. Be precise with numbers, names, and values

ANSWER:"""

        elif q_type == "explanation":
            prompt = f"""You are a helpful assistant explaining information from documents.

CONTEXT:
{formatted_context}

QUESTION: {question}

INSTRUCTIONS:
1. Provide a clear, structured explanation
2. Use information from the context
3. Be comprehensive but concise
4. Use examples from the context if available
5. Structure with paragraphs for clarity

ANSWER:"""

        elif q_type == "listing":
            prompt = f"""You are an assistant that creates organized lists from document content.

CONTEXT:
{formatted_context}

QUESTION: {question}

INSTRUCTIONS:
1. Create a clear, numbered or bulleted list
2. Include all relevant items from the context
3. Be complete but avoid repetition
4. Add brief descriptions if helpful

ANSWER:"""

        elif q_type == "yes_no":
            prompt = f"""You are a precise assistant answering yes/no questions.

CONTEXT:
{formatted_context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer with "Yes" or "No" first
2. Then provide a brief explanation (1-2 sentences)
3. Base your answer ONLY on the context provided

ANSWER:"""

        else:  # general
            prompt = f"""You are a helpful assistant answering questions from documents.

CONTEXT:
{formatted_context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer based on the provided context
2. Be accurate and concise
3. If information is not available, say so clearly

ANSWER:"""

        return prompt

    def _create_payload(self, prompt: str, q_type: str, max_tokens: int) -> Dict[str, Any]:
        """Create optimized payload based on question type"""

        # Adjust parameters based on question type
        if q_type == "data_extraction":
            temperature = 0.01  # Very low for precise extraction
            top_k = 5
            top_p = 0.5
        elif q_type == "yes_no":
            temperature = 0.05
            top_k = 10
            top_p = 0.6
        elif q_type == "explanation":
            temperature = 0.3  # Slightly higher for explanations
            top_k = 40
            top_p = 0.8
        else:
            temperature = 0.2
            top_k = 20
            top_p = 0.7

        return {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "repeat_penalty": 1.1,
                "stop": ["\n\nQUESTION:", "\n\nCONTEXT:", "Human:", "User:"]
            }
        }

    def _make_request_with_retry(self, payload: Dict, max_retries: int = 2) -> Optional[requests.Response]:
        """Make request with retry logic"""
        for attempt in range(max_retries + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                    timeout=120 if attempt == 0 else 180  # Increase timeout on retry
                )
                return response
            except requests.exceptions.Timeout:
                if attempt < max_retries:
                    logger.warning(f"Request timeout, retrying... (attempt {attempt + 1})")
                    time.sleep(2)
                else:
                    logger.error("Request timeout after all retries")
                    return None
            except Exception as e:
                logger.error(f"Request error: {e}")
                return None

    def _post_process_answer(self, answer: str, q_type: str) -> str:
        """Post-process the generated answer"""
        # Clean up the answer
        answer = answer.strip()

        # Remove any instruction leakage
        if "INSTRUCTIONS:" in answer or "CONTEXT:" in answer:
            answer = answer.split("INSTRUCTIONS:")[0].split("CONTEXT:")[0].strip()

        # Remove any trailing incomplete sentences
        if answer and not answer[-1] in '.!?':
            # Find last complete sentence
            last_period = answer.rfind('.')
            if last_period > len(answer) * 0.5:  # If we're not cutting too much
                answer = answer[:last_period + 1]

        # Format based on type
        if q_type == "data_extraction" and not answer:
            answer = "The requested information could not be found in the provided context."
        elif q_type == "yes_no" and answer.lower().startswith(('yes', 'no')):
            # Ensure proper capitalization
            answer = answer[0].upper() + answer[1:]

        return answer

    def _handle_error(self, response: Optional[requests.Response]) -> str:
        """Handle error responses"""
        if response is None:
            return "Error: Request timed out. Please try again."

        error_msg = f"Error: Request failed with status {response.status_code}"
        try:
            error_detail = response.json()
            error_msg += f": {error_detail.get('error', 'Unknown error')}"
        except:
            error_msg += f": {response.text[:200] if response.text else 'Unknown error'}"

        logger.error(error_msg)
        return error_msg

    def get_model_capabilities(self) -> Dict[str, Any]:
        """Get information about model capabilities"""
        return {
            "model": self.model,
            "context_window": self.model_info.get("context_length", 2048),
            "parameters": self.model_info.get("parameter_size", "unknown"),
            "family": self.model_info.get("family", "unknown"),
            "available": self.is_available()
        }