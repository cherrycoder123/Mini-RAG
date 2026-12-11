"""
LLM service: Groq LLM integration for grounded answer generation.
"""
import time
import re
from typing import List, Dict, Any
from groq import Groq
import tiktoken

from app.config import settings
from app.models import RetrievedChunk, Citation, AnswerResponse


# Pricing per 1M tokens (Groq LLaMA 3.3 70B)
COST_PER_1M_INPUT_TOKENS = 0.59
COST_PER_1M_OUTPUT_TOKENS = 0.79
MAX_INPUT_TOKENS = 5500
MAX_OUTPUT_TOKENS = 1000


SYSTEM_PROMPT = """You are a precise, document-grounded AI assistant.
Your task is to answer the user's question using ONLY the provided document chunks below.

GUIDELINES:
1. Base your answer STRICTLY on the retrieved context chunks provided.
2. If the context does not contain enough information to answer the question, respond with:
   "I couldn't find enough information in the uploaded documents to answer this question."
3. Include inline numerical citations like [1], [2] immediately following claims derived from context chunks.
4. Each citation number [N] must map to the corresponding chunk in the context list (1-indexed).
5. Never fabricate answers, facts, or citations.
6. Be concise, direct, and factual. Do not refer to "the context chunks" directly in your prose; present facts naturally.

CONTEXT CHUNKS:
{context_str}
"""


class LLMService:
    """Handles LLM answer generation with grounded citations."""

    def __init__(self):
        self.client = Groq(api_key=settings.groq_api_key)
        self.model = settings.llm_model

    def _format_context(
        self, query: str, chunks: List[RetrievedChunk]
    ) -> tuple[str, List[RetrievedChunk]]:
        """Fit numbered context blocks within the model's input token budget."""
        encoding = tiktoken.get_encoding("cl100k_base")
        encode = lambda text: encoding.encode(text, disallowed_special=())
        prompt_overhead = len(encode(SYSTEM_PROMPT.format(context_str="")))
        remaining_tokens = MAX_INPUT_TOKENS - prompt_overhead - len(encode(query))
        per_chunk_budget = max(1, remaining_tokens // len(chunks)) if chunks else 0
        formatted = []
        included_chunks = []
        for idx, chunk in enumerate(chunks, 1):
            source_info = f"Source: {chunk.metadata.title}"
            if chunk.metadata.page_number:
                source_info += f" (Page {chunk.metadata.page_number})"
            source_info += f" (Position {chunk.metadata.position})"
            prefix = f"[{idx}] {source_info}\n"
            prefix_tokens = len(encode(prefix))
            separator_tokens = len(encode("\n\n")) if formatted else 0
            available_tokens = min(
                remaining_tokens - prefix_tokens - separator_tokens,
                per_chunk_budget - prefix_tokens - separator_tokens,
            )
            if available_tokens <= 0:
                break

            chunk_tokens = encode(chunk.text)
            included_tokens = chunk_tokens[:available_tokens]
            formatted.append(prefix + encoding.decode(included_tokens))
            included_chunks.append(chunk)
            remaining_tokens -= prefix_tokens + separator_tokens + len(included_tokens)

        return "\n\n".join(formatted), included_chunks

    def _extract_citations(
        self, answer: str, chunks: List[RetrievedChunk]
    ) -> List[Citation]:
        """Extract citations used in the answer."""
        citations = []
        # Find all [N] references
        matches = re.findall(r"\[(\d+)\]", answer)
        seen_indices = set()

        for match_str in matches:
            idx = int(match_str)
            if idx in seen_indices:
                continue
            seen_indices.add(idx)

            if 1 <= idx <= len(chunks):
                chunk = chunks[idx - 1]
                snippet = chunk.text[:300] + "..." if len(chunk.text) > 300 else chunk.text
                citations.append(Citation(
                    index=idx,
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    snippet=snippet,
                    title=chunk.metadata.title,
                    page_number=chunk.metadata.page_number,
                ))

        return citations

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate estimated cost in USD."""
        input_cost = (input_tokens / 1_000_000) * COST_PER_1M_INPUT_TOKENS
        output_cost = (output_tokens / 1_000_000) * COST_PER_1M_OUTPUT_TOKENS
        return round(input_cost + output_cost, 6)

    def _is_no_answer(self, answer: str) -> bool:
        """Check if the answer indicates no information found."""
        no_answer_phrases = [
            "couldn't find enough information",
            "cannot answer",
            "not enough information",
            "no relevant information",
            "does not contain",
            "missing from the",
        ]
        answer_lower = answer.lower()
        return any(phrase in answer_lower for phrase in no_answer_phrases)

    def generate_answer(
        self,
        query: str,
        retrieved_chunks: List[RetrievedChunk],
        reranked_chunks: List[RetrievedChunk],
        retrieval_time_ms: float,
        rerank_time_ms: float,
        reranker_used: bool = True,
    ) -> AnswerResponse:
        """
        Generate grounded answer using reranked chunks context.
        """
        start_time = time.perf_counter()

        # Handle empty context
        if not reranked_chunks:
            return AnswerResponse(
                question=query,
                answer="I couldn't find enough information in the uploaded documents to answer this question.",
                citations=[],
                source_snippets=[],
                retrieved_chunks=retrieved_chunks,
                reranked_chunks=[],
                retrieval_count=len(retrieved_chunks),
                processing_time_ms=(time.perf_counter() - start_time) * 1000 + retrieval_time_ms + rerank_time_ms,
                token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                cost_estimate_usd=0.0,
                reranker_used=reranker_used,
                llm_model=self.model,
                no_answer=True,
            )

        # Format context
        context_str, context_chunks = self._format_context(query, reranked_chunks)
        system_prompt = SYSTEM_PROMPT.format(context_str=context_str)

        # Call Groq LLM
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                temperature=0.1,
                max_tokens=MAX_OUTPUT_TOKENS,
            )

            answer_text = response.choices[0].message.content
            usage = response.usage

            # Token usage breakdown
            token_usage = {
                "input_tokens": usage.prompt_tokens,
                "output_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            }

            # Calculate cost estimate
            cost = self._calculate_cost(usage.prompt_tokens, usage.completion_tokens)

            # Extract citations
            citations = self._extract_citations(answer_text, context_chunks)

            # Build source snippets list
            source_snippets = [
                {
                    "index": idx + 1,
                    "title": chunk.metadata.title,
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "text": chunk.text,
                    "rerank_score": chunk.rerank_score,
                    "vector_score": chunk.vector_score,
                    "page_number": chunk.metadata.page_number,
                }
                for idx, chunk in enumerate(context_chunks)
            ]

            no_answer = self._is_no_answer(answer_text)

            total_time_ms = ((time.perf_counter() - start_time) * 1000) + retrieval_time_ms + rerank_time_ms

            return AnswerResponse(
                question=query,
                answer=answer_text,
                citations=citations,
                source_snippets=source_snippets,
                retrieved_chunks=retrieved_chunks,
                reranked_chunks=context_chunks,
                retrieval_count=len(retrieved_chunks),
                processing_time_ms=round(total_time_ms, 2),
                token_usage=token_usage,
                cost_estimate_usd=cost,
                reranker_used=reranker_used,
                llm_model=self.model,
                no_answer=no_answer,
            )

        except Exception as e:
            # LLM failure - return error response
            total_time_ms = ((time.perf_counter() - start_time) * 1000) + retrieval_time_ms + rerank_time_ms
            return AnswerResponse(
                question=query,
                answer=f"Error generating answer: {str(e)}",
                citations=[],
                source_snippets=[],
                retrieved_chunks=retrieved_chunks,
                reranked_chunks=reranked_chunks,
                retrieval_count=len(retrieved_chunks),
                processing_time_ms=round(total_time_ms, 2),
                token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                cost_estimate_usd=0.0,
                reranker_used=reranker_used,
                llm_model=self.model,
                no_answer=True,
            )

    def get_config(self) -> dict:
        """Return LLM configuration."""
        return {
            "model": self.model,
            "provider": "Groq",
            "temperature": 0.1,
            "max_tokens": MAX_OUTPUT_TOKENS,
        }


# Singleton instance
llm_service = LLMService()