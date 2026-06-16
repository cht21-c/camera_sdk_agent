"""
LangGraph tool definitions for the Camera SDK RAG Agent.

The primary tool is `rag_search` which wraps the hybrid retriever
and returns formatted context for the LLM.
"""

import json
import logging
from datetime import date
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# Global retriever reference — set by the graph builder at startup.
_retriever = None


def set_retriever(retriever):
    """Set the global retriever instance for tool use.

    Args:
        retriever: HybridRetriever instance.
    """
    global _retriever
    _retriever = retriever


@tool
def rag_search(
    query: str,
    camera_brand: Optional[str] = None,
    top_k: int = 5,
) -> str:
    """Search the Camera SDK documentation using hybrid retrieval.

    This tool searches through indexed SDK documentation chunks using
    a combination of vector similarity and BM25 keyword matching.

    Args:
        query: The search query (natural language, e.g. "How to set exposure time?").
        camera_brand: Optional camera brand filter (e.g. "Basler", "HikVision").
        top_k: Number of top results to return (default 5).

    Returns:
        A JSON string containing the top-k retrieved chunks with metadata.
    """
    global _retriever

    if _retriever is None:
        return json.dumps({
            "error": "Retriever not initialized. Please run document ingestion first.",
            "results": [],
        })

    try:
        results = _retriever.retrieve(
            query=query,
            camera_brand=camera_brand,
            top_k=top_k,
        )

        # Format results for LLM consumption
        formatted: List[Dict[str, Any]] = []
        for r in results:
            formatted.append({
                "function_name": r.get("function_name", "unknown"),
                "category": r.get("category", "general"),
                "camera_brand": r.get("camera_brand", "unknown"),
                "sdk_version": r.get("sdk_version", "unknown"),
                "source_file": r.get("source_file", ""),
                "text": r.get("text", ""),
                "relevance_score": r.get("rrf_score", r.get("score", 0)),
            })

        return json.dumps({
            "count": len(formatted),
            "results": formatted,
        }, ensure_ascii=False, indent=2)

    except Exception as e:
        logger.error("rag_search tool error: %s", e)
        return json.dumps({
            "error": str(e),
            "results": [],
        })


def format_context_for_llm(results_json: str) -> str:
    """Convert the JSON results from rag_search into a readable context string.

    Args:
        results_json: JSON string from rag_search tool.

    Returns:
        Formatted context string for the LLM prompt.
    """
    try:
        data = json.loads(results_json)
    except json.JSONDecodeError:
        return "No context available (error parsing retrieval results)."

    results = data.get("results", [])
    if not results:
        return "No relevant SDK documentation chunks found."

    lines: List[str] = []
    for i, r in enumerate(results, 1):
        lines.append(f"--- Chunk {i} ---")
        lines.append(f"Function: {r.get('function_name', 'N/A')}")
        lines.append(f"Category: {r.get('category', 'N/A')}")
        lines.append(f"Brand: {r.get('camera_brand', 'N/A')} (SDK v{r.get('sdk_version', '?')})")
        lines.append(f"Source: {r.get('source_file', 'N/A')}")
        lines.append(f"Relevance: {r.get('relevance_score', 0):.4f}")
        lines.append("")
        lines.append(r.get("text", ""))
        lines.append("")

    return "\n".join(lines)


@tool
def get_current_date() -> str:
    """Return today's date as a string (YYYY-MM-DD)."""
    return date.today().isoformat()
