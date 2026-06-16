"""
LangGraph state graph for the Camera SDK RAG Agent.

State nodes:
  1. query_understand  — Analyze user intent, extract camera_brand / keywords.
  2. rag_retrieve      — Call the hybrid retrieval tool.
  3. llm_generate      — Generate the final answer with DeepSeek.
  4. END

The graph is a linear pipeline:
    query_understand → rag_retrieve → llm_generate → END

Usage:
    from agent.graph import create_agent_graph, AgentState
    graph = create_agent_graph(retriever, llm)
    result = graph.invoke(AgentState(query="How to set exposure?"))
"""

import json
import logging
from datetime import date
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from .prompts import SYSTEM_PROMPT, QUERY_UNDERSTAND_PROMPT
from .tools import rag_search, get_current_date, format_context_for_llm, set_retriever

logger = logging.getLogger(__name__)


# ============================================================================
# State definition
# ============================================================================


class AgentState(TypedDict):
    """Shared state for the LangGraph agent.

    Attributes:
        query: The original user question.
        camera_brand: Extracted or user-provided brand filter.
        keywords: Extracted technical keywords from the query.
        intent: Classified query intent.
        retrieved_context: JSON string from rag_search tool.
        formatted_context: Human-readable context for the LLM.
        answer: Final generated answer.
        error: Error message if something goes wrong.
    """

    query: str
    camera_brand: Optional[str]
    keywords: List[str]
    intent: str
    retrieved_context: str
    formatted_context: str
    answer: str
    error: Optional[str]


# ============================================================================
# Node implementations
# ============================================================================


def _create_query_understand_node(llm: ChatOpenAI):
    """Factory: create the query understanding node.

    Uses Claude to parse the user query and extract structured information
    (camera_brand, keywords, intent).
    """

    def query_understand(state: AgentState) -> AgentState:
        """Analyze user query to extract camera_brand, keywords, and intent.

        Args:
            state: Current AgentState.

        Returns:
            Updated AgentState with extracted fields.
        """
        query = state.get("query", "")
        logger.info("[query_understand] Analyzing: %s", query[:100])

        try:
            prompt = QUERY_UNDERSTAND_PROMPT.format(query=query)
            response = llm.invoke(prompt)
            content = response.content.strip()

            # Remove markdown code fences if present
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            parsed = json.loads(content)

            state["camera_brand"] = parsed.get("camera_brand") or state.get("camera_brand")
            state["keywords"] = parsed.get("keywords", [])
            state["intent"] = parsed.get("intent", "other")

            logger.info("[query_understand] brand=%s, intent=%s, keywords=%s",
                         state["camera_brand"], state["intent"], state["keywords"])

        except Exception as e:
            logger.warning("[query_understand] Failed to parse query: %s", e)
            # Graceful fallback: use empty values
            state.setdefault("camera_brand", None)
            state.setdefault("keywords", [])
            state.setdefault("intent", "other")

        return state

    return query_understand


def rag_retrieve_node(state: AgentState) -> AgentState:
    """Execute hybrid retrieval using the rag_search tool.

    Args:
        state: Current AgentState.

    Returns:
        Updated AgentState with retrieved_context and formatted_context.
    """
    query = state.get("query", "")
    camera_brand = state.get("camera_brand")
    logger.info("[rag_retrieve] Searching for: %s (brand=%s)", query[:100], camera_brand)

    try:
        retrieved_json = rag_search.invoke({
            "query": query,
            "camera_brand": camera_brand,
            "top_k": 5,
        })
        state["retrieved_context"] = retrieved_json
        state["formatted_context"] = format_context_for_llm(retrieved_json)

        logger.info("[rag_retrieve] Retrieved %d chunks",
                     len(json.loads(retrieved_json).get("results", [])))

    except Exception as e:
        logger.error("[rag_retrieve] Error: %s", e)
        state["retrieved_context"] = json.dumps({"error": str(e), "results": []})
        state["formatted_context"] = "Retrieval failed."

    return state


def _create_llm_generate_node(llm: ChatOpenAI):
    """Factory: create the answer generation node."""

    def llm_generate(state: AgentState) -> AgentState:
        """Generate the final answer using Claude with retrieved context.

        Args:
            state: Current AgentState.

        Returns:
            Updated AgentState with the final answer.
        """
        query = state.get("query", "")
        context = state.get("formatted_context", "No context available.")
        camera_brand = state.get("camera_brand", "unknown")
        current_date_str = date.today().isoformat()

        logger.info("[llm_generate] Generating answer for: %s", query[:100])

        try:
            system_msg = SYSTEM_PROMPT.format(
                current_date=current_date_str,
                retrieved_context=context,
            )

            response = llm.invoke(
                [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": query},
                ]
            )
            state["answer"] = response.content
            logger.info("[llm_generate] Answer generated (%d chars)", len(state["answer"]))

        except Exception as e:
            logger.error("[llm_generate] Error: %s", e)
            state["answer"] = f"Sorry, an error occurred while generating the answer: {e}"
            state["error"] = str(e)

        return state

    return llm_generate


# ============================================================================
# Graph builder
# ============================================================================


def create_agent_graph(
    retriever,
    llm: Optional[ChatOpenAI] = None,
    model: str = DEEPSEEK_MODEL,
    api_key: str = DEEPSEEK_API_KEY,
):
    """Build and compile the LangGraph state graph.

    Args:
        retriever: HybridRetriever instance (must be initialized with data).
        llm: Optional pre-configured ChatOpenAI instance. If omitted, one
             is created from DEEPSEEK_API_KEY and model config.
        model: DeepSeek model name (used if llm not provided).
        api_key: DeepSeek API key (used if llm not provided).

    Returns:
        Compiled LangGraph graph, ready for .invoke() or .stream().
    """
    # Wire retriever into tool
    set_retriever(retriever)

    # Create LLM if not provided
    if llm is None:
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is required. Set it in config or pass llm directly.")
        llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=DEEPSEEK_BASE_URL,
            temperature=0.2,
            max_tokens=2048,
        )
        logger.info("Created ChatOpenAI (DeepSeek): model=%s", model)

    # Create nodes
    query_understand_fn = _create_query_understand_node(llm)
    llm_generate_fn = _create_llm_generate_node(llm)

    # Build graph
    workflow = StateGraph(AgentState)

    workflow.add_node("query_understand", query_understand_fn)
    workflow.add_node("rag_retrieve", rag_retrieve_node)
    workflow.add_node("llm_generate", llm_generate_fn)

    # Set entry point
    workflow.set_entry_point("query_understand")

    # Linear pipeline edges
    workflow.add_edge("query_understand", "rag_retrieve")
    workflow.add_edge("rag_retrieve", "llm_generate")
    workflow.add_edge("llm_generate", END)

    # Compile with in-memory checkpointing
    memory = MemorySaver()
    graph = workflow.compile(checkpointer=memory)

    logger.info("LangGraph agent compiled successfully")
    return graph
