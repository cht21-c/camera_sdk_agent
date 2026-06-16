"""
Chainlit chat UI for Camera SDK RAG Agent.

Usage:
    chainlit run chat_ui.py
"""

import chainlit as cl
from config import (
    validate_config,
    DEEPSEEK_API_KEY,
    DEEPSEEK_MODEL,
)
from ingestion.embedder import Embedder
from store.qdrant_store import QdrantStore
from retrieval.retriever import HybridRetriever
from agent.graph import create_agent_graph, AgentState


# ---------------------------------------------------------------------------
# Agent settings
# ---------------------------------------------------------------------------

BRANDS = ["全部品牌", "dahua", "haikang"]


@cl.on_chat_start
async def on_chat_start():
    """Initialize agent components once per session."""
    validate_config()

    store = QdrantStore()
    if store.count_points() == 0:
        await cl.Message(
            content="⚠ Qdrant 集合为空，请先运行 `python ingest_pipeline.py`。"
        ).send()
        return

    embedder = Embedder()
    retriever = HybridRetriever(store, embedder)

    graph = create_agent_graph(
        retriever=retriever,
        model=DEEPSEEK_MODEL,
        api_key=DEEPSEEK_API_KEY,
    )

    cl.user_session.set("graph", graph)
    cl.user_session.set("camera_brand", None)

    # Brand switcher — click a button to filter
    settings = await cl.ChatSettings(
        [
            cl.input_widget.Select(
                id="brand",
                label="相机品牌过滤",
                values=BRANDS,
                initial_index=0,
            ),
        ]
    ).send()

    await cl.Message(
        content="👋 **Camera SDK RAG Agent 已就绪！**\n\n"
                "你可以提问：\n"
                "- 如何初始化海康相机？\n"
                "- 大华相机怎么抓图？\n"
                "- 设置曝光时间的参数是什么？\n"
                "\n底部下拉框可切换品牌过滤。"
    ).send()


# ---------------------------------------------------------------------------
# Settings change
# ---------------------------------------------------------------------------


@cl.on_settings_update
async def on_settings_update(settings):
    brand = settings["brand"]
    if brand == "全部品牌":
        cl.user_session.set("camera_brand", None)
        await cl.Message(content="✓ 品牌过滤已清除（搜索全部品牌）").send()
    else:
        cl.user_session.set("camera_brand", brand)
        await cl.Message(content=f"✓ 已切换到 **{brand}** 品牌").send()


# ---------------------------------------------------------------------------
# Message handler
# ---------------------------------------------------------------------------


@cl.on_message
async def on_message(message: cl.Message):
    graph = cl.user_session.get("graph")
    if graph is None:
        await cl.Message(content="Agent 未初始化，请刷新页面。").send()
        return

    brand = cl.user_session.get("camera_brand", None)
    state: AgentState = {
        "query": message.content,
        "camera_brand": brand,
        "keywords": [],
        "intent": "",
        "retrieved_context": "",
        "formatted_context": "",
        "answer": "",
        "error": None,
    }

    msg = cl.Message(content="")
    await msg.send()

    thread = {"configurable": {"thread_id": cl.user_session.get("id")}}

    try:
        result = graph.invoke(state, config=thread)
        msg.content = result["answer"]
    except Exception as e:
        msg.content = f"❌ 出错：{e}"

    await msg.update()
