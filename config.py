"""
Camera SDK RAG Agent - Configuration Module
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).resolve().parent / ".env"
    if _env_path.exists():
        load_dotenv(_env_path)
except ImportError:
    pass

# Qdrant
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "camera_sdk_collection")
QDRANT_VECTOR_DIM = int(os.getenv("QDRANT_VECTOR_DIM", "1024"))
QDRANT_DISTANCE_METRIC = os.getenv("QDRANT_DISTANCE_METRIC", "Cosine")

# Embedding
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "BAAI/bge-m3")
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cpu")
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))

# Chunking
CHUNK_SIZE_TOKENS = int(os.getenv("CHUNK_SIZE_TOKENS", "512"))
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", "64"))

# Retrieval
VECTOR_TOP_K = int(os.getenv("VECTOR_TOP_K", "20"))
BM25_TOP_K = int(os.getenv("BM25_TOP_K", "20"))
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "5"))
FUSION_K = int(os.getenv("FUSION_K", "60"))

# ============================================================================
# DeepSeek API Configuration
# ============================================================================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
SDK_DOCS_DIR = PROJECT_ROOT / "sdk_docs"


def validate_config() -> bool:
    if not DEEPSEEK_API_KEY:
        raise ValueError(
            "DEEPSEEK_API_KEY is not set. "
            "Set it via environment variable or in a .env file."
        )
    return True


def print_config():
    key_masked = DEEPSEEK_API_KEY[:8] + "..." + DEEPSEEK_API_KEY[-4:] if DEEPSEEK_API_KEY else "NOT SET"
    print(f"Qdrant:          {QDRANT_HOST}:{QDRANT_PORT}")
    print(f"Collection:      {QDRANT_COLLECTION_NAME}")
    print(f"Embed Model:     {EMBED_MODEL_NAME}")
    print(f"Embed Device:    {EMBED_DEVICE}")
    print(f"Chunk Size:      {CHUNK_SIZE_TOKENS} tokens (overlap {CHUNK_OVERLAP_TOKENS})")
    print(f"Retrieval:       vector_top{VECTOR_TOP_K} + bm25_top{BM25_TOP_K} → fusion_top{FINAL_TOP_K}")
    print(f"DeepSeek Model:  {DEEPSEEK_MODEL}")
    print(f"API Key:         {key_masked}")
    print(f"Docs Directory:  {SDK_DOCS_DIR}")
