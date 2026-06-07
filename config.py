import os

DATA_ROOT = os.getenv("RAG_DATA_ROOT", "data")
PDF_FOLDER = os.getenv("RAG_PDF_FOLDER", os.path.join(DATA_ROOT, "pdfs"))
FAISS_INDEX_PATH = os.getenv("RAG_FAISS_INDEX_PATH", os.path.join(DATA_ROOT, "faiss", "index.faiss"))
REDIS_HOST = os.getenv("RAG_REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("RAG_REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("RAG_REDIS_DB", "0"))
EMBEDDING_MODEL_NAME = os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL_NAME = os.getenv("RAG_LLM_MODEL", "gpt2")
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))
BATCH_SIZE = int(os.getenv("RAG_BATCH_SIZE", "64"))
TOP_K = int(os.getenv("RAG_TOP_K", "5"))
MAX_CONTEXT_TOKENS = int(os.getenv("RAG_MAX_CONTEXT_TOKENS", "1400"))
MAX_MERGE_WORDS = int(os.getenv("RAG_MAX_MERGE_WORDS", "1200"))
RRF_K = int(os.getenv("RAG_RRF_K", "60"))
LOG_LEVEL = os.getenv("RAG_LOG_LEVEL", "INFO")

SUPPORTED_EMBEDDING_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-m3"
]

SUPPORTED_LLM_MODELS = [
    "glm-4",
    "qwen",
    "mistral",
    "gpt2"
]
