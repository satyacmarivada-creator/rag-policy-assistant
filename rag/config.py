"""Settings, all from environment variables, so switching model or provider needs no code change."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT / "docs" / "policies"))

# Retrieval (local ONNX models through fastembed; downloaded once, ~200 MB in all)
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
CHUNKING = os.getenv("CHUNKING", "section")          # section | section-plain | fixed
TOP_K = int(os.getenv("TOP_K", "4"))                   # passages given to the model
CANDIDATES = int(os.getenv("CANDIDATES", "10"))        # passages each retriever returns; all are reranked
# Below this reranker score the documents are taken not to cover the question, and no model is asked.
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "-8.0"))   # calibrated in eval/results.md

# Answer generation: ollama (default, local) | bedrock | anthropic
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")
