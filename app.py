"""Web app: POST /api/ask answers a question; GET / serves the page.

    uvicorn app:app --port 8000
"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag import config
from rag.answer import build_assistant
from rag.retrieval import MODES

app = FastAPI(title="RAG Policy Assistant")
STATIC = Path(__file__).parent / "static"
_assistant = None

EXAMPLES = [
    "How much parental leave do adoptive parents get?",
    "I drove my own car to visit a customer. What do I get back per mile?",
    "I left my work laptop on the train. How quickly do I have to tell someone?",
    "Can I bring my dog to the office?",
]


def assistant():
    global _assistant
    if _assistant is None:  # loads the embedding and reranking models once
        _assistant = build_assistant()
    return _assistant


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: str = "hybrid+rerank"


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info():
    a = assistant()
    return {"model": a.llm.name, "modes": MODES, "chunking": config.CHUNKING, "chunks": len(a.retriever.chunks),
            "embed_model": config.EMBED_MODEL, "rerank_model": config.RERANK_MODEL,
            "min_rerank_score": a.min_score, "examples": EXAMPLES}


@app.post("/api/ask")
def ask(body: Ask):
    if body.mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    return assistant().answer(body.question.strip(), mode=body.mode)
