# =========================================
# MODULE: FastAPI Backend
# Purpose: Serve RAG pipeline as REST API
# =========================================

import os
import sys
import time
import logging
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from query import MedicalRAG

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Medical RAG API")

# -------- Load RAG once at startup --------
logger.info("Loading Medical RAG system...")
rag = MedicalRAG()
logger.info("RAG system ready")

# -------- Static files --------
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR  = os.path.join(BASE_DIR, "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# -------- Request/Response Models --------
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    response_time: float

# -------- Routes --------
@app.get("/")
def serve_ui():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

@app.post("/query", response_model=QueryResponse)
def handle_query(request: QueryRequest):
    if not request.query.strip():
        return QueryResponse(
            answer="Please enter a valid question.",
            sources=[],
            response_time=0.0
        )
    start = time.time()
    answer, sources = rag.answer(request.query)
    elapsed = round(time.time() - start, 2)

    return QueryResponse(
        answer=answer,
        sources=sources,
        response_time=elapsed
    )

@app.get("/health")
def health_check():
    return {"status": "ok"}