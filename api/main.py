"""FastAPI wrapper around the search engine.

Loads the built-in sample corpus on startup. Endpoints:
  GET  /health
  POST /index           {documents: {id: text}}   -> add documents
  GET  /search?q=&k=&fuzzy=                          -> ranked results
  GET  /autocomplete?prefix=&k=                       -> prefix completions
  GET  /stats
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from pydantic import BaseModel

from searchlib import SearchEngine
from searchlib.corpus import SAMPLE_DOCS

engine = SearchEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.add_many(SAMPLE_DOCS)
    yield


app = FastAPI(title="mini-search-engine", version="1.0.0", lifespan=lifespan)


class IndexRequest(BaseModel):
    documents: dict[int, str]


class Hit(BaseModel):
    doc_id: int
    score: float
    text: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/index")
def index(req: IndexRequest) -> dict:
    added = 0
    for doc_id, text in req.documents.items():
        if doc_id in engine.index.doc_length:
            continue
        engine.add(doc_id, text)
        added += 1
    return {"added": added, **engine.stats()}


@app.get("/search", response_model=list[Hit])
def search(
    q: str = Query(..., min_length=1),
    k: int = Query(10, ge=1, le=50),
    fuzzy: bool = True,
) -> list[Hit]:
    results = engine.search(q, k=k, fuzzy=fuzzy)
    return [Hit(doc_id=r.doc_id, score=round(r.score, 4), text=r.text) for r in results]


@app.get("/autocomplete")
def autocomplete(prefix: str = Query(..., min_length=1), k: int = Query(5, ge=1, le=25)) -> dict:
    return {"prefix": prefix, "completions": engine.autocomplete(prefix, k)}


@app.get("/stats")
def stats() -> dict:
    return engine.stats()
