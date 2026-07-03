import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.agent import handle_chat
from app.catalog import Catalog
from app.schemas import ChatRequest, ChatResponse, HealthResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("shl-recommender")

CATALOG_PATH = os.getenv("CATALOG_PATH", str(Path(__file__).resolve().parent.parent / "data" / "catalog.json"))

_catalog: Catalog | None = None


def _load_catalog() -> None:
    global _catalog
    _catalog = Catalog.load(CATALOG_PATH)
    logger.info("Loaded catalog with %d items from %s", len(_catalog.items), CATALOG_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_catalog()
    yield


app = FastAPI(title="SHL Assessment Recommender", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    start = time.monotonic()
    try:
        result = handle_chat(req.messages, _catalog)
    except Exception:
        logger.exception("agent failed, returning safe fallback")
        result = {
            "reply": "Sorry, I hit an internal error processing that. Could you rephrase, or tell me "
                     "the role and skills you're hiring for?",
            "recommendations": [],
            "end_of_conversation": False,
        }
    elapsed = time.monotonic() - start
    logger.info("chat handled in %.2fs, %d recommendations", elapsed, len(result.get("recommendations", [])))
    return ChatResponse(**result)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("unhandled exception")
    return JSONResponse(
        status_code=200,
        content={
            "reply": "Sorry, something went wrong on my end. Could you tell me the role you're hiring for?",
            "recommendations": [],
            "end_of_conversation": False,
        },
    )
