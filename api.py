import asyncio
import logging
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import BoundedSemaphore
from time import perf_counter
from typing import Literal

import anyio
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator
from starlette.concurrency import run_in_threadpool

import agent


logger = logging.getLogger(__name__)
HEALTH_CHECK_TIMEOUT = 3.0

SUGGESTED_QUESTIONS = [
    {"capability": "Semantic Search", "question": "What are people saying about Jaipur?"},
    {"capability": "Deterministic Analytics", "question": "Which post has the highest likes?"},
    {"capability": "Deterministic Analytics", "question": "What is the average number of shares?"},
    {"capability": "Metadata Filtering", "question": "Show posts with more than 1000 likes"},
    {"capability": "Comment Retrieval", "question": "Find posts about books and show their comments"},
    {"capability": "Guardrail / Abstention Test", "question": "What is the capital of Rajasthan?"},
]

# The agent intentionally returns strings. Translate only known service failures at the HTTP boundary.
AGENT_SERVICE_ERRORS = {
    "The request was rejected by the language model service. Please try rephrasing your question.": 422,
    "Language model authentication failed. Check the GROQ_API_KEY configuration.": 503,
    "The language model service is rate limited. Please try again shortly.": 429,
    "The language model request timed out. Please try again.": 504,
    "Could not connect to the language model service. Check your connection and try again.": 503,
    "The language model service returned an error. Please try again shortly.": 502,
    "The language model service encountered an error. Please try again shortly.": 502,
    "An unexpected error occurred while contacting the language model. Please try again.": 500,
    "The language model returned an invalid tool call. Please try again.": 502,
    "I couldn't produce an answer. Please try again.": 502,
}


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: StrictStr
    max_steps: StrictInt = Field(default=5, ge=1, le=agent.MAX_TOOL_STEPS)

    @field_validator("question")
    @classmethod
    def validate_question(cls, question):
        if not question.strip():
            raise ValueError("Please enter a question.")
        if len(question) > agent.MAX_QUESTION_LENGTH:
            raise ValueError(f"Question is too long. Maximum length is {agent.MAX_QUESTION_LENGTH} characters.")
        return question


class ChatResponse(BaseModel):
    answer: str
    latency_ms: float = Field(ge=0)
    status: Literal["success", "error"]


class QdrantStatus(BaseModel):
    status: Literal["connected", "unavailable"]
    mode: Literal["cloud", "local"]
    collection: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    post_count: int
    model: str
    relevance_threshold: float
    max_question_length: int
    max_tool_steps: int
    qdrant: QdrantStatus


class DateRange(BaseModel):
    start: str | None
    end: str | None


class HashtagStat(BaseModel):
    tag: str
    count: int


class SuggestedQuestion(BaseModel):
    capability: str
    question: str


class DatasetStats(BaseModel):
    total_posts: int
    total_comments: int
    date_range: DateRange
    top_hashtags: list[HashtagStat]
    suggested_questions: list[SuggestedQuestion]


class ChatBodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] != "POST"
                or scope["path"] != "/api/chat"):
            return await self.app(scope, receive, send)
        limit = max(32_768, agent.MAX_QUESTION_LENGTH * 12 + 2_048)
        chunks, size = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > limit:
                response = JSONResponse(status_code=413, content={"detail": "Request body is too large."})
                return await response(scope, receive, send)
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)
        delivered = False

        async def buffered_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        return await self.app(scope, buffered_receive, send)


def _allowed_origins():
    raw = os.getenv("ALLOWED_ORIGINS") or "http://localhost:5173,*"
    return list(dict.fromkeys(origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()))


@asynccontextmanager
async def lifespan(application):
    level = os.getenv("SOCIALRAG_LOG_LEVEL", "INFO").upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        level = "INFO"
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    agent.logger.setLevel(level)
    application.state.ready = False
    application.state.chat_slots = BoundedSemaphore(4)
    application.state.vector_store = None
    # Keep one worker available for health probes while four chat requests are active.
    executor = ThreadPoolExecutor(max_workers=5, thread_name_prefix="socialrag")
    application.state.executor = executor
    try:
        await asyncio.wrap_future(executor.submit(agent.init_agent))
        store = agent._get_vector_store()
        await asyncio.wrap_future(executor.submit(store._get_client))
        if agent.llm is None:
            # Bound upstream network waits without changing the agent's execution loop.
            agent.llm = agent.Groq(timeout=30.0, max_retries=0)
        application.state.vector_store = store
        application.state.ready = True
        logger.info("SocialRAG ready with %d validated posts", len(agent.POSTS))
        yield
    finally:
        application.state.ready = False

        async def drain_and_close():
            # A cancelled HTTP waiter does not stop its Python worker or release its clients.
            await run_in_threadpool(executor.shutdown, wait=True, cancel_futures=True)
            try:
                await run_in_threadpool(agent.close_agent)
            except Exception:
                logger.exception("Application client cleanup failed")

        with anyio.CancelScope(shield=True):
            cleanup = asyncio.create_task(drain_and_close())
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await asyncio.shield(cleanup)
                raise


app = FastAPI(title="SocialRAG API", version="1.0.0", lifespan=lifespan)
app.state.ready = False
app.add_middleware(ChatBodyLimit)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
    max_age=600,
)


@app.middleware("http")
async def response_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request, error):
    first = error.errors()[0]
    message = first["msg"].removeprefix("Value error, ")
    if first["loc"][-1] == "max_steps":
        message = (f"The tool execution limit must not exceed {agent.MAX_TOOL_STEPS}."
                   if first["type"] == "less_than_equal"
                   else "The tool execution limit must be a positive integer.")
    elif first["loc"][-1] == "question" and first["type"] == "string_type":
        message = "Question must be a string."
    return JSONResponse(status_code=422, content={"detail": message})


@app.get("/health", response_model=HealthResponse)
async def health(request: Request, response: Response):
    store = getattr(request.app.state, "vector_store", None)
    connected = False
    if request.app.state.ready and store is not None:
        try:
            def probe():
                return store._get_client().get_collection(store.COLLECTION)

            await asyncio.wait_for(
                asyncio.wrap_future(request.app.state.executor.submit(probe)),
                timeout=HEALTH_CHECK_TIMEOUT,
            )
            connected = True
        except Exception:
            logger.warning("Qdrant health check failed", exc_info=True)
    if not connected:
        response.status_code = 503
    return HealthResponse(
        status="ok" if connected else "degraded",
        post_count=len(agent.POSTS), model=agent.MODEL,
        relevance_threshold=agent.MIN_RELEVANCE_SCORE,
        max_question_length=agent.MAX_QUESTION_LENGTH, max_tool_steps=agent.MAX_TOOL_STEPS,
        qdrant=QdrantStatus(
            status="connected" if connected else "unavailable",
            mode="cloud" if os.getenv("QDRANT_URL", "").strip() else "local",
            collection=getattr(store, "COLLECTION", os.getenv("QDRANT_COLLECTION", "social")),
        ),
    )


@app.get("/api/dataset/stats", response_model=DatasetStats)
def dataset_stats(request: Request):
    if not request.app.state.ready:
        raise HTTPException(status_code=503, detail="The dataset is not ready. Please try again shortly.")
    posts = agent.POSTS
    dates = [post["date"] for post in posts]
    hashtags = Counter(
        tag.lstrip("#") for post in posts for tag in post["hashtags"] if tag.strip()
    )
    top_hashtags = sorted(hashtags.items(), key=lambda item: (-item[1], item[0]))[:8]
    return DatasetStats(
        total_posts=len(posts), total_comments=sum(len(post["comments"]) for post in posts),
        date_range=DateRange(start=min(dates) if dates else None, end=max(dates) if dates else None),
        top_hashtags=[HashtagStat(tag=tag, count=count) for tag, count in top_hashtags],
        suggested_questions=[SuggestedQuestion(**item) for item in SUGGESTED_QUESTIONS],
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request):
    if not request.app.state.ready:
        raise HTTPException(status_code=503, detail="The agent is not ready. Please try again shortly.")
    slots = request.app.state.chat_slots
    if not slots.acquire(blocking=False):
        raise HTTPException(
            status_code=429, detail="The server is busy. Please try again shortly.",
            headers={"Retry-After": "5"},
        )
    started = perf_counter()
    try:
        future = request.app.state.executor.submit(
            agent.ask, payload.question, max_steps=payload.max_steps
        )
    except Exception:
        slots.release()
        raise HTTPException(status_code=503, detail="The agent is shutting down. Please try again shortly.")
    # Release capacity only when the actual work finishes, even if the browser disconnects.
    future.add_done_callback(lambda completed: slots.release())
    try:
        answer = await asyncio.wrap_future(future)
        if not isinstance(answer, str):
            raise TypeError("Agent returned a non-text answer")
    except Exception:
        logger.exception("Chat request failed")
        return JSONResponse(status_code=500, content=ChatResponse(
            answer="The chat request failed. Please try again.",
            latency_ms=round((perf_counter() - started) * 1000, 2), status="error",
        ).model_dump())
    code = AGENT_SERVICE_ERRORS.get(answer, 200)
    result = ChatResponse(
        answer=answer, latency_ms=round((perf_counter() - started) * 1000, 2),
        status="success" if code == 200 else "error",
    )
    if code != 200:
        return JSONResponse(status_code=code, content=result.model_dump(),
                            headers={"Retry-After": "30"} if code == 429 else None)
    return result
