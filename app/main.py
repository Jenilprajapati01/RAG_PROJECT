"""FastAPI entrypoint: ``uvicorn app.main:app --reload``."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .config import Settings
from .models import ChatRequest, ChatResponse, HealthResponse
from .rag import ChatService, NotConfiguredError, build_default_service


def create_app(service: ChatService | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="RAG_PROJECT", description="Context-aware RAG over patient reviews.")

    def get_service() -> ChatService:
        nonlocal service
        if service is None:
            try:
                service = build_default_service(settings)
            except NotConfiguredError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return service

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(configured=bool(settings.google_api_key) or service is not None)

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        answer, sources = get_service().answer(request.question, request.k)
        return ChatResponse(answer=answer, sources=sources)

    return app


app = create_app()
