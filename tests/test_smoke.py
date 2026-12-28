"""Smoke tests: no API keys, no network, no LangChain needed."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.rag import RagService


def fake_service() -> RagService:
    return RagService(
        retriever=lambda question, k: ["The discharge process was seamless!"][:k],
        llm=lambda system, question: "Yes — one review called discharge seamless.",
        default_k=10,
    )


def test_health():
    client = TestClient(create_app(service=fake_service(), settings=Settings()))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "configured": True}


def test_chat_returns_answer_and_sources():
    client = TestClient(create_app(service=fake_service(), settings=Settings()))
    response = client.post("/chat", json={"question": "Did anyone have a positive experience?"})
    assert response.status_code == 200
    body = response.json()
    assert "seamless" in body["answer"]
    assert body["sources"] == ["The discharge process was seamless!"]


def test_chat_validation():
    client = TestClient(create_app(service=fake_service(), settings=Settings()))
    assert client.post("/chat", json={"question": ""}).status_code == 422
    assert client.post("/chat", json={}).status_code == 422


def test_chat_without_key_is_503_not_crash():
    client = TestClient(create_app(settings=Settings(google_api_key=None)))
    response = client.post("/chat", json={"question": "Hello?"})
    assert response.status_code == 503
    assert "GOOGLE_API_KEY" in response.json()["detail"]
