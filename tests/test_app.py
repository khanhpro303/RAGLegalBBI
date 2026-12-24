from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from services import RAGPipeline as rag


@pytest.fixture
def client(search, monkeypatch):
    monkeypatch.setattr(rag, "SearchService", lambda: search)
    from api import app as app_module
    app_module.pipeline = rag.RAGPipeline()
    return TestClient(app_module.app), app_module.pipeline


@pytest.fixture(autouse=True)
def _pipeline_stub(monkeypatch):
    """api.app tạo RAGPipeline ngay khi import, nên thay kho dữ liệu trước lúc đó."""
    monkeypatch.setattr(rag, "SearchService", lambda: None)


def fake_llm(pipeline, always_call_tool=False):
    calls = []

    def generate(messages, tools=None, response_format=None, stream=False, tool_choice="auto"):
        calls.append(tool_choice)
        if not stream:
            yield NS(content='{"reasoning": "", "queries": ["câu hỏi"]}')
        elif always_call_tool and tool_choice == "auto":
            fn = NS(name="search_referenced_document",
                    arguments='{"doc_ref": "38/2019/QH14", "content_query": "x"}')
            delta = NS(content=None, tool_calls=[NS(index=0, id="t1", function=fn)])
            yield NS(choices=[NS(delta=delta)])
        else:
            yield NS(choices=[NS(delta=NS(content="Trả lời [1]", tool_calls=None))])

    pipeline.chat_service.generate_response = generate
    return calls


BODY = {"messages": [{"role": "user", "content": "hỏi"}], "stream": False}


def test_login_required(client):
    http, _ = client
    assert http.get("/health").status_code == 200
    assert http.get("/").status_code == 401
    assert http.post("/chat", json=BODY).status_code == 401
    assert http.get("/", auth=("lan", "sai")).status_code == 401
    assert http.get("/", auth=("ai-do", "mat-khau")).status_code == 401
    assert http.get("/", auth=("lan", "mat-khau")).status_code == 200


def test_always_answers_after_last_tool_round(client):
    http, pipeline = client
    calls = fake_llm(pipeline, always_call_tool=True)
    result = http.post("/chat", json=BODY, auth=("lan", "mat-khau")).json()
    assert result["final_answer"] == "Trả lời [1]"
    assert calls[-1] == "none"


def test_search_failure_is_an_error_not_an_answer(client):
    http, pipeline = client
    fake_llm(pipeline)

    def broken(text):
        raise ConnectionError("embedding tắt")

    pipeline.search_service.chat_service.get_embedding = broken
    result = http.post("/chat", json=BODY, auth=("lan", "mat-khau")).json()
    assert result["final_answer"] == ""
    assert "embedding tắt" in result["steps"][-1]["data"]["error"]
