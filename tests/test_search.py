from datetime import date

import pytest


def ids(results):
    return [r["chunk_id"] for r in results]


def test_doc_ref_search_finds_document_far_from_query(search):
    """59 chunk khác giống câu hỏi hơn, vẫn phải lấy được đúng văn bản được nhắc tới."""
    assert ids(search.doc_ref_search("q", "Luật số 38/2019/QH14"))[0] == "c3"
    assert set(ids(search.doc_ref_search("q", "38/2019/qh14"))) == {"c1", "c2", "c3"}


def test_article_and_clause_match_exact_number(search):
    assert ids(search.doc_ref_search("q", "38/2019/QH14", article_filter="Điều 1")) == ["c1"]
    assert ids(search.doc_ref_search("q", "38/2019/QH14", "Điều 10", "Khoản 2")) == ["c3"]


def test_unknown_or_empty_ref_does_not_match_everything(search):
    assert search.doc_ref_search("q", "999/2030/NĐ-CP") == []
    assert search.doc_ref_search("q", "") == []
    assert search.doc_ref_search("q", None) == []


def test_ref_by_title(search):
    assert set(ids(search.doc_ref_search("q", "Luật Quản lý thuế"))) == {"c1", "c2", "c3"}


def test_wrong_embedding_model_is_reported(search):
    search.chat_service.get_embedding = lambda text: [1.0, 0.0]
    with pytest.raises(ValueError, match="EMBEDDING_MODEL_NAME"):
        search.semantic_search("q")


def test_replaced_document_carries_notice(search):
    notice = search.doc_ref_search("q", "200/2014/TT-BTC")[0]["notice"]
    assert "99/2025/TT-BTC" in notice and "01/01/2026" in notice and "chưa có" in notice
    assert search.validity.notice("38/2019/QH14", date(2026, 6, 30)).startswith("Sẽ")
    assert search.validity.notice("38/2019/QH14", date(2026, 7, 1)).startswith("Đã")
    assert search.validity.notice("1/2020/QĐ-UBND") == ""
