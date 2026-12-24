"""Kho dữ liệu tí hon và mô hình giả, để test không cần tải data.zip hay gọi LLM."""
import json
import os
import sys

import faiss
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["APP_USERS"] = "lan:mat-khau"
os.environ["APP_AUTH"] = "on"

DIM = 8

# (số hiệu, tên, điều, khoản, trục vector)
CHUNKS = [
    ("200/2014/TT-BTC", "Thông tư chế độ kế toán doanh nghiệp", "Điều 1", "1", 0),
    ("38/2019/QH14", "Luật Quản lý thuế", "Điều 1", "1", 1),
    ("38/2019/QH14", "Luật Quản lý thuế", "Điều 10", "1", 2),
    ("38/2019/QH14", "Luật Quản lý thuế", "Điều 10", "2", 3),
    ("", "Văn bản không số", "Điều 1", "1", 4),
] + [(f"{i}/2020/QĐ-UBND", "Quyết định địa phương", "Điều 1", "1", 5) for i in range(1, 60)]


def axis(i):
    vec = np.zeros(DIM, dtype=np.float32)
    vec[i] = 1
    return vec


@pytest.fixture
def search(tmp_path, monkeypatch):
    from services import Search

    ids = [f"c{i}" for i in range(len(CHUNKS))]
    index = faiss.IndexIDMap(faiss.IndexFlatIP(DIM))
    index.add_with_ids(np.array([axis(c[4]) for c in CHUNKS]), np.arange(len(CHUNKS)))
    faiss.write_index(index, str(tmp_path / "faiss.index"))
    meta = {
        cid: {"doc_num": n, "title": t, "article": a, "clause": k}
        for cid, (n, t, a, k, _) in zip(ids, CHUNKS)
    }
    files = {
        "faiss_id_map.json": dict(enumerate(ids)),
        "chunk_map.json": meta,
        "chunks.json": [{"chunk_id": c, "embed_text": f"nội dung {c}"} for c in ids],
    }
    for name, content in files.items():
        (tmp_path / name).write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(Search, "FAISS_INDEX_FILE", str(tmp_path / "faiss.index"))
    monkeypatch.setattr(Search, "FAISS_ID_MAP_FILE", str(tmp_path / "faiss_id_map.json"))
    monkeypatch.setattr(Search, "CHUNK_MAP_FILE", str(tmp_path / "chunk_map.json"))
    monkeypatch.setattr(Search, "CHUNKS_FILE", str(tmp_path / "chunks.json"))

    service = Search.SearchService()
    # Câu hỏi luôn gần nhất với các quyết định địa phương (trục 5), cố ý không chuẩn hóa
    service.chat_service.get_embedding = lambda text: list(axis(5) * 10 + axis(3))
    return service
