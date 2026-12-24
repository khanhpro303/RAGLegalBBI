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
def data_dir(tmp_path):
    """Dữ liệu gốc như trong data.zip, đã chuyển thành kho.sqlite."""
    from pipeline.tao_kho import tao_kho

    index = faiss.IndexIDMap(faiss.IndexFlatIP(DIM))
    index.add_with_ids(np.array([axis(c[4]) for c in CHUNKS]), np.arange(len(CHUNKS)))
    faiss.write_index(index, str(tmp_path / "faiss.index"))
    chunks = [
        {
            "chunk_id": f"c{i}",
            "embed_text": f"nội dung c{i}",
            "metadata": {"title": t, "doc_num": n, "doc_id": f"{n}|{t}", "article": a, "clause": k},
        }
        for i, (n, t, a, k, _) in enumerate(CHUNKS)
    ]
    (tmp_path / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tao_kho(str(tmp_path))
    return tmp_path


@pytest.fixture
def search(data_dir, monkeypatch):
    from services import Search

    monkeypatch.setattr(Search, "DATA_DIR", str(data_dir))
    service = Search.SearchService()
    # Câu hỏi luôn gần nhất với các quyết định địa phương (trục 5), cố ý không chuẩn hóa
    service.chat_service.get_embedding = lambda text: list(axis(5) * 10 + axis(3))
    return service
