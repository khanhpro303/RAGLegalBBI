import json

import faiss
import numpy as np
import pytest

from pipeline import tao_kho as tk
from services import Kho as kho_module
from services.Kho import Kho

from conftest import CHUNKS, axis

LUAT = "38/2019/QH14|Luật Quản lý thuế"


def doan(chunk_id, dieu, **meta):
    return {
        "chunk_id": chunk_id,
        "embed_text": f"nội dung {chunk_id}",
        "metadata": {"title": "Luật Mới", "doc_num": "1/2026/QH16", "doc_id": "moi", "article": dieu, **meta},
    }


def noi_dung(kho, ket_qua):
    chunks = kho.lay_doan([i for i, _ in ket_qua])
    return [chunks[i]["content"] for i, _ in ket_qua if i in chunks]


def test_conversion_keeps_every_chunk_and_refuses_to_overwrite(data_dir):
    kho = Kho(str(data_dir))
    ids = [i for i, _ in kho.doan_cua(list(kho.danh_sach_van_ban()))]
    goc = json.loads((data_dir / "chunks.json").read_text(encoding="utf-8"))
    chep = sorted(kho.lay_doan(ids).values(), key=lambda c: int(c["chunk_id"][1:]))
    assert [(c["chunk_id"], c["content"], c["metadata"]) for c in chep] == [
        (c["chunk_id"], c["embed_text"], c["metadata"]) for c in goc
    ]
    with pytest.raises(SystemExit, match="đã có"):
        tk.tao_kho(str(data_dir))


def test_mismatched_source_files_leave_no_store(data_dir):
    (data_dir / "kho.sqlite").unlink()
    goc = json.loads((data_dir / "chunks.json").read_text(encoding="utf-8"))
    (data_dir / "chunks.json").write_text(json.dumps(goc[:-1]), encoding="utf-8")
    with pytest.raises(SystemExit, match="không cùng bộ"):
        tk.tao_kho(str(data_dir))
    assert not (data_dir / "kho.sqlite").exists()


def test_json_reader_handles_objects_split_across_blocks(tmp_path):
    goc = [{"a": "ngoặc ] } \" trong chuỗi", "b": {"c": [i]}} for i in range(50)]
    path = tmp_path / "x.json"
    for indent in (None, 2):
        path.write_text(json.dumps(goc, ensure_ascii=False, indent=indent), encoding="utf-8")
        assert list(tk.doc_mang_json(str(path), co_khoi=7)) == goc
    path.write_text(json.dumps(goc)[:-20], encoding="utf-8")
    with pytest.raises(ValueError, match="cắt cụt"):
        list(tk.doc_mang_json(str(path), co_khoi=7))


def test_running_bot_sees_updates_from_another_process(search, data_dir):
    """Bot và chương trình cập nhật là hai Kho riêng trên cùng một file."""
    cap_nhat = Kho(str(data_dir))
    search.chat_service.get_embedding = lambda text: list(axis(7))
    assert search.semantic_search("q") == []

    cap_nhat.them_van_ban("moi", [doan("m1", "Điều 1"), doan("m2", "Điều 2")], [axis(7), None])
    ket_qua = search.semantic_search("q")
    assert [r["chunk_id"] for r in ket_qua] == ["m1"]
    assert {r["chunk_id"] for r in search.doc_ref_search("q", "1/2026/QH16")} == {"m1"}
    assert [r["chunk_id"] for r in search.doc_ref_search("q", "1/2026/QH16", "Điều 2")] == ["m2"]

    cap_nhat.cap_nhat_metadata("moi", {"eff_status": "Hết hiệu lực", "eff_to": "2026-12-31"})
    meta = search.semantic_search("q")[0]["metadata"]
    assert (meta["eff_status"], meta["eff_to"], meta["article"]) == ("Hết hiệu lực", "2026-12-31", "Điều 1")

    cap_nhat.them_van_ban("moi", [doan("m3", "Điều 1")], [axis(7)])
    assert [r["chunk_id"] for r in search.semantic_search("q")] == ["m3"]

    cap_nhat.xoa_van_ban("moi")
    assert search.semantic_search("q") == []
    assert search.doc_ref_search("q", "1/2026/QH16") == []


def test_new_document_clears_missing_replacement_warning(search, data_dir):
    assert "chưa có" in search.doc_ref_search("q", "200/2014/TT-BTC")[0]["notice"]
    Kho(str(data_dir)).them_van_ban("tt99", [doan("t", "Điều 1", doc_num="99/2025/TT-BTC")], [axis(6)])
    assert "chưa có" not in search.doc_ref_search("q", "200/2014/TT-BTC")[0]["notice"]


def test_failed_write_changes_nothing(data_dir, monkeypatch):
    kho = Kho(str(data_dir))
    truoc = kho.danh_sach_van_ban()

    def hong(*args):
        raise OSError("đầy ổ đĩa")

    monkeypatch.setattr(kho_module, "ghi_vector", hong)
    with pytest.raises(OSError):
        kho.them_van_ban(LUAT, [doan("m1", "Điều 1")], [axis(7)])
    assert kho.danh_sach_van_ban() == truoc
    assert len(kho.doan_cua([LUAT])) == 3
    with pytest.raises(ValueError, match="chiều"):
        kho.them_van_ban("moi", [doan("m1", "Điều 1")], [np.ones(3)])
    with pytest.raises(KeyError):
        kho.cap_nhat_metadata("khong-co", {})


def test_sample_returns_stored_vectors(data_dir):
    mau = Kho(str(data_dir)).lay_mau(5)
    assert len(mau) == 5
    for text, vector in mau:
        assert vector.dtype == np.float32
        np.testing.assert_allclose(vector, axis(CHUNKS[int(text.split("c")[-1])][4]))


def test_two_stage_search_matches_exhaustive_search(tmp_path, monkeypatch):
    """Kho lớn hơn số ứng viên, nên bước lọc thô thật sự có tác dụng."""
    monkeypatch.setattr(kho_module, "SO_UNG_VIEN", 300)
    rng = np.random.default_rng(0)
    vectors = (rng.standard_normal((5000, 256)) * np.arange(1, 257) ** -0.5 + 0.2).astype(np.float32)
    faiss.normalize_L2(vectors)
    index = faiss.IndexIDMap(faiss.IndexFlatIP(256))
    index.add_with_ids(vectors, np.arange(5000))
    faiss.write_index(index, str(tmp_path / "faiss.index"))
    chunks = [
        {"chunk_id": str(i), "embed_text": str(i), "metadata": {"title": "t", "doc_num": "", "doc_id": str(i // 2500)}}
        for i in range(5000)
    ]
    (tmp_path / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    tk.tao_kho(str(tmp_path))
    kho = Kho(str(tmp_path))

    dung = trong_van_ban = 0
    ids_van_ban = [i for i, _ in kho.doan_cua(["1"])]
    for v in vectors[::100]:
        diem = vectors @ v
        dung += len(set(noi_dung(kho, kho.tim(v, 20))) & set(map(str, np.argsort(-diem)[:20])))
        trong_van_ban += len(
            set(noi_dung(kho, kho.tim(v, 20, trong=ids_van_ban)))
            & set(map(str, 2500 + np.argsort(-diem[2500:])[:20]))
        )
    assert dung / (50 * 20) > 0.98
    assert trong_van_ban / (50 * 20) > 0.98
