from types import SimpleNamespace as NS

import pytest

from pipeline import kiem_tra as kt


def dung_embedding(search, vectors):
    search.chat_service.get_embedding = lambda text: vectors[text]


def test_embedding_khop_voi_kho(search):
    dung_embedding(search, {text: v * 3 for text, v in search.kho.lay_mau(5)})
    assert kt.kiem_tra_embedding(search) == pytest.approx(1, abs=1e-3)


def test_embedding_cung_so_chieu_nhung_khac_mo_hinh(search):
    dung_embedding(search, {text: v[::-1] for text, v in search.kho.lay_mau(5)})
    with pytest.raises(kt.ChuaDat, match="không khớp"):
        kt.kiem_tra_embedding(search)


def test_api_embedding_loi_thi_bao_ro(search):
    dung_embedding(search, {})
    with pytest.raises(kt.ChuaDat, match="Không gọi được"):
        kt.kiem_tra_embedding(search)


@pytest.mark.parametrize("chunk, loi", [
    (NS(choices=[NS(delta=NS(content="tự trả lời", tool_calls=None))]), "không gọi tool"),
    ({"error": "sai key"}, "sai key"),
])
def test_mo_hinh_tra_loi_chua_dat(chunk, loi):
    with pytest.raises(kt.ChuaDat, match=loi):
        kt.kiem_tra_tool(NS(generate_response=lambda **_: iter([chunk])))


def test_mo_hinh_goi_tool():
    chunk = NS(choices=[NS(delta=NS(content=None, tool_calls=[NS()]))])
    kt.kiem_tra_tool(NS(generate_response=lambda **_: iter([chunk])))
