"""Cập nhật kho với cổng giả và kho giả, không gọi mạng."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pipeline import cap_nhat, vbpl
from services.HieuLuc import today_vn

HTML = """
<div><table><tr><td>BỘ TÀI CHÍNH</td><td>CỘNG HÒA XÃ HỘI</td></tr></table>
<p class="prov-content">Căn cứ Luật Kế toán;</p>
<p id="c1" class="prov-chapter">Chương I</p><p id="c1" class="prov-content">QUY ĐỊNH CHUNG</p>
<p id="d1" class="prov-article"><span><strong>Điều 1. Phạm vi điều chỉnh</strong></span></p>
<p id="d1" class="prov-content">Thông tư này quy định về hóa đơn.</p>
<p id="d2" class="prov-article">Điều 2. Thuế suất</p>
<p id="k1" class="prov-clause">1. Đối tượng áp dụng.</p>
<p id="k2" class="prov-clause">2. Thuế suất áp dụng như sau:</p>
<p id="a" class="prov-item">a) 5% với nước sạch;</p>
<p id="b" class="prov-item">b) 10% với hàng hóa khác.</p>
<p class="prov-content">Trường hợp khác theo bảng:</p>
<table><tr><td>Nhóm</td><td>Mức</td></tr><tr><td>Sách</td><td>0%</td></tr></table>
<p id="c2" class="prov-chapter">Chương II</p>
<p id="d3" class="prov-article">Điều 3. Hiệu lực</p>
<p class="prov-content">Có hiệu lực từ ngày ký.</p>
<p class="prov-content"><strong>PHỤ LỤC I</strong></p>
<p class="prov-content">Mẫu số 01.</p></div>
"""


def van_ban(doc_id, status="Còn hiệu lực", html=HTML, issue="2026-08-01", **them):
    return {"id": doc_id, "docNum": f"{doc_id}/2026/TT-BTC", "title": f"Thông tư {doc_id}",
            "effStatus": {"name": status}, "issueDate": f"{issue}T00:00:00",
            "documentContent": {"content": html}, **them}


class KhoGia:
    def __init__(self, docs):
        self.docs, self.chunks = docs, {}

    def danh_sach_van_ban(self):
        return {k: dict(v) for k, v in self.docs.items()}

    def lay_mau(self, n):
        return [("đoạn mẫu", np.array([1, 0], dtype=np.float32))]

    def cap_nhat_metadata(self, doc_id, thay_doi):
        self.docs[doc_id].update(thay_doi)

    def them_van_ban(self, doc_id, chunks, vectors):
        assert len(chunks) == len(vectors)
        self.docs[doc_id] = {k: chunks[0]["metadata"].get(k) for k in ("doc_num", "eff_status", "eff_from")}
        self.chunks[doc_id] = chunks


@pytest.fixture
def he_thong(tmp_path):
    cong_co = {d["id"]: d for d in (
        van_ban("cu1", effFrom="2020-01-01"), van_ban("cu2", "Hết hiệu lực toàn bộ", effTo="2026-07-01"),
        van_ban("cu3"), van_ban("cu4"), van_ban("cu5"), van_ban("moi1"), van_ban("moi-het", "Hết hiệu lực toàn bộ"),
        van_ban("moi-khong-chu", html=None), van_ban("rat-cu", issue="1999-01-01"),
    )}
    cong = vbpl.Cong(nghi=0)
    cong.lech_tong = 0

    def request(method, url, json=None, timeout=None):
        if method == "POST":
            assert json["agencyLevel"] == "TRUNG_UONG"
            start = (json["pageNumber"] - 1) * json["pageSize"]
            items = [{k: v for k, v in d.items() if k not in ("documentContent", "effTo")} for d in cong_co.values()
                     if json["issueDateFrom"] <= d["issueDate"] <= json["issueDateTo"]]
            data = {"total": min(len(items) + cong.lech_tong, vbpl.TRAN), "items": items[start:start + json["pageSize"]]}
        else:
            data = cong_co.get(url.removeprefix(vbpl.API + "/"))
            if data is None:
                return NS(status_code=400, text='{"messageCode": "invalid.document.entity.not.found"}')
        return NS(status_code=200, raise_for_status=lambda: None, json=lambda: {"data": data})

    cong.http = NS(request=request)
    kho = KhoGia({f"cu{i}": {"doc_num": f"cu{i}", "eff_status": "Còn hiệu lực", "eff_from": None} for i in range(1, 6)})
    cn = cap_nhat.CapNhat(kho, cong, lambda texts: [[2.0, 0.0]] * len(texts), str(tmp_path), log=lambda *_: None)
    return NS(cn=cn, kho=kho, cong=cong, cong_co=cong_co, file=tmp_path / "cap_nhat.json")


def test_tach_doan_giu_dieu_khoan_va_cau_dan():
    chunks = vbpl.tach_doan(van_ban("7"))
    texts = [c["embed_text"] for c in chunks]
    assert texts[0] == "Thông tư 7 - Điều 1. Phạm vi điều chỉnh: Thông tư này quy định về hóa đơn."
    assert texts[2] == "Thông tư 7 - Điều 2. Thuế suất - Khoản 2 - Điểm a (Thuế suất áp dụng như sau): 5% với nước sạch;"
    assert "Sách | 0%" in texts[3]
    assert texts[4].endswith("Có hiệu lực từ ngày ký.")
    assert texts[5] == "Thông tư 7 - PHỤ LỤC I: Mẫu số 01."
    assert len(chunks) == 6 and len({c["chunk_id"] for c in chunks}) == 6
    assert chunks[2]["metadata"] == {"title": "Thông tư 7", "doc_num": "7/2026/TT-BTC", "doc_id": "7",
                                     "eff_status": "Còn hiệu lực", "issue_date": "2026-08-01T00:00:00",
                                     "article": "Điều 2", "clause": "2"}


def test_tach_doan_van_ban_khong_co_class_va_doan_dai():
    html = "<p>Điều 1. Tên</p><p>1. " + "chữ " * 4000 + "</p><p>a) điểm</p><p>Điều 2. Thi hành</p><p>Từ ngày ký.</p>"
    chunks = vbpl.tach_doan(van_ban("8", html=html.replace("<p>a) điểm</p>", "")))
    assert all(len(c["embed_text"]) < vbpl.MAX_CHARS + 200 for c in chunks)
    assert chunks[0]["metadata"]["clause"] == "1" and chunks[-1]["metadata"]["article"] == "Điều 2"
    assert vbpl.tach_doan(van_ban("9", html=None)) == []


def test_cap_nhat_them_moi_va_giu_van_ban_het_hieu_luc(he_thong):
    kq = he_thong.cn.chay()
    assert set(he_thong.kho.chunks) == {"moi1"}          # không thêm văn bản đã hết hiệu lực hay quá cũ
    assert he_thong.kho.docs["cu2"]["eff_status"] == "Hết hiệu lực toàn bộ"
    assert he_thong.kho.docs["cu2"]["eff_to"] == "2026-07-01"
    assert he_thong.kho.docs["cu1"]["eff_from"] == "2020-01-01"
    assert (kq["them"], kq["het_hieu_luc"], kq["chua_co_toan_van"]) == (1, 1, 1)
    saved = json.loads(he_thong.file.read_text(encoding="utf-8"))
    assert "moi-khong-chu" in saved["bo_qua"] and saved["lan_cuoi"]


def test_chay_lai_khong_lam_gi_them(he_thong):
    he_thong.cn.chay()
    kq = he_thong.cn.chay()
    assert (kq["them"], kq["doi_hieu_luc"], kq["het_hieu_luc"]) == (0, 0, 0)


def test_thu_khong_sua_kho(he_thong):
    he_thong.cn.chay(thu=True)
    assert not he_thong.kho.chunks and not he_thong.file.exists()
    assert he_thong.kho.docs["cu2"]["eff_status"] == "Còn hiệu lực"


def test_vang_trong_danh_sach_thi_hoi_lai_chu_khong_xoa(he_thong):
    del he_thong.cong_co["cu5"]
    he_thong.cn.chay()
    assert he_thong.kho.docs["cu5"]["eff_status"] == "Còn hiệu lực"


@pytest.mark.parametrize("hong", ["thieu_trang", "doi_api", "het_hang_loat", "sai_embedding"])
def test_nguon_bat_thuong_thi_dung_va_khong_sua_kho(he_thong, hong):
    truoc = he_thong.kho.danh_sach_van_ban()
    if hong == "thieu_trang":
        he_thong.cong.lech_tong = 100
    elif hong == "doi_api":
        for d in he_thong.cong_co.values():
            d["trangThaiMoi"] = d.pop("effStatus")
    elif hong == "het_hang_loat":
        for d in he_thong.cong_co.values():
            d["effStatus"] = {"name": "Hết hiệu lực toàn bộ"}
    else:
        he_thong.cn.embed = lambda texts: [[0.0, 1.0]] * len(texts)
    with pytest.raises((vbpl.LoiNguon, cap_nhat.DungLai)):
        he_thong.cn.chay()
    assert he_thong.kho.danh_sach_van_ban() == truoc and not he_thong.kho.chunks


def test_embedding_sap_giua_chung_thi_dung_som(he_thong):
    for i in range(10):
        he_thong.cong_co[f"them{i}"] = van_ban(f"them{i}")

    def embed(texts):
        if texts != ["đoạn mẫu"]:
            raise ConnectionError("embedding tắt")
        return [[1.0, 0.0]]

    he_thong.cn.embed = embed
    with pytest.raises(cap_nhat.DungLai, match="embedding tắt"):
        he_thong.cn.chay()
    assert "lan_cuoi" not in json.loads(he_thong.file.read_text(encoding="utf-8"))


def test_kiem_tra(he_thong):
    he_thong.cong_co["moi1"]["issueDate"] = f"{today_vn()}T00:00:00"
    cap_nhat.kiem_tra(he_thong.cn)


def test_cap_nhat_kho_that_khi_bot_dang_chay(he_thong, search, data_dir):
    """Ghi vào kho.sqlite thật, bot đã mở kho từ trước phải thấy ngay."""
    from services.Kho import Kho

    assert search.doc_ref_search("q", "moi1/2026/TT-BTC") == []
    cu = "38/2019/QH14|Luật Quản lý thuế"
    he_thong.cong_co.clear()
    for i in range(1, 60):
        so = f"{i}/2020/QĐ-UBND"
        he_thong.cong_co[f"{so}|Quyết định địa phương"] = van_ban(f"{so}|Quyết định địa phương", issue="2020-01-01")
    he_thong.cong_co["1/2020/QĐ-UBND|Quyết định địa phương"].update(
        effStatus={"name": "Hết hiệu lực toàn bộ"}, effTo="2026-07-01T00:00:00")
    he_thong.cong_co["moi1"] = van_ban("moi1")
    he_thong.cn.kho = Kho(str(data_dir))
    mau = dict(he_thong.cn.kho.lay_mau(5))
    he_thong.cn.embed = lambda texts: [mau.get(t, [0, 0, 0, 0, 0, 0, 1, 0]) for t in texts]

    kq = he_thong.cn.chay()
    assert (kq["them"], kq["het_hieu_luc"], kq["loi"]) == (1, 1, [])
    moi = search.doc_ref_search("q", "moi1/2026/TT-BTC", "Điều 2", "Khoản 2")
    assert len(moi) == 2 and moi[0]["notice"] == ""
    het = search.doc_ref_search("q", "1/2020/QĐ-UBND")[0]
    assert het["notice"].startswith("Hết hiệu lực toàn bộ từ ngày 01/07/2026")
    assert he_thong.cn.kho.danh_sach_van_ban()[cu]["eff_status"] is None    # vắng trong danh sách: giữ nguyên
    search.chat_service.get_embedding = lambda text: [0, 0, 0, 0, 0, 0, 1, 0]
    assert search.semantic_search("q", top_k=3)[0]["metadata"]["doc_id"] == "moi1"


def test_dieu_mot_cau_van_duoc_giu():
    html = ('<p class="prov-article">Điều 1. Đính chính phụ lục.</p><p class="prov-article">Điều 2. Có hiệu lực từ ngày ký.</p>'
            '<p class="prov-article">Điều 3. Phí</p><p class="prov-item">a) Mức một</p>')
    texts = [c["embed_text"] for c in vbpl.tach_doan(van_ban("7", html=html))]
    assert texts == ["Thông tư 7 - Điều 1. Đính chính phụ lục.", "Thông tư 7 - Điều 2. Có hiệu lực từ ngày ký.",
                     "Thông tư 7 - Điều 3. Phí - Điểm a: Mức một"]


def test_cham_tran_thi_chia_theo_ngay_ban_hanh(he_thong, monkeypatch):
    monkeypatch.setattr(vbpl, "TRAN", 4)
    for i in range(9):
        he_thong.cong_co[f"n{i}"] = van_ban(f"n{i}", issue=f"2015-0{i + 1}-11")
    del he_thong.cong_co["cu5"], he_thong.cong_co["cu4"], he_thong.cong_co["cu3"], he_thong.cong_co["cu2"]
    del he_thong.cong_co["moi-het"]
    assert {i["id"] for i in he_thong.cong.danh_sach()} == set(he_thong.cong_co)


def test_van_ban_hop_nhat_co_dia_phuong_khong(he_thong):
    he_thong.cong_co["hn"] = van_ban("hn", "", docType={"name": "Văn bản hợp nhất"})
    he_thong.cong_co["hn2"] = van_ban("hn2", "Chưa xác định", docType={"name": "Văn bản hợp nhất"})
    he_thong.cong_co["hc"] = van_ban("hc", "", docType={"name": "Văn bản hành chính liên quan"})
    he_thong.cong_co["dp"] = van_ban("dp", agencyName="UBND thành phố Hà Nội")
    he_thong.cn.chay()
    assert set(he_thong.kho.chunks) == {"moi1", "hn", "hn2"}
    assert he_thong.kho.docs["hn2"]["eff_status"] == he_thong.kho.docs["hn"]["eff_status"] == "Văn bản hợp nhất"
    assert he_thong.cn.chay()["doi_hieu_luc"] == 0


def test_kho_goc_chua_ghi_hieu_luc_thi_lan_dau_khong_bi_chan(he_thong):
    for d in he_thong.kho.docs.values():
        d["eff_status"] = None
    for i in (1, 2, 3):
        he_thong.cong_co[f"cu{i}"]["effStatus"] = {"name": "Hết hiệu lực toàn bộ"}
    kq = he_thong.cn.chay()
    assert (kq["het_hieu_luc"], kq["doi_hieu_luc"]) == (3, 0)


def test_mot_trang_chi_tiet_loi_khong_lam_hong_ca_lan_chay(he_thong):
    chi_tiet = he_thong.cong.chi_tiet
    hong = {"cu2"}

    def loi(doc_id):
        if doc_id in hong:
            raise vbpl.LoiNguon("mất mạng")
        return chi_tiet(doc_id)

    he_thong.cong.chi_tiet = loi
    assert he_thong.cn.chay()["them"] == 1
    assert he_thong.kho.docs["cu2"]["eff_status"] == "Còn hiệu lực"      # để tuần sau thử lại
    hong.clear()
    he_thong.cn.chay()
    assert he_thong.kho.docs["cu2"]["eff_to"] == "2026-07-01"
