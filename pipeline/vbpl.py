"""Đọc cổng văn bản pháp luật của Bộ Tư pháp và cắt văn bản thành đoạn.

Chỉ dùng hai API công khai: danh sách và chi tiết. Không dùng "next-action" của trang
vbpl.vn như crawl_preprocess.py, vì mã đó đổi mỗi khi trang phát hành bản mới, lịch chạy
hằng tuần sẽ hỏng mà không ai biết. Cấu trúc Điều/Khoản/Điểm lấy thẳng từ class trong HTML.
"""
import re
import time
from datetime import date, timedelta
from typing import Dict, Iterator, List, Optional

import requests
from bs4 import BeautifulSoup, Tag
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from services.HieuLuc import HOP_NHAT, today_vn

API = "https://vbpl-bientap-gateway.moj.gov.vn/api/qtdc/public/doc"
CON_DUNG = {"Còn hiệu lực", "Hết hiệu lực một phần", "Chưa có hiệu lực", "Chưa xác định",
            "Ngưng hiệu lực một phần", HOP_NHAT}
RE_DIA_PHUONG = re.compile(r"UBND|HĐND|Ủy ban nhân dân|Uỷ ban nhân dân|Hội đồng nhân dân", re.I)
NGAY_DAU = date(1945, 1, 1)
SO_MOI_TRANG = 100  # tối đa cổng cho phép
TRAN = 10000       # cổng không trả quá số này cho một lần tìm, kể cả khi còn nhiều hơn
MAX_CHARS = 6000   # một đoạn dài hơn thì chia tiếp, để không vượt giới hạn của mô hình embedding


class LoiNguon(RuntimeError):
    """Cổng không trả dữ liệu như mong đợi: phải dừng, không được suy ra là văn bản đã mất."""


class Cong:
    def __init__(self, nghi: float = 0.3):
        self.nghi = nghi
        self.http = requests.Session()
        retry = Retry(total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
                      allowed_methods=["GET", "POST"])
        self.http.mount("https://", HTTPAdapter(max_retries=retry))

    def _goi(self, method: str, url: str, **kwargs) -> requests.Response:
        time.sleep(self.nghi)
        try:
            return self.http.request(method, url, timeout=60, **kwargs)
        except requests.RequestException as e:
            raise LoiNguon(f"Không gọi được {url}: {e}") from e

    @staticmethod
    def _data(res: requests.Response) -> dict:
        try:
            res.raise_for_status()
            data = res.json()["data"]
        except (requests.RequestException, ValueError, KeyError, TypeError) as e:
            raise LoiNguon(f"Cổng trả lời không đúng dạng (HTTP {res.status_code}): {e}") from e
        if not isinstance(data, dict):
            raise LoiNguon("Cổng trả lời không đúng dạng: thiếu 'data'.")
        return data

    def trang(self, so: int, tu: date, den: date, co: int = SO_MOI_TRANG) -> dict:
        """Một trang danh sách văn bản trung ương ban hành từ `tu` đến hết `den`: {"total", "items"}."""
        data = self._data(self._goi("POST", f"{API}/all", json={
            "pageNumber": so, "pageSize": co, "sortBy": "issueDate", "sortDirection": "desc",
            "agencyLevel": "TRUNG_UONG", "issueDateFrom": f"{tu}T00:00:00", "issueDateTo": f"{den}T23:59:59",
        }))
        items = data.get("items")
        if not isinstance(items, list) or not isinstance(data.get("total"), int):
            raise LoiNguon("Danh sách văn bản thiếu 'items' hoặc 'total', có thể API đã đổi.")
        for item in items:
            if "effStatus" not in item or not f"{tu}" <= str(item.get("issueDate"))[:10] <= f"{den}":
                raise LoiNguon("Danh sách văn bản thiếu tình trạng hiệu lực hoặc không lọc theo ngày ban hành, "
                               f"có thể API đã đổi (văn bản {item.get('id')}).")
        return data

    def danh_sach(self, tu: date = NGAY_DAU, den: Optional[date] = None) -> Iterator[dict]:
        """Mọi văn bản trung ương ban hành trong khoảng ngày, mới trước cũ sau.

        Cổng chỉ cho xem 10.000 kết quả của một lần tìm, nên khoảng nào chạm trần thì chia đôi.
        """
        den = den or today_vn() + timedelta(days=30)
        dau = self.trang(1, tu, den)
        tong = dau["total"]
        if tong >= TRAN:
            if tu == den:
                raise LoiNguon(f"Ngày {tu} có hơn {TRAN} văn bản, không đọc hết được.")
            giua = tu + (den - tu) // 2
            yield from self.danh_sach(giua + timedelta(days=1), den)
            yield from self.danh_sach(tu, giua)
            return
        so, thay, items = 1, set(), dau["items"]
        while items:
            moi = {str(i["id"]): i for i in items if i.get("id") and str(i["id"]) not in thay}
            thay.update(moi)
            yield from moi.values()
            if len(thay) >= tong:
                break
            so += 1
            items = self.trang(so, tu, den)["items"]
        if tong - len(thay) > max(5, 0.05 * tong):
            raise LoiNguon(f"Chỉ đọc được {len(thay)}/{tong} văn bản ban hành từ {tu} đến {den}.")

    def chi_tiet(self, doc_id: str) -> Optional[dict]:
        """Chi tiết và toàn văn, None nếu cổng không có văn bản này."""
        res = self._goi("GET", f"{API}/{doc_id}")
        # Văn bản không tồn tại thì cổng trả 400 kèm mã này, không phải 404
        if res.status_code == 404 or (res.status_code == 400 and "document.entity.not.found" in res.text):
            return None
        return self._data(res)


def trang_thai(item: dict) -> str:
    """Tình trạng hiệu lực. Văn bản hợp nhất thường để trống hoặc "Chưa xác định": trả về tên loại đó."""
    status = item.get("effStatus")
    name = (status.get("name") or "") if isinstance(status, dict) else ""
    if name in ("", "Chưa xác định") and (item.get("docType") or {}).get("name") == HOP_NHAT:
        return HOP_NHAT
    return name


def cua_dia_phuong(item: dict) -> bool:
    return bool(RE_DIA_PHUONG.search(f"{item.get('docNum')} {item.get('agencyName')}"))


# ─────────────────────────────────────────────────────────────
# Cắt đoạn
# ─────────────────────────────────────────────────────────────

CAP = {
    "prov-part": "tren", "prov-chapter": "tren", "prov-section": "tren", "prov-subsection": "tren",
    "prov-article": "dieu", "prov-clause": "khoan", "prov-item": "diem",
}
KHOI = ["p", "div", "table", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6"]
RE_DIEU = re.compile(r"Điều\s+\d+[a-zđ]?\b", re.I)
RE_KHOAN = re.compile(r"(\d+[a-zđ]?)\s*[.)]\s*")
RE_DIEM = re.compile(r"([a-zđ]\d*)\s*[.)]\s*", re.I)
RE_PHU_LUC = re.compile(r"PHỤ LỤC\b", re.I)


def _chu(el: Tag) -> str:
    if el.name == "table":
        rows = (" | ".join(_gon(c.get_text(" ")) for c in tr.find_all(["td", "th"])) for tr in el.find_all("tr"))
        return "\n".join(r for r in rows if r.strip(" |"))
    return _gon(el.get_text(" "))


def _gon(text: str) -> str:
    return " ".join(text.split())


def _cap(el: Tag) -> Optional[str]:
    return next((CAP[c] for c in el.get("class") or [] if c in CAP), None)


def _cac_khoi(node: Tag) -> Iterator[Tag]:
    """Các khối chữ theo thứ tự, không lặp khối lồng nhau. Bảng được giữ nguyên một khối."""
    for el in node.find_all(True, recursive=False):
        if el.name in ("style", "script"):
            continue
        if el.name != "table" and el.find(KHOI):
            yield from _cac_khoi(el)
        else:
            yield el


def _chia(text: str) -> List[str]:
    """Chia nội dung quá dài thành các phần, cắt ở cuối dòng hoặc cuối từ."""
    parts = []
    while len(text) > MAX_CHARS:
        cut = max(text.rfind("\n", 0, MAX_CHARS), text.rfind(". ", 0, MAX_CHARS) + 1)
        if cut < MAX_CHARS // 2:
            cut = text.rfind(" ", 0, MAX_CHARS)
        if cut <= 0:
            cut = MAX_CHARS
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    return parts + [text]


def tach_doan(item: dict) -> List[dict]:
    """Cắt một văn bản (kết quả của Cong.chi_tiet) thành đoạn, cùng dạng với chunk_embedding.py.

    Mỗi đoạn là một Điểm, hoặc Khoản/Điều nếu không chia nhỏ hơn. Điểm mang theo câu dẫn của
    Khoản, vì "a) 5%" đứng một mình thì không ai biết đang nói về cái gì.
    """
    html = (item.get("documentContent") or {}).get("content") or ""
    blocks = [(el, _cap(el), _chu(el)) for el in _cac_khoi(BeautifulSoup(html, "html.parser"))]
    blocks = [b for b in blocks if b[2]]
    if not any(cap == "dieu" for _, cap, _ in blocks):   # văn bản cũ không có class
        blocks = [(el, _doan_cap(el, text), text) for el, _, text in blocks]

    doc_id = str(item["id"])
    title = _gon(item.get("title") or "")
    base = {"title": title, "doc_num": item.get("docNum") or "", "doc_id": doc_id}
    if trang_thai(item):
        base["eff_status"] = trang_thai(item)
    if item.get("effFrom"):
        base["eff_from"] = item["effFrom"]
    if item.get("issueDate"):
        base["issue_date"] = item["issueDate"]

    # Mỗi đơn vị: {"dieu", "khoan", "diem", "dan" (câu dẫn của khoản), "chu" (nội dung)}
    units: List[Dict] = []
    dieu = khoan = None
    for el, cap, text in blocks:
        if cap in (None, "tren") and el.name != "table" and len(text) < 300 and RE_PHU_LUC.match(text):
            cap = "phu_luc"
        if cap == "tren":
            dieu = khoan = None
        elif cap in ("dieu", "phu_luc"):
            dieu = {"dieu": text, "chu": [], "la_dieu": True}
            khoan = None
            units.append(dieu)
        elif dieu is None:
            continue                 # quốc hiệu, căn cứ ban hành, tên chương
        elif cap == "khoan":
            m = RE_KHOAN.match(text)
            dieu["co_con"] = True
            khoan = {"dieu": dieu["dieu"], "khoan": m.group(1) if m else "",
                     "chu": [text[m.end():] if m else text]}
            units.append(khoan)
        elif cap == "diem":
            m = RE_DIEM.match(text)
            cha = khoan or dieu
            cha["co_con"] = dieu["co_con"] = True
            units.append({"dieu": dieu["dieu"], "khoan": (khoan or {}).get("khoan", ""),
                          "diem": m.group(1) if m else "", "dan": " ".join(cha["chu"]),
                          "chu": [text[m.end():] if m else text]})
        else:
            units[-1]["chu"].append(text)

    chunks = []
    for u in units:
        chu = "\n".join(t for t in u["chu"] if t)
        if u.get("co_con") and (not chu or not u.get("la_dieu")):
            continue                 # câu dẫn của Khoản đã nằm trong từng Điểm
        if not chu and not u.get("la_dieu"):
            continue
        # Điều một câu, như "Điều 2. Quyết định này có hiệu lực từ ngày ký.", thì tên là nội dung
        parts = [title, u["dieu"] if u.get("la_dieu") else u["dieu"][:300]]
        if u.get("khoan"):
            parts.append(f"Khoản {u['khoan']}")
        if u.get("diem"):
            parts.append(f"Điểm {u['diem']}")
        head = " - ".join(p for p in parts if p)
        if u.get("dan"):
            head += f" ({u['dan'][:500].rstrip(' :;')})"
        meta = dict(base)
        m = RE_DIEU.match(u["dieu"])
        if m:
            meta["article"] = m.group(0)
        if u.get("khoan"):
            meta["clause"] = u["khoan"]
        for part in _chia(chu):
            chunks.append({"chunk_id": f"{doc_id}:{len(chunks)}", "embed_text": f"{head}: {part}" if part else head,
                           "metadata": meta})
    return chunks


def _doan_cap(el: Tag, text: str) -> Optional[str]:
    if el.name == "table":
        return None
    if re.match(r"Điều\s+\d+[a-zđ]?\s*[.:]", text):
        return "dieu"
    if re.match(r"\d+[a-zđ]?\.\s", text):
        return "khoan"
    if re.match(r"[a-zđ]\)\s", text):
        return "diem"
    return None
