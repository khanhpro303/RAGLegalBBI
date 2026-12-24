"""Đọc cổng văn bản pháp luật của Bộ Tư pháp và cắt văn bản thành đoạn.

Chỉ dùng hai API công khai: danh sách và chi tiết. Không dùng "next-action" của trang
vbpl.vn như crawl_preprocess.py, vì mã đó đổi mỗi khi trang phát hành bản mới, lịch chạy
hằng tuần sẽ hỏng mà không ai biết. Cấu trúc Điều/Khoản/Điểm lấy thẳng từ class trong HTML.
"""
import re
import time
from typing import Dict, Iterator, List, Optional

import requests
from bs4 import BeautifulSoup, Tag
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API = "https://vbpl-bientap-gateway.moj.gov.vn/api/qtdc/public/doc"
CON_DUNG = {"Còn hiệu lực", "Hết hiệu lực một phần", "Chưa có hiệu lực"}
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

    def trang(self, so: int, co: int = 50) -> dict:
        """Một trang danh sách: {"total", "items"}. Mỗi mục có id, effStatus, issueDate..."""
        data = self._data(self._goi("POST", f"{API}/all", json={
            "pageNumber": so, "pageSize": co, "sortBy": "issueDate", "sortDirection": "desc",
        }))
        items = data.get("items")
        if not isinstance(items, list) or not isinstance(data.get("total"), int):
            raise LoiNguon("Danh sách văn bản thiếu 'items' hoặc 'total', có thể API đã đổi.")
        return data

    def danh_sach(self) -> Iterator[dict]:
        """Toàn bộ danh sách. Báo lỗi nếu nhận về thiếu nhiều so với tổng số cổng công bố."""
        so, thay, tong = 1, set(), 0
        while True:
            data = self.trang(so)
            tong = data["total"]
            items = data["items"]
            if so == 1 and not any(trang_thai(i) for i in items):
                raise LoiNguon("Danh sách văn bản không có tình trạng hiệu lực, có thể API đã đổi.")
            moi = [i for i in items if i.get("id") and str(i["id"]) not in thay]
            thay.update(str(i["id"]) for i in moi)
            yield from moi
            if not items or len(thay) >= tong:
                break
            so += 1
        if len(thay) < 0.95 * tong:
            raise LoiNguon(f"Chỉ đọc được {len(thay)}/{tong} văn bản trong danh sách.")

    def chi_tiet(self, doc_id: str) -> Optional[dict]:
        """Chi tiết và toàn văn, None nếu cổng không có văn bản này."""
        res = self._goi("GET", f"{API}/{doc_id}")
        return None if res.status_code == 404 else self._data(res)


def trang_thai(item: dict) -> str:
    status = item.get("effStatus")
    return (status.get("name") or "") if isinstance(status, dict) else ""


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

    # Mỗi đơn vị: {"dieu", "khoan", "diem", "dan" (câu dẫn của khoản), "chu" (nội dung)}
    units: List[Dict] = []
    dieu = khoan = None
    for el, cap, text in blocks:
        if cap in (None, "tren") and el.name != "table" and len(text) < 300 and RE_PHU_LUC.match(text):
            cap = "phu_luc"
        if cap == "tren":
            dieu = khoan = None
        elif cap in ("dieu", "phu_luc"):
            dieu = {"dieu": text, "chu": []}
            khoan = None
            units.append(dieu)
        elif dieu is None:
            continue                 # quốc hiệu, căn cứ ban hành, tên chương
        elif cap == "khoan":
            m = RE_KHOAN.match(text)
            khoan = {"dieu": dieu["dieu"], "khoan": m.group(1) if m else "",
                     "chu": [text[m.end():] if m else text]}
            units.append(khoan)
        elif cap == "diem":
            m = RE_DIEM.match(text)
            cha = khoan or dieu
            cha["co_diem"] = True
            units.append({"dieu": dieu["dieu"], "khoan": (khoan or {}).get("khoan", ""),
                          "diem": m.group(1) if m else "", "dan": " ".join(cha["chu"]),
                          "chu": [text[m.end():] if m else text]})
        else:
            units[-1]["chu"].append(text)

    chunks = []
    for u in units:
        chu = "\n".join(t for t in u["chu"] if t)
        # Khoản đã chia thành Điểm thì câu dẫn nằm trong từng Điểm. Điều chỉ có tên thì bỏ.
        if not chu or u.get("co_diem"):
            continue
        parts = [title, u["dieu"]]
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
            chunks.append({"chunk_id": f"{doc_id}:{len(chunks)}", "embed_text": f"{head}: {part}", "metadata": meta})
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
