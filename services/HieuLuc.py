"""Cảnh báo hiệu lực: đối chiếu văn bản tìm được với danh sách đã bị thay thế.

Kho dữ liệu là ảnh chụp tại một thời điểm, nên văn bản "còn hiệu lực" lúc crawl có thể
đã bị thay thế. Danh sách nằm ở config/van_ban_thay_the.json để kế toán trưởng hoặc
người quản trị tự bổ sung mà không cần sửa code.
"""
import json
import os
from datetime import date, datetime, timedelta, timezone
from typing import Dict, Optional, Set, Tuple

REPLACED_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "van_ban_thay_the.json"
)
UPDATE_FILE = os.path.join("data", "cap_nhat.json")   # do pipeline/cap_nhat.py ghi
STALE_DAYS = 14
HOP_NHAT = "Văn bản hợp nhất"
EXPIRED = {"Hết hiệu lực toàn bộ", "Không còn phù hợp", "Ngưng hiệu lực"}
VN_TZ = timezone(timedelta(hours=7))


def today_vn() -> date:
    return datetime.now(VN_TZ).date()


def normalize_doc_num(doc_num: str) -> str:
    return "".join((doc_num or "").lower().split())


def _vn_date(d: date) -> str:
    return d.strftime("%d/%m/%Y")


def corpus_freshness(path: Optional[str] = None) -> Tuple[str, bool]:
    """(câu cho người dùng biết kho mới tới đâu, có đáng lo không)."""
    try:
        with open(path or UPDATE_FILE, encoding="utf-8") as f:
            last = date.fromisoformat(json.load(f)["lan_cuoi"])
    except (FileNotFoundError, KeyError):
        return "Kho luật là bản gốc khoảng đầu tháng 7/2026, chưa được cập nhật.", True
    days = (today_vn() - last).days
    if days > STALE_DAYS:
        return f"Kho luật đã {days} ngày chưa cập nhật (lần cuối {_vn_date(last)}). Hãy báo người quản trị.", True
    return f"Kho luật cập nhật ngày {_vn_date(last)}.", False


class ValidityChecker:
    def __init__(self, corpus_doc_nums: Set[str], path: str = REPLACED_FILE):
        """corpus_doc_nums: các số hiệu (đã chuẩn hóa) đang có trong kho dữ liệu."""
        self._corpus = corpus_doc_nums
        self._replaced: Dict[str, dict] = {}
        with open(path, encoding="utf-8") as f:
            for entry in json.load(f):
                entry["tu_ngay"] = date.fromisoformat(entry["tu_ngay"])
                for doc_num in entry["van_ban_cu"]:
                    self._replaced[normalize_doc_num(doc_num)] = entry

    def notice(self, doc_num: str, today: Optional[date] = None, meta: Optional[dict] = None) -> str:
        """Câu cảnh báo cho văn bản, hoặc chuỗi rỗng nếu không có gì cần lưu ý."""
        entry = self._replaced.get(normalize_doc_num(doc_num))
        if not entry:
            return self._status_notice(meta or {})
        verb = "Đã" if (today or today_vn()) >= entry["tu_ngay"] else "Sẽ"
        text = f"{verb} bị thay thế bởi {entry['van_ban_moi']} từ ngày {_vn_date(entry['tu_ngay'])}."
        if entry.get("ghi_chu"):
            text += f" {entry['ghi_chu']}"
        if normalize_doc_num(entry["van_ban_moi"]) not in self._corpus:
            text += f" Kho dữ liệu chưa có {entry['van_ban_moi']}, cần tra văn bản này ở nguồn chính thức."
        return text

    @staticmethod
    def _status_notice(meta: dict) -> str:
        """Cảnh báo theo tình trạng cổng ghi. Văn bản hết hiệu lực vẫn ở trong kho để tra kỳ cũ."""
        def ngay(key, truoc):
            try:
                return f" {truoc} ngày {_vn_date(date.fromisoformat(str(meta.get(key))[:10]))}"
            except ValueError:
                return ""

        status = meta.get("eff_status")
        if status in EXPIRED:
            return f"{status}{ngay('eff_to', 'từ')}. Chỉ dùng cho kỳ mà văn bản còn hiệu lực."
        if status == HOP_NHAT:
            return (f"Văn bản hợp nhất{ngay('issue_date', 'ban hành')}, đã ghép các lần sửa đổi tới lúc đó. "
                    "Kiểm tra xem văn bản gốc có được sửa tiếp hoặc thay thế sau ngày này không.")
        if status == "Chưa xác định":
            return "Cổng của Bộ Tư pháp chưa xác định tình trạng hiệu lực của văn bản này."
        return ""
