"""Cảnh báo hiệu lực: đối chiếu văn bản tìm được với danh sách đã bị thay thế.

Kho dữ liệu là ảnh chụp tại một thời điểm, nên văn bản "còn hiệu lực" lúc crawl có thể
đã bị thay thế. Danh sách nằm ở config/van_ban_thay_the.json để kế toán trưởng hoặc
người quản trị tự bổ sung mà không cần sửa code.
"""
import json
import os
from datetime import date, datetime, timedelta, timezone
from typing import Dict, Optional, Set

REPLACED_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "van_ban_thay_the.json"
)
VN_TZ = timezone(timedelta(hours=7))


def today_vn() -> date:
    return datetime.now(VN_TZ).date()


def normalize_doc_num(doc_num: str) -> str:
    return "".join((doc_num or "").lower().split())


def _vn_date(d: date) -> str:
    return d.strftime("%d/%m/%Y")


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

    def notice(self, doc_num: str, today: Optional[date] = None) -> str:
        """Câu cảnh báo cho văn bản, hoặc chuỗi rỗng nếu không có gì cần lưu ý."""
        entry = self._replaced.get(normalize_doc_num(doc_num))
        if not entry:
            return ""
        verb = "Đã" if (today or today_vn()) >= entry["tu_ngay"] else "Sẽ"
        text = f"{verb} bị thay thế bởi {entry['van_ban_moi']} từ ngày {_vn_date(entry['tu_ngay'])}."
        if entry.get("ghi_chu"):
            text += f" {entry['ghi_chu']}"
        if normalize_doc_num(entry["van_ban_moi"]) not in self._corpus:
            text += f" Kho dữ liệu chưa có {entry['van_ban_moi']}, cần tra văn bản này ở nguồn chính thức."
        return text
