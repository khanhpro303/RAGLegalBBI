import json
from datetime import timedelta

from services.HieuLuc import ValidityChecker, corpus_freshness, today_vn


def test_expired_document_kept_with_notice():
    checker = ValidityChecker(set())
    meta = {"eff_status": "Hết hiệu lực toàn bộ", "eff_to": "2026-07-01T00:00:00"}
    assert checker.notice("1/2020/TT-BTC", meta=meta).startswith("Hết hiệu lực toàn bộ từ ngày 01/07/2026.")
    assert checker.notice("1/2020/TT-BTC", meta={**meta, "eff_to": None}).startswith("Hết hiệu lực toàn bộ. ")
    assert checker.notice("1/2020/TT-BTC", meta={"eff_status": "Còn hiệu lực"}) == ""
    hop_nhat = checker.notice("1/VBHN-BTC", meta={"eff_status": "Văn bản hợp nhất", "issue_date": "2026-07-20T00:00:00"})
    assert hop_nhat.startswith("Văn bản hợp nhất ban hành ngày 20/07/2026")
    # Danh sách thay thế nói rõ văn bản nào thay, nên được ưu tiên
    assert "99/2025/TT-BTC" in checker.notice("200/2014/TT-BTC", meta=meta)


def test_corpus_freshness(tmp_path):
    path = tmp_path / "cap_nhat.json"
    assert corpus_freshness(str(path))[1]
    for days, stale in ((3, False), (15, True)):
        path.write_text(json.dumps({"lan_cuoi": (today_vn() - timedelta(days=days)).isoformat()}))
        assert corpus_freshness(str(path))[1] is stale
