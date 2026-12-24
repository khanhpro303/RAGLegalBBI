"""Tham dò chỉ đọc: cổng thật và kho thật. Không ghi vào /opt/RAGLegalBBI/data."""
import collections, json, sqlite3, sys, time
from datetime import date, timedelta
from pipeline.vbpl import API, Cong, tach_doan, trang_thai
C = Cong(nghi=0.2)
def tong(a, b):
    return C._data(C._goi("POST", f"{API}/all", json={"pageNumber": 1, "pageSize": 1, "issueDateFrom": f"{a}T00:00:00", "issueDateTo": f"{b}T23:59:59"}))["total"]
print("== tong theo khoang", {f"{a}-{b}": tong(f"{a}-01-01", f"{b}-12-31") for a, b in
      [(1945, 1990), (1991, 2000), (2001, 2005), (2006, 2010), (2011, 2013), (2014, 2016), (2017, 2019), (2020, 2021), (2022, 2023), (2024, 2024), (2025, 2025), (2026, 2026)]})
for co in (100, 200, 500):
    t = time.time(); d = C._goi("POST", f"{API}/all", json={"pageNumber": 1, "pageSize": co, "issueDateFrom": "2026-07-01T00:00:00", "issueDateTo": "2026-09-30T23:59:59"})
    print("== pageSize", co, d.status_code, len((d.json().get("data") or {}).get("items") or []), round(time.time() - t, 2))
rows = []
for a, b in ((date(2026, 7, 1), date(2026, 7, 31)), (date(2026, 10, 1), date(2026, 10, 31)), (date(2026, 12, 1), date(2026, 12, 23)), (date(2025, 3, 1), date(2025, 3, 31))):
    dem = collections.Counter(); loai = collections.Counter()
    for so in range(1, 11):
        items = C.trang(so, a, b)["items"]
        for i in items:
            dem[trang_thai(i) or "(rong)"] += 1
            if not trang_thai(i): loai[(i.get("docType") or {}).get("name")] += 1
        rows += items[:3]
        if len(items) < 50: break
    print("==", a, dict(dem), "| rong theo loai:", dict(loai.most_common(8)))
print("== khoa cua item", sorted(rows[0]))
co = next((i for i in rows if trang_thai(i)), rows[0]); print({k: str(v)[:60] for k, v in co.items()})
rong = [i for i in rows if not trang_thai(i)][:12]; du = [i for i in rows if trang_thai(i)][:18]
for i in rong + du:
    ct = C.chi_tiet(str(i["id"])) or {}
    h = (ct.get("documentContent") or {}).get("content") or ""; ch = tach_doan(ct) if ct else []
    print("-", i.get("docNum"), "|", trang_thai(i) or "(rong)", "->", trang_thai(ct) or "(rong)", "|", str(ct.get("effFrom"))[:10], str(ct.get("effTo"))[:10], "| html", len(h), "| doan", len(ch), "| dai nhat", max([len(c["embed_text"]) for c in ch] or [0]))
ct = C.chi_tiet("177815"); ch = tach_doan(ct); print("== Luat Dat dai:", len(ch), "doan,", len({c['metadata'].get('article') for c in ch}), "dieu")
for c in ch[:2] + ch[400:403] + ch[-1:]: print("  ", c["embed_text"][:350].replace("\n", " / "))
con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
print("== kho: van ban mau"); ids = []
for d, m in con.execute("SELECT doc_id, metadata FROM van_ban ORDER BY random() LIMIT 12"):
    ct = C.chi_tiet(d); ids.append(d); n = con.execute("SELECT count(*) FROM doan WHERE doc_id=?", (d,)).fetchone()[0]
    print("-", d, m[:230], "| doan kho", n, "| doan moi", len(tach_doan(ct)) if ct else None, "| nay:", trang_thai(ct) if ct else "404", "| ban hanh", str((ct or {}).get("issueDate"))[:10])
for (t, m) in con.execute("SELECT noi_dung, metadata FROM doan WHERE doc_id=? ORDER BY id LIMIT 4", (ids[0],)): print("  kho:", m, t[:250].replace("\n", " / "))
print("  moi:", *[(c["metadata"].get("clause"), c["embed_text"][:250]) for c in tach_doan(C.chi_tiet(ids[0]) or {"id": 0})[:4]], sep="\n   ")
