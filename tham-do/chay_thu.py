"""Chạy --thu với cổng thật và kho thật (chỉ đọc), rồi cắt thử văn bản mới để ước lượng khối lượng."""
import collections, os, random, sys, tempfile, time
from pipeline import cap_nhat, vbpl
from services.Kho import Kho
C = vbpl.Cong(nghi=0.2)
D = vbpl.date
for co in (True, False):
    if not co:
        goi = C._goi
        C._goi = lambda m, u, **k: goi(m, u, json={a: b for a, b in k["json"].items() if a != "agencyLevel"})
    print("== loc trung uong" if co else "== khong loc", C.trang(1, D(2026, 9, 1), D(2026, 9, 30))["total"], flush=True)
C = vbpl.Cong(nghi=0.2)
thay = collections.Counter(); loai = collections.Counter(); dp = collections.Counter()
goc = vbpl.Cong(nghi=0.2).danh_sach   # đối tượng riêng: danh_sach tự gọi lại chính nó khi chia khoảng ngày
def ds():
    for i in goc():
        thay[vbpl.trang_thai(i) or "(rong)"] += 1
        if vbpl.cua_dia_phuong(i): dp[i.get("agencyName")] += 1
        if str(i.get("issueDate")) >= "2025": loai[((i.get("docType") or {}).get("name"), vbpl.trang_thai(i) or "(rong)")] += 1
        yield i
C.danh_sach = ds
cn = cap_nhat.CapNhat(Kho(sys.argv[1]), C, None, tempfile.mkdtemp())
t = time.time(); kq = cn.chay(thu=True); print("== giay", round(time.time() - t), "| vang", kq["vang"], flush=True)
print("== tinh trang", dict(thay)); print("== con lot dia phuong", sum(dp.values()), dp.most_common(5))
print("== tu 2025", loai.most_common(25))
print("== doi trong kho", collections.Counter(d.get("eff_status") for d in kq["doi"].values()))
random.seed(1); n = []; khong = []
for i in random.sample(kq["moi"], min(150, len(kq["moi"]))):
    ct = C.chi_tiet(str(i["id"])); ch = vbpl.tach_doan(ct) if ct else []
    n.append((len(ch), sum(len(c["embed_text"]) for c in ch)))
    if not ch: khong.append((i["docNum"], str(i["title"])[:70], len(((ct or {}).get("documentContent") or {}).get("content") or "")))
print("== mau", len(n), "van ban | doan", sum(a for a, _ in n), "| ky tu", sum(b for _, b in n), "| rong", len(khong)); print(*khong[:15], sep="\n")
for so in ("89/2026/TT-BTC", "252/2026/NĐ-CP", "108/2025/QH15", "99/2025/TT-BTC", "109/2025/QH15"):
    print("==", so, [(str(i["id"]), (i["title"] or "")[:60]) for i in kq["moi"] if i["docNum"] == so], [d for d, v in kq["trong_kho"].items() if v["doc_num"] == so])
