"""Tự cập nhật kho luật từ cổng của Bộ Tư pháp. Lịch chạy hằng tuần ở deploy/.

    python -m pipeline.cap_nhat --kiem-tra   # thử kết nối, không sửa gì
    python -m pipeline.cap_nhat --thu        # xem sẽ thêm và đổi những gì, không sửa kho
    python -m pipeline.cap_nhat              # cập nhật thật

Mỗi lần chạy đọc lại toàn bộ danh sách văn bản, thay vì chỉ các văn bản ban hành gần đây:
cổng thường đăng trễ, và văn bản cũ đổi hiệu lực thì không có trong danh sách mới.
Mỗi văn bản được ghi trọn vẹn rồi mới sang văn bản kế, nên đứt giữa chừng thì chạy lại là được.
"""
import argparse
import json
import os
import random
import sys
from datetime import date, timedelta
from typing import Dict, List, Optional

import numpy as np

from pipeline.vbpl import CON_DUNG, Cong, LoiNguon, cua_dia_phuong, tach_doan, trang_thai
from services.HieuLuc import EXPIRED as HET_DUNG, today_vn

DATA_DIR = "data"
TU_NGAY = "2025-01-01"      # chỉ thêm văn bản ban hành từ ngày này, kho gốc đã có phần trước đó
THU_LAI = 60                # số ngày còn thử lại văn bản mà cổng chưa đăng toàn văn
TOI_DA_HET_HIEU_LUC = 0.2   # quá tỷ lệ này trong một lần chạy thì nghi dữ liệu nguồn hỏng
SO_EMBED = 16
LOI_LIEN_TIEP = 5


class DungLai(RuntimeError):
    """Tình huống bất thường, dừng để người quản trị xem."""


def ngay(value) -> str:
    return str(value or "")[:10]


class CapNhat:
    def __init__(self, kho, cong, embed, data_dir: str = DATA_DIR, tu_ngay: str = TU_NGAY, log=print):
        """embed(list chữ) -> list vector, dùng đúng mô hình mà bot dùng cho câu hỏi."""
        self.kho, self.cong, self.embed, self.tu_ngay, self.log = kho, cong, embed, tu_ngay, log
        self.loi_lien_tiep = 0
        self.file = os.path.join(data_dir, "cap_nhat.json")
        self.trang_thai_file = {"bo_qua": {}}
        if os.path.exists(self.file):
            with open(self.file, encoding="utf-8") as f:
                self.trang_thai_file = json.load(f)
        self.bo_qua: Dict[str, dict] = self.trang_thai_file["bo_qua"]

    def _luu(self, **them):
        self.trang_thai_file.update(them)
        tmp = self.file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.trang_thai_file, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.file)

    def _vectors(self, texts: List[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), SO_EMBED):
            out.extend(self.embed(texts[i:i + SO_EMBED]))
        vecs = np.array(out, dtype=np.float32)
        return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)

    def kiem_tra_embedding(self) -> float:
        """Embed lại vài đoạn có sẵn. Khác mô hình thì vector mới sẽ làm hỏng kết quả tìm kiếm."""
        mau = self.kho.lay_mau(5)
        cu = np.array([v for _, v in mau], dtype=np.float32)
        moi = self._vectors([text for text, _ in mau])
        if moi.shape != cu.shape:
            raise DungLai(f"Embedding trả về {moi.shape[1]} chiều, kho dùng {cu.shape[1]} chiều. "
                          "Kiểm tra EMBEDDING_MODEL_NAME, phải là Qwen3-Embedding-0.6B.")
        thap_nhat = float((cu * moi).sum(axis=1).min())
        if thap_nhat < 0.95:
            raise DungLai(f"Vector embedding không khớp với kho (độ giống {thap_nhat:.3f}, cần từ 0.95). "
                          "Kiểm tra EMBEDDING_MODEL_NAME, phải là Qwen3-Embedding-0.6B.")
        return thap_nhat

    def _hoi(self, doc_id: str) -> Optional[dict]:
        """Trang chi tiết. Một văn bản lỗi thì người gọi bỏ qua, lỗi liên tiếp thì dừng hẳn."""
        try:
            item = self.cong.chi_tiet(doc_id)
        except LoiNguon as e:
            self.log(f"  lỗi văn bản {doc_id}: {e}")
            self.loi_lien_tiep += 1
            if self.loi_lien_tiep >= LOI_LIEN_TIEP:
                raise DungLai(f"{LOI_LIEN_TIEP} văn bản liên tiếp bị lỗi, lỗi cuối: {e}") from e
            raise
        self.loi_lien_tiep = 0
        return item

    def so_sanh(self) -> dict:
        """Đối chiếu danh sách của cổng với kho. Chưa sửa gì."""
        trong_kho = self.kho.danh_sach_van_ban()
        if not trong_kho:
            raise DungLai("Kho đang trống, cần tạo kho trước khi cập nhật.")
        moi, doi, da_thay = [], {}, set()
        for n, item in enumerate(self.cong.danh_sach(), 1):
            if n % 10000 == 0:
                self.log(f"  đã đọc {n} văn bản trong danh sách")
            doc_id = str(item["id"])
            if doc_id in trong_kho:
                da_thay.add(doc_id)
                thay_doi = self._thay_doi(trong_kho[doc_id], item)
                if thay_doi:
                    doi[doc_id] = thay_doi
            elif trang_thai(item) in CON_DUNG and ngay(item.get("issueDate")) >= self.tu_ngay:
                if self._nen_thu(doc_id) and not cua_dia_phuong(item):
                    moi.append({k: item.get(k) for k in ("id", "docNum", "title")})
        # Không thấy trong danh sách chưa chắc là đã mất, nên hỏi lại từng văn bản, tối đa 500
        vang = [d for d in trong_kho if d not in da_thay]
        self.log(f"  {len(vang)} văn bản trong kho không có trong danh sách")
        for doc_id in random.sample(vang, min(500, len(vang))):
            try:
                item = self._hoi(doc_id)
            except LoiNguon:
                continue
            thay_doi = self._thay_doi(trong_kho[doc_id], item) if item else None
            if thay_doi:
                doi[doc_id] = thay_doi
        het = [d for d, t in doi.items() if t.get("eff_status") in HET_DUNG]
        # Kho gốc có thể chưa ghi tình trạng hiệu lực, lần đầu điền vào thì không tính là đổi
        doi_that = [d for d, t in doi.items() if "eff_status" in t and trong_kho[d].get("eff_status")]
        return {"moi": moi, "doi": doi, "doi_that": doi_that, "het": het, "vang": len(vang), "tong": len(trong_kho), "trong_kho": trong_kho}

    @staticmethod
    def _thay_doi(cu: dict, item: dict) -> dict:
        ra = {}
        status = trang_thai(item)
        if status in CON_DUNG | HET_DUNG and status != cu.get("eff_status"):
            ra["eff_status"] = status
        if item.get("effFrom") and ngay(item["effFrom"]) != ngay(cu.get("eff_from")):
            ra["eff_from"] = item["effFrom"]
        return ra

    def _nen_thu(self, doc_id: str) -> bool:
        cu = self.bo_qua.get(doc_id)
        return not cu or date.fromisoformat(cu["lan_dau"]) >= today_vn() - timedelta(days=THU_LAI)

    def chay(self, thu: bool = False, cho_phep_doi_nhieu: bool = False) -> dict:
        if not thu:
            self.log(f"Embedding khớp với kho, độ giống {self.kiem_tra_embedding():.3f}")
        self.log("Đọc danh sách văn bản từ cổng của Bộ Tư pháp...")
        kq = self.so_sanh()
        self.log(f"Văn bản mới: {len(kq['moi'])}. Đổi tình trạng hiệu lực: {len(kq['doi_that'])}. "
                 f"Hết hiệu lực: {len(kq['het'])}. Kho đang có {kq['tong']} văn bản.")
        het_that = len(set(kq["het"]) & set(kq["doi_that"]))
        if het_that > TOI_DA_HET_HIEU_LUC * kq["tong"] and not cho_phep_doi_nhieu:
            raise DungLai(f"{het_that}/{kq['tong']} văn bản cùng lúc hết hiệu lực, có thể dữ liệu nguồn sai. "
                          "Xem lại bằng --thu; nếu đúng thì chạy với --cho-phep-doi-nhieu.")
        if thu:
            for item in kq["moi"][:50]:
                self.log(f"  + {item.get('docNum')} | {item.get('title')}")
            for doc_id in kq["het"][:50]:
                self.log(f"  hết hiệu lực: {kq['trong_kho'][doc_id].get('doc_num')}")
            return kq

        het = set(kq["het"])
        for i, (doc_id, thay_doi) in enumerate(kq["doi"].items(), 1):
            if doc_id in het:       # danh sách không có ngày hết hiệu lực, phải mở trang chi tiết
                try:
                    eff_to = (self._hoi(doc_id) or {}).get("effTo")
                except LoiNguon:
                    continue        # tuần sau vẫn thấy khác nên sẽ thử lại
                thay_doi = {**thay_doi, "eff_to": eff_to} if eff_to else thay_doi
            self.kho.cap_nhat_metadata(doc_id, thay_doi)
            if i % 1000 == 0:
                self.log(f"  đã ghi tình trạng hiệu lực của {i}/{len(kq['doi'])} văn bản")

        them, loi, lien_tiep = [], [], 0
        for i, item in enumerate(kq["moi"], 1):
            doc_id, ten = str(item["id"]), f"{item.get('docNum')} | {item.get('title')}"
            try:
                ly_do = self._them(doc_id)
                lien_tiep = 0
            except Exception as e:      # mạng hoặc embedding: ghi lại, tuần sau tự thử tiếp
                lien_tiep += 1
                loi.append({"id": doc_id, "ten": ten, "loi": str(e)})
                self.log(f"  lỗi {ten}: {e}")
                if lien_tiep >= LOI_LIEN_TIEP:
                    self._luu()
                    raise DungLai(f"{LOI_LIEN_TIEP} văn bản liên tiếp bị lỗi, lỗi cuối: {e}") from e
                continue
            if ly_do:
                cu = self.bo_qua.get(doc_id, {})
                self.bo_qua[doc_id] = {"ten": ten, "ly_do": ly_do,
                                       "lan_dau": cu.get("lan_dau", today_vn().isoformat())}
            else:
                self.bo_qua.pop(doc_id, None)
                them.append(ten)
            if i % 100 == 0:
                self.log(f"  {i}/{len(kq['moi'])} văn bản mới")
                self._luu()

        tom_tat = {"them": len(them), "doi_hieu_luc": len(kq["doi_that"]), "het_hieu_luc": len(kq["het"]),
                   "chua_co_toan_van": sum(self._nen_thu(d) for d in self.bo_qua), "loi": loi}
        self._luu(lan_cuoi=today_vn().isoformat(), ket_qua=tom_tat, van_ban_moi=them)
        self.log(f"Xong: thêm {len(them)} văn bản, đổi tình trạng hiệu lực {len(kq['doi_that'])}, hết hiệu lực {len(kq['het'])}, "
                 f"cổng chưa có toàn văn {tom_tat['chua_co_toan_van']}, lỗi {len(loi)}. Chi tiết: {self.file}")
        return tom_tat

    def _them(self, doc_id: str) -> str:
        """Thêm một văn bản. Trả về lý do nếu bỏ qua, chuỗi rỗng nếu đã thêm."""
        item = self.cong.chi_tiet(doc_id)
        if item is None:
            return "cổng không có trang chi tiết"
        chunks = tach_doan(item)
        if not chunks:
            return "không có toàn văn dạng chữ, hoặc không chia theo Điều"
        self.kho.them_van_ban(doc_id, chunks, self._vectors([c["embed_text"] for c in chunks]))
        return ""


def kiem_tra(cn: CapNhat):
    """Đi hết đường ống với một văn bản thật, không ghi vào kho."""
    trang = cn.cong.trang(1, today_vn() - timedelta(days=60), today_vn())
    cn.log(f"Đọc được danh sách: {trang['total']} văn bản trung ương ban hành trong 60 ngày qua.")
    for item in trang["items"]:
        chi_tiet = cn.cong.chi_tiet(str(item["id"]))
        chunks = tach_doan(chi_tiet) if chi_tiet else []
        if chunks:
            cn.log(f"Cắt được {len(chunks)} đoạn từ {item.get('docNum')} ({trang_thai(item)}). Đoạn đầu:")
            cn.log(f"  {chunks[0]['embed_text'][:300]}")
            break
    else:
        raise DungLai("Không cắt được văn bản nào trong các văn bản mới nhất, cấu trúc của cổng có thể đã đổi.")
    cn.log(f"Embedding khớp với kho, độ giống {cn.kiem_tra_embedding():.3f}")
    cn.log("Sẵn sàng cập nhật.")


def main() -> int:
    p = argparse.ArgumentParser(description="Cập nhật kho luật từ cổng của Bộ Tư pháp")
    p.add_argument("--kiem-tra", action="store_true", help="thử kết nối và embedding, không sửa gì")
    p.add_argument("--thu", action="store_true", help="liệt kê thay đổi, không sửa kho")
    p.add_argument("--tu-ngay", default=TU_NGAY, type=lambda s: date.fromisoformat(s).isoformat(),
                   help=f"thêm văn bản ban hành từ ngày này (mặc định {TU_NGAY})")
    p.add_argument("--cho-phep-doi-nhieu", action="store_true",
                   help="vẫn chạy khi rất nhiều văn bản cùng hết hiệu lực")
    args = p.parse_args()

    from services.Chat import EMBEDDING_MODEL_NAME, ChatService
    from services.Kho import Kho

    client = ChatService().embedding_client.with_options(max_retries=6)   # nhà cung cấp hay giới hạn tốc độ

    def embed(texts: List[str]) -> List[List[float]]:
        data = client.embeddings.create(model=EMBEDDING_MODEL_NAME, input=texts).data
        return [d.embedding for d in sorted(data, key=lambda d: d.index)]

    cn = CapNhat(Kho(DATA_DIR), Cong(), embed, tu_ngay=args.tu_ngay)
    try:
        if args.kiem_tra:
            kiem_tra(cn)
        else:
            cn.chay(thu=args.thu, cho_phep_doi_nhieu=args.cho_phep_doi_nhieu)
    except (LoiNguon, DungLai) as e:
        print(f"DỪNG: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
