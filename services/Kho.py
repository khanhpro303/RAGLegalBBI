"""Kho luật nằm trên ổ đĩa (data/kho.sqlite), chỉ giữ trong RAM bản nén để lọc thô.

Tìm kiếm chạy hai bước:
1. Lọc thô: mỗi đoạn có một mã nén 1 bit/chiều (RaBitQ, 136 byte thay vì 4096), nằm hết
   trong RAM. Quét toàn bộ mã để lấy SO_UNG_VIEN đoạn có vẻ gần nhất.
2. Chấm lại: đọc vector đầy đủ của các đoạn đó từ ổ đĩa và tính điểm cosine thật.

File ở chế độ WAL và mỗi thao tác ghi là một giao dịch, nên chương trình cập nhật có thể ghi
trong lúc bot đang chạy. Bot thấy thay đổi ở lần tìm kế tiếp.

Tạo kho lần đầu từ dữ liệu gốc: python -m pipeline.tao_kho
"""
import json
import os
import re
import sqlite3
import threading
from contextlib import closing, contextmanager
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import faiss
import numpy as np

from services.HieuLuc import normalize_doc_num

TEN_FILE = "kho.sqlite"
SO_UNG_VIEN = 1000
KIEU_VECTOR = np.dtype("<f2")   # float16: nửa dung lượng float32, cosine lệch dưới 1e-5

# Máy chủ có thể dùng SQLite cũ (AlmaLinux 8: 3.26), nên tránh RETURNING, bảng STRICT...
# Trang 16 KB để mỗi trang chứa được 7 vector thay vì 1.
SCHEMA = """
PRAGMA page_size = 16384;
CREATE TABLE van_ban (
    doc_id   TEXT PRIMARY KEY,
    so_hieu  TEXT NOT NULL,         -- đã chuẩn hóa, để tra theo số hiệu
    ten      TEXT NOT NULL,         -- đã chuẩn hóa, để tra theo tên
    metadata TEXT NOT NULL          -- JSON, phần chung của mọi đoạn
);
-- AUTOINCREMENT: id không bao giờ dùng lại, nhờ đó bot chỉ cần nạp thêm các id mới.
CREATE TABLE doan (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id   TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    metadata TEXT NOT NULL,         -- JSON, phần riêng của đoạn (Điều, Khoản)
    noi_dung TEXT NOT NULL
);
CREATE TABLE vecto (id INTEGER PRIMARY KEY, v BLOB NOT NULL);
CREATE TABLE ma_nen (id INTEGER PRIMARY KEY, ma BLOB NOT NULL);
CREATE TABLE cau_hinh (khoa TEXT PRIMARY KEY, gia_tri BLOB NOT NULL);
"""
CHI_MUC = """
CREATE INDEX van_ban_so_hieu ON van_ban (so_hieu);
CREATE INDEX doan_doc_id ON doan (doc_id);
"""


def chuan_hoa_ten(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def ket_noi(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path, timeout=60, isolation_level=None)
    con.execute("PRAGMA synchronous = NORMAL")
    return con


def _danh_sach(ids: Iterable[int]) -> str:
    """Ghép id vào câu SQL, vì SQLite cũ chỉ nhận tối đa 999 tham số."""
    return "(" + ",".join(str(int(i)) for i in ids) + ")"


class BoNen:
    """Nén vector thành mã 1 bit. Huấn luyện một lần khi tạo kho, sau đó chỉ dùng lại."""

    def __init__(self, index: faiss.Index):
        self._index = index
        self._xoay = index.chain.at(0)
        self.so_chieu = index.d

    @classmethod
    def huan_luyen(cls, mau: np.ndarray) -> "BoNen":
        d = mau.shape[1]
        xoay = faiss.RandomRotationMatrix(d, d)
        xoay.init(12345)
        index = faiss.IndexPreTransform(xoay, faiss.IndexRaBitQ(d, faiss.METRIC_INNER_PRODUCT))
        index.train(np.ascontiguousarray(mau, dtype=np.float32))
        return cls(index)

    @classmethod
    def doc(cls, du_lieu: bytes) -> "BoNen":
        return cls(faiss.deserialize_index(np.frombuffer(du_lieu, dtype=np.uint8)))

    def ghi(self) -> bytes:
        return faiss.serialize_index(self._index).tobytes()

    def nen(self, vectors: np.ndarray) -> np.ndarray:
        return self._index.sa_encode(np.ascontiguousarray(vectors, dtype=np.float32))

    def xoay(self, vectors: np.ndarray) -> np.ndarray:
        return self._xoay.apply(vectors)

    def index_rong(self) -> faiss.IndexRaBitQ:
        return faiss.deserialize_index(faiss.serialize_index(self._index.index))


class Kho:
    def __init__(self, data_dir: str = "data"):
        self.path = os.path.join(data_dir, TEN_FILE)
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"Không tìm thấy {self.path}. Tải và giải nén data.zip rồi chạy: python -m pipeline.tao_kho"
            )
        with self._doc() as con:
            row = con.execute("SELECT gia_tri FROM cau_hinh WHERE khoa = 'bo_nen'").fetchone()
        self._bo_nen = BoNen.doc(row[0])
        self.so_chieu = self._bo_nen.so_chieu
        # Bản nén trong RAM. _ids[i] là id của mã thứ i, luôn tăng dần.
        self._khoa = threading.Lock()
        self._tho = self._bo_nen.index_rong()
        self._ids = np.empty(0, dtype=np.int64)

    # ── Kết nối ──────────────────────────────────────────────

    @contextmanager
    def _doc(self):
        """Một giao dịch đọc: mọi câu lệnh bên trong thấy cùng một phiên bản kho."""
        with closing(ket_noi(self.path)) as con:
            con.execute("BEGIN")
            yield con

    @contextmanager
    def _ghi(self):
        with closing(ket_noi(self.path)) as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                yield con
            except BaseException:
                con.execute("ROLLBACK")
                raise
            con.execute("COMMIT")

    # ── Ghi (dùng cho chương trình cập nhật) ─────────────────

    def danh_sach_van_ban(self) -> Dict[str, Dict[str, Any]]:
        """{doc_id: {"doc_num", "eff_status", "eff_from"}}; trường kho không có thì là None."""
        with self._doc() as con:
            return {
                doc_id: {k: meta.get(k) for k in ("doc_num", "eff_status", "eff_from")}
                for doc_id, meta in (
                    (d, json.loads(m)) for d, m in con.execute("SELECT doc_id, metadata FROM van_ban")
                )
            }

    def them_van_ban(self, doc_id: str, chunks: Sequence[dict], vectors: Sequence) -> None:
        """Thêm một văn bản, hoặc thay toàn bộ nếu doc_id đã có.

        chunks: [{chunk_id, embed_text, metadata}]. vectors: mỗi đoạn một vector đã chuẩn hóa;
        None nếu đoạn không embed được, khi đó chỉ tra được theo số hiệu và Điều.
        """
        if not chunks:
            raise ValueError(f"Văn bản {doc_id} không có đoạn nào.")
        if len(chunks) != len(vectors):
            raise ValueError(f"Văn bản {doc_id}: {len(chunks)} đoạn nhưng có {len(vectors)} vector.")
        co_vector = [i for i, v in enumerate(vectors) if v is not None]
        mang = np.array([vectors[i] for i in co_vector], dtype=np.float32).reshape(len(co_vector), -1)
        if co_vector and mang.shape[1] != self.so_chieu:
            raise ValueError(f"Vector có {mang.shape[1]} chiều nhưng kho cần {self.so_chieu}.")
        if not np.isfinite(mang).all():
            raise ValueError(f"Văn bản {doc_id} có vector chứa giá trị không hợp lệ.")

        with self._ghi() as con:
            self._xoa(con, doc_id)
            ids = ghi_van_ban(con, doc_id, chunks)
            if co_vector:
                ghi_vector(con, [ids[i] for i in co_vector], mang, self._bo_nen)

    def xoa_van_ban(self, doc_id: str) -> None:
        with self._ghi() as con:
            self._xoa(con, doc_id)

    def cap_nhat_metadata(self, doc_id: str, thay_doi: Dict[str, Any]) -> None:
        """Đổi metadata chung của văn bản (ví dụ eff_status, eff_from), không embed lại."""
        with self._ghi() as con:
            row = con.execute("SELECT metadata FROM van_ban WHERE doc_id = ?", (doc_id,)).fetchone()
            if row is None:
                raise KeyError(doc_id)
            meta = {**json.loads(row[0]), **thay_doi}
            con.execute(
                "UPDATE van_ban SET so_hieu = ?, ten = ?, metadata = ? WHERE doc_id = ?",
                (*_khoa_tra_cuu(meta), _json(meta), doc_id),
            )

    def lay_mau(self, n: int) -> List[Tuple[str, np.ndarray]]:
        """n đoạn rải đều trong kho kèm vector đã lưu, để đối chiếu dịch vụ embedding."""
        with self._doc() as con:
            ids = [r[0] for r in con.execute("SELECT id FROM vecto ORDER BY id")]
            chon = [ids[i] for i in np.linspace(0, len(ids) - 1, min(n, len(ids)), dtype=int)]
            return [
                (noi_dung, np.frombuffer(v, dtype=KIEU_VECTOR).astype(np.float32))
                for noi_dung, v in con.execute(
                    "SELECT noi_dung, v FROM doan JOIN vecto USING (id) "
                    f"WHERE id IN {_danh_sach(chon)} ORDER BY id"
                )
            ]

    @staticmethod
    def _xoa(con: sqlite3.Connection, doc_id: str) -> None:
        # Mã nén của đoạn đã xóa vẫn nằm trong RAM của bot tới khi khởi động lại, nhưng không
        # hại gì: bước chấm lại không thấy vector của nó nên bỏ qua.
        for bang in ("vecto", "ma_nen"):
            con.execute(
                f"DELETE FROM {bang} WHERE id IN (SELECT id FROM doan WHERE doc_id = ?)", (doc_id,)
            )
        con.execute("DELETE FROM doan WHERE doc_id = ?", (doc_id,))
        con.execute("DELETE FROM van_ban WHERE doc_id = ?", (doc_id,))

    # ── Tìm và đọc (dùng cho bot) ────────────────────────────

    def tim(
        self, vector: np.ndarray, top_k: int, trong: Optional[Sequence[int]] = None
    ) -> List[Tuple[int, float]]:
        """[(id đoạn, cosine)] gần nhất, giảm dần. `trong`: chỉ xét các id này."""
        vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        with self._doc() as con:
            if trong is None or len(trong) > SO_UNG_VIEN:
                ids = self._loc_tho(con, vector, max(SO_UNG_VIEN, top_k), trong)
            else:
                ids = trong
            rows = con.execute(f"SELECT id, v FROM vecto WHERE id IN {_danh_sach(ids)}").fetchall()
        if not rows:
            return []
        mang = np.frombuffer(b"".join(v for _, v in rows), dtype=KIEU_VECTOR)
        diem = mang.reshape(len(rows), -1).astype(np.float32) @ vector[0]
        thu_tu = np.argsort(-diem, kind="stable")[:top_k]
        return [(rows[i][0], float(diem[i])) for i in thu_tu]

    def _loc_tho(self, con, vector, so_luong, trong) -> List[int]:
        with self._khoa:
            self._nap_ma_moi(con)
            tham_so = faiss.RaBitQSearchParameters(qb=8)
            if trong is not None:
                chon = faiss.IDSelectorBatch(np.flatnonzero(np.isin(self._ids, trong)))
                tham_so = faiss.RaBitQSearchParameters(qb=8, sel=chon)
            so_luong = min(so_luong, self._tho.ntotal)
            if so_luong == 0:
                return []
            _, vi_tri = self._tho.search(self._bo_nen.xoay(vector), so_luong, params=tham_so)
            return self._ids[vi_tri[0][vi_tri[0] >= 0]].tolist()

    def _nap_ma_moi(self, con) -> None:
        """Nạp mã nén của các đoạn thêm vào từ lần tìm trước (lần đầu là cả kho)."""
        cuoi = int(self._ids[-1]) if len(self._ids) else 0
        so_moi = con.execute("SELECT COUNT(*) FROM ma_nen WHERE id > ?", (cuoi,)).fetchone()[0]
        if not so_moi:
            return
        ids = np.empty(so_moi, dtype=np.int64)
        ma = np.empty((so_moi, self._tho.code_size), dtype=np.uint8)
        for i, (id_, m) in enumerate(
            con.execute("SELECT id, ma FROM ma_nen WHERE id > ? ORDER BY id", (cuoi,))
        ):
            ids[i] = id_
            ma[i] = np.frombuffer(m, dtype=np.uint8)
        self._tho.add_sa_codes(ma)
        self._ids = np.concatenate([self._ids, ids])

    def nap_san(self) -> None:
        """Nạp bản nén ngay lúc khởi động để câu hỏi đầu tiên không phải chờ."""
        with self._doc() as con, self._khoa:
            self._nap_ma_moi(con)

    def lay_doan(self, ids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
        """{id: {"chunk_id", "metadata", "content"}}"""
        with self._doc() as con:
            return {
                id_: {
                    "chunk_id": chunk_id,
                    "metadata": {**json.loads(chung), **json.loads(rieng)},
                    "content": noi_dung,
                }
                for id_, chunk_id, chung, rieng, noi_dung in con.execute(
                    "SELECT id, chunk_id, van_ban.metadata, doan.metadata, noi_dung "
                    f"FROM doan JOIN van_ban USING (doc_id) WHERE id IN {_danh_sach(ids)}"
                )
            }

    def __contains__(self, so_hieu: str) -> bool:
        """`so_hieu in kho`: kho có văn bản mang số hiệu này không (số hiệu đã chuẩn hóa)."""
        with self._doc() as con:
            return con.execute(
                "SELECT 1 FROM van_ban WHERE so_hieu = ? LIMIT 1", (so_hieu,)
            ).fetchone() is not None

    def van_ban_theo_so_hieu(self, so_hieu: str) -> List[str]:
        with self._doc() as con:
            return [r[0] for r in con.execute(
                "SELECT doc_id FROM van_ban WHERE so_hieu = ? ORDER BY rowid", (so_hieu,))]

    def van_ban_theo_ten(self, ten: str) -> List[str]:
        """Khớp đúng tên; không có thì lấy các văn bản có tên hoặc số hiệu chứa cụm này."""
        ten = chuan_hoa_ten(ten)
        with self._doc() as con:
            dung = [r[0] for r in con.execute(
                "SELECT doc_id FROM van_ban WHERE ten = ? ORDER BY rowid", (ten,))]
            return dung or [r[0] for r in con.execute(
                "SELECT doc_id FROM van_ban WHERE instr(ten, ?) OR instr(so_hieu, ?) ORDER BY rowid",
                (ten, normalize_doc_num(ten)))]

    def doan_cua(self, doc_ids: Sequence[str]) -> List[Tuple[int, Dict[str, Any]]]:
        """[(id, metadata riêng của đoạn)] theo thứ tự trong văn bản."""
        with self._doc() as con:
            return [
                (id_, json.loads(meta))
                for doc_id in doc_ids
                for id_, meta in con.execute(
                    "SELECT id, metadata FROM doan WHERE doc_id = ? ORDER BY id", (doc_id,)
                )
            ]


# ── Hàm ghi dùng chung với pipeline/tao_kho.py ───────────────

def _json(du_lieu: dict) -> str:
    return json.dumps(du_lieu, ensure_ascii=False, separators=(",", ":"))


def _khoa_tra_cuu(meta: dict) -> Tuple[str, str]:
    return normalize_doc_num(meta.get("doc_num")), chuan_hoa_ten(meta.get("title"))


# Trường riêng của từng đoạn; các trường còn lại giống nhau trong cả văn bản
TRUONG_RIENG = ("article", "clause")


def ghi_van_ban(con: sqlite3.Connection, doc_id: str, chunks: Sequence[dict]) -> List[int]:
    """Ghi văn bản và nội dung các đoạn, trả về id từng đoạn."""
    chung = {k: v for k, v in chunks[0]["metadata"].items() if k not in TRUONG_RIENG}
    con.execute(
        "INSERT INTO van_ban (doc_id, so_hieu, ten, metadata) VALUES (?, ?, ?, ?)",
        (doc_id, *_khoa_tra_cuu(chung), _json(chung)),
    )
    ids = []
    for c in chunks:
        rieng = {k: v for k, v in c["metadata"].items() if k in TRUONG_RIENG}
        ids.append(con.execute(
            "INSERT INTO doan (doc_id, chunk_id, metadata, noi_dung) VALUES (?, ?, ?, ?)",
            (doc_id, c["chunk_id"], _json(rieng), c["embed_text"]),
        ).lastrowid)
    return ids


def ghi_vector(con: sqlite3.Connection, ids: Sequence[int], vectors: np.ndarray, bo_nen: BoNen) -> None:
    gon = vectors.astype(KIEU_VECTOR)
    con.executemany("INSERT INTO vecto VALUES (?, ?)", ((i, v.tobytes()) for i, v in zip(ids, gon)))
    con.executemany(
        "INSERT INTO ma_nen VALUES (?, ?)", ((i, m.tobytes()) for i, m in zip(ids, bo_nen.nen(vectors)))
    )
