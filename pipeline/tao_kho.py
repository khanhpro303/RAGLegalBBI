"""Chuyển dữ liệu gốc (faiss.index + chunks.json) thành kho trên ổ đĩa data/kho.sqlite.

Chạy một lần sau khi giải nén data.zip, hoặc sau khi tạo lại index từ đầu:

    python -m pipeline.tao_kho [thư_mục_data]

Đọc cuốn chiếu nên không cần nạp cả kho vào RAM. Xong thì có thể xóa các file gốc.
"""
import json
import os
import shutil
import sys
from contextlib import closing
from itertools import groupby
from typing import Iterator

import faiss
import numpy as np

from services.Kho import (
    CHI_MUC, SCHEMA, TEN_FILE, BoNen, Kho, ghi_van_ban, ghi_vector, ket_noi,
)

SO_MAU_HUAN_LUYEN = 20_000
SO_DOAN_MOI_LUOT = 5_000


def doc_mang_json(path: str, co_khoi: int = 1 << 20) -> Iterator[dict]:
    """Đọc lần lượt từng phần tử của một file JSON là mảng các object."""
    giai_ma = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        dem = f.read(co_khoi).lstrip()
        if not dem.startswith("["):
            raise ValueError(f"{path} không phải là một mảng JSON.")
        vi_tri = 1
        while True:
            while vi_tri < len(dem) and dem[vi_tri] in " \t\r\n,":
                vi_tri += 1
            if vi_tri < len(dem) and dem[vi_tri] == "]":
                return
            try:
                phan_tu, vi_tri = giai_ma.raw_decode(dem, vi_tri)
            except json.JSONDecodeError:
                them = f.read(co_khoi)
                if not them:
                    raise ValueError(f"{path} bị cắt cụt, hãy tải lại.") from None
                dem, vi_tri = dem[vi_tri:] + them, 0
                continue
            yield phan_tu


def mo_vector(path: str):
    """(index, vectors, dòng): vectors nằm trên ổ đĩa, dòng[i] là vị trí vector của đoạn i hoặc -1."""
    index = faiss.read_index(path, faiss.IO_FLAG_MMAP_IFC)
    ids = faiss.vector_to_array(index.id_map)
    phang = faiss.downcast_index(index.index)
    vectors = faiss.rev_swig_ptr(phang.get_xb(), index.ntotal * index.d).reshape(-1, index.d)
    dong = np.full(ids.max() + 1, -1, dtype=np.int64)
    dong[ids] = np.arange(len(ids))
    return index, vectors, dong


def tao_kho(data_dir: str = "data") -> None:
    index_file = os.path.join(data_dir, "faiss.index")
    chunks_file = os.path.join(data_dir, "chunks.json")
    dich = os.path.join(data_dir, TEN_FILE)
    tam = dich + ".tam"
    for path in (index_file, chunks_file):
        if not os.path.exists(path):
            raise SystemExit(f"Không tìm thấy {path}. Hãy giải nén data.zip trước.")
    if os.path.exists(dich):
        raise SystemExit(f"{dich} đã có. Muốn tạo lại từ đầu thì đổi tên hoặc xóa file đó trước.")
    if os.path.exists(tam):
        os.remove(tam)
    can = int(os.path.getsize(index_file) * 0.7 + os.path.getsize(chunks_file))
    trong = shutil.disk_usage(data_dir).free
    if trong < can:
        raise SystemExit(f"Cần khoảng {can / 1e9:.1f} GB ổ đĩa trống, hiện còn {trong / 1e9:.1f} GB.")

    index, vectors, dong = mo_vector(index_file)
    mau = np.linspace(0, len(vectors) - 1, min(SO_MAU_HUAN_LUYEN, len(vectors)), dtype=int)
    bo_nen = BoNen.huan_luyen(vectors[mau])

    with closing(ket_noi(tam)) as con:
        # File tạm hỏng thì làm lại, nên tắt nhật ký và ghi đồng bộ cho nhanh
        con.executescript("PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF;" + SCHEMA + CHI_MUC)
        con.execute("BEGIN")
        con.execute("INSERT INTO cau_hinh VALUES ('bo_nen', ?)", (bo_nen.ghi(),))
        so_doan = _chep(con, chunks_file, vectors, dong, bo_nen)
        con.execute("COMMIT")
        con.execute("PRAGMA journal_mode = WAL")
    with open(tam, "rb") as f:
        os.fsync(f.fileno())

    if so_doan < len(dong):
        raise SystemExit(f"chunks.json có {so_doan} đoạn nhưng index cần {len(dong)}: hai file không cùng bộ.")
    os.replace(tam, dich)
    print(f"Đã tạo {dich}: {so_doan} đoạn, {os.path.getsize(dich) / 1e9:.1f} GB.")
    _kiem_tra(Kho(data_dir), index, vectors)


def _chep(con, chunks_file, vectors, dong, bo_nen) -> int:
    """Chép mọi đoạn, trả về số đoạn đọc được. Đoạn thứ i ứng với id i trong index gốc."""
    da_co = set()
    cho = []   # (id mới, dòng vector) chờ ghi

    def xa():
        if cho:
            ids, cac_dong = zip(*cho)
            ghi_vector(con, ids, vectors[list(cac_dong)], bo_nen)
            cho.clear()

    so_doan = 0
    so_lap = 0
    danh_so = enumerate(doc_mang_json(chunks_file))
    for doc_id, nhom in groupby(danh_so, key=lambda x: str(x[1]["metadata"]["doc_id"])):
        # Một văn bản có thể bị crawl hai lần: chỉ giữ một bản của mỗi đoạn
        rieng = {}
        for i, chunk in nhom:
            so_doan = i + 1
            rieng.setdefault(chunk["chunk_id"], (i, chunk))
        if doc_id in da_co:
            so_lap += 1
            continue
        da_co.add(doc_id)
        cac_doan = list(rieng.values())
        ids = ghi_van_ban(con, doc_id, [c for _, c in cac_doan])
        cho += [(id_, dong[i]) for id_, (i, _) in zip(ids, cac_doan) if i < len(dong) and dong[i] >= 0]
        if len(cho) >= SO_DOAN_MOI_LUOT:
            xa()
            print(f"\r{so_doan} đoạn, {len(da_co)} văn bản", end="", flush=True)
    xa()
    print(f"\r{so_doan} đoạn, {len(da_co)} văn bản, bỏ {so_lap} văn bản bị lặp.")
    return so_doan


def _kiem_tra(kho: Kho, index, vectors, so_cau: int = 100, top_k: int = 20) -> None:
    """So kết quả hai bước của kho mới với cách tìm vét cạn trên index gốc."""
    cau = np.array(vectors[np.linspace(0, len(vectors) - 1, min(so_cau, len(vectors)), dtype=int)])
    top_k = min(top_k, len(vectors))
    diem_goc, _ = index.search(cau, top_k)
    # So điểm thay vì so id, vì nhiều đoạn có nội dung giống hệt nhau
    khop = [
        np.mean([d >= goc[-1] - 1e-4 for d in ([d for _, d in kho.tim(v, top_k)] + [-1] * top_k)[:top_k]])
        for v, goc in zip(cau, diem_goc)
    ]
    print(f"Kiểm tra {len(cau)} câu: khớp {np.mean(khop):.1%} trong {top_k} kết quả đầu so với index gốc.")


if __name__ == "__main__":
    tao_kho(*sys.argv[1:2])
