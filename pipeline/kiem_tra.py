"""Thử hai API trong .env với kho luật thật trước khi bật bot. Không sửa gì.

    python -m pipeline.kiem_tra ["câu hỏi thử"]
"""
import sys

import numpy as np

from services.RAGPipeline import SEARCH_TOOLS, RAGPipeline

CAU_HOI = "Thời hạn nộp tờ khai thuế giá trị gia tăng theo tháng là khi nào?"
DO_GIONG_TOI_THIEU = 0.95


class ChuaDat(RuntimeError):
    pass


def kiem_tra_embedding(search) -> float:
    """Embed lại vài đoạn có sẵn. Khác mô hình thì bot vẫn chạy nhưng tìm ra điều luật sai."""
    giong = []
    for noi_dung, cu in search.kho.lay_mau(5):
        try:
            moi = search._embed_query(noi_dung)
        except Exception as e:
            raise ChuaDat(f"Không gọi được API embedding: {e}") from e
        giong.append(float(np.dot(cu, moi)))
    if min(giong) < DO_GIONG_TOI_THIEU:
        raise ChuaDat(
            f"Mô hình embedding không khớp với kho (độ giống {min(giong):.3f}, cần từ {DO_GIONG_TOI_THIEU}). "
            "Kiểm tra EMBEDDING_MODEL_NAME, phải là Qwen3-Embedding-0.6B."
        )
    return min(giong)


def kiem_tra_tool(chat) -> None:
    """Bot cần mô hình biết gọi tool để tra chéo văn bản được dẫn chiếu."""
    loi_nhac = "Dùng tool để tìm quy định về hóa đơn trong văn bản 123/2020/NĐ-CP. Không tự trả lời."
    for chunk in chat.generate_response(
        messages=[{"role": "user", "content": loi_nhac}], tools=SEARCH_TOOLS, stream=True
    ):
        if isinstance(chunk, dict):
            raise ChuaDat(chunk["error"])
        if chunk.choices and chunk.choices[0].delta.tool_calls:
            return
    raise ChuaDat("Mô hình trả lời không gọi tool. Hãy chọn mô hình có hỗ trợ tool calling.")


def hoi_thu(pipeline, cau_hoi: str) -> str:
    for event in pipeline.process([{"role": "user", "content": cau_hoi}]):
        if event["step"] != "answer":
            continue
        if event["status"] == "error":
            raise ChuaDat(event["data"]["error"])
        if event["status"] == "done":
            return event["data"]["text"]
    raise ChuaDat("Bot không trả lời.")


def main() -> int:
    cau_hoi = sys.argv[1] if len(sys.argv) > 1 else CAU_HOI
    pipeline = RAGPipeline()
    try:
        print(f"Embedding: đạt, độ giống với kho {kiem_tra_embedding(pipeline.search_service):.3f}", flush=True)
        kiem_tra_tool(pipeline.chat_service)
        print("Mô hình trả lời: đạt, có gọi tool", flush=True)
        print(f"\nHỏi thử: {cau_hoi}\n\n{hoi_thu(pipeline, cau_hoi)}")
    except ChuaDat as e:
        print(f"CHƯA ĐẠT: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
