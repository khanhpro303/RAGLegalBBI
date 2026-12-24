import numpy as np
import re
from typing import List, Optional, Dict, Any
from services.Chat import ChatService # Để lấy embedding
from services.HieuLuc import ValidityChecker, normalize_doc_num
from services.Kho import Kho

DATA_DIR = "data"

class SearchService:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.chat_service = ChatService() # Dùng để embed query
        self.kho = Kho(DATA_DIR)
        self.kho.nap_san()
        self.validity = ValidityChecker(self.kho)

    def _embed_query(self, query: str) -> np.ndarray:
        """Vector câu hỏi, chuẩn hóa như lúc tạo kho để điểm số là cosine."""
        vec = np.array(self.chat_service.get_embedding(query), dtype=np.float32)
        if vec.shape != (self.kho.so_chieu,):
            raise ValueError(
                f"Embedding trả về {vec.size} chiều nhưng kho cần {self.kho.so_chieu}. "
                "Kiểm tra EMBEDDING_MODEL_NAME, phải là Qwen3-Embedding-0.6B."
            )
        return vec / (np.linalg.norm(vec) or 1)

    def _find_docs(self, doc_ref: str) -> List[str]:
        """Các văn bản được nhắc tới: khớp đúng số hiệu, không có thì khớp theo tên."""
        if not (doc_ref or "").strip():
            return []
        so_hieu = normalize_doc_num(self._extract_doc_num(doc_ref) or doc_ref)
        return self.kho.van_ban_theo_so_hieu(so_hieu) or self.kho.van_ban_theo_ten(doc_ref)

    def semantic_search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """
        Tìm kiếm ngữ nghĩa toàn cục:
        1. Embed query.
        2. Tìm các đoạn gần nghĩa nhất trong kho.
        3. Rerank kết quả.
        """
        # 1. Embedding
        vec_np = self._embed_query(query)
        
        # 2. Tìm trong kho, lấy nhiều hơn để rerank, bỏ đoạn dưới ngưỡng
        hits = [(i, score) for i, score in self.kho.tim(vec_np, top_k * 2) if score >= self.threshold]
        chunks = self.kho.lay_doan([i for i, _ in hits])
        candidates = [{**chunks[i], "faiss_score": score} for i, score in hits if i in chunks]
        docs_text_for_rerank = [c["content"] for c in candidates]
        
        if not candidates:
            return []
            
        # 3. Rerank
        rerank_scores = self.chat_service.get_rerank_scores(query, docs_text_for_rerank)
        
        # Gán lại score và sort
        for i, candidate in enumerate(candidates):
            candidate["rerank_score"] = rerank_scores[i]
            candidate["final_score"] = rerank_scores[i] # Ưu tiên rerank score
        
        # Sort theo rerank_score giảm dần
        candidates.sort(key=lambda x: x["final_score"], reverse=True)
        
        # Cắt top_k cuối cùng
        final_results = []
        for item in candidates[:top_k]:
            final_results.append({
                "chunk_id": item["chunk_id"],
                "score": item["final_score"],
                "metadata": item["metadata"],
                "notice": self.validity.notice(item["metadata"].get("doc_num"), meta=item["metadata"]),
                "content": item["content"] # Nội dung đầy đủ để đưa vào context
            })
            
        return final_results

    def doc_ref_search(
        self,
        query: str,
        doc_ref: str,
        article_filter: Optional[str] = None,
        clause_filter: Optional[str] = None,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Tìm kiếm trong văn bản cụ thể (dùng cho tool).
        Hỗ trợ lọc theo Số hiệu, Điều, Khoản trước khi Semantic Rank.
        """
        # 1. Lọc theo văn bản
        matched = self.kho.doan_cua(self._find_docs(doc_ref))
        if not matched:
            return []

        # 2. Lọc theo Điều/Khoản nếu có. So khớp đúng số, để "Điều 1" không dính "Điều 10".
        # Không khớp thì bỏ bộ lọc, tìm trong cả văn bản.
        for field, wanted in (("article", article_filter), ("clause", clause_filter)):
            number = self._leading_number(wanted)
            if number:
                filtered = [m for m in matched if self._leading_number(m[1].get(field)) == number]
                matched = filtered or matched
        ids = [i for i, _ in matched]

        # 3. Semantic ranking CHỈ trong tập đã lọc
        if len(ids) > 1:
            ranked = [i for i, _ in self.kho.tim(self._embed_query(query), top_k, trong=ids)]
            ids = ranked or ids

        # 4. Build result
        chunks = self.kho.lay_doan(ids[:top_k])
        results = []
        for i in ids[:top_k]:
            if i not in chunks:
                continue
            meta = chunks[i]["metadata"]
            results.append({
                "chunk_id": chunks[i]["chunk_id"],
                "score": 1.0, # Default score cao vì đã filter thủ công
                "metadata": meta,
                "notice": self.validity.notice(meta.get("doc_num"), meta=meta),
                "content": chunks[i]["content"],
                "source": "doc_ref_search"
            })
            
        return results

    def _leading_number(self, text: Optional[str]) -> Optional[str]:
        """Số Điều/Khoản đầu tiên: "Điều 74" -> "74", "Khoản 1a" -> "1a", "2." -> "2"."""
        match = re.search(r'\d+[a-zđ]?\b', (text or "").lower())
        return match.group(0) if match else None

    def _extract_doc_num(self, text: str) -> Optional[str]:
        if not text: return None
        match = re.search(
            r'\d+[A-Za-z]*\s*/\s*\d{4}\s*/\s*[A-ZĐƯƠ]+\d*(?:-[A-ZĐƯƠ]+\d*)*',
            text, flags=re.IGNORECASE
        )
        if not match: return None
        raw = match.group(0)
        return re.sub(r'\s*/\s*', '/', raw).strip()
