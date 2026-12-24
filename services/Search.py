import faiss
import os
import numpy as np
import json
import re
from typing import List, Optional, Dict, Any
from services.Chat import ChatService # Để lấy embedding
from services.HieuLuc import ValidityChecker, normalize_doc_num

DATA_DIR           = "data"
FAISS_INDEX_FILE   = os.path.join(DATA_DIR, "faiss.index")
FAISS_ID_MAP_FILE  = os.path.join(DATA_DIR, "faiss_id_map.json")
CHUNK_MAP_FILE     = os.path.join(DATA_DIR, "chunk_map.json")
CHUNKS_FILE        = os.path.join(DATA_DIR, "chunks.json")

class SearchService:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.chat_service = ChatService() # Dùng để embed query
        
        # Load dữ liệu tĩnh
        if not os.path.exists(FAISS_INDEX_FILE):
            raise FileNotFoundError(f"Không tìm thấy file index: {FAISS_INDEX_FILE}")
        self.index = faiss.read_index(FAISS_INDEX_FILE)
        
        with open(FAISS_ID_MAP_FILE, "r") as f:
            self.faiss_id_map = {int(k): v for k, v in json.load(f).items()}
            
        with open(CHUNK_MAP_FILE, "r", encoding="utf-8") as f:
            self.chunk_map = json.load(f)
            
        self.chunk_to_faiss = {cid: fid for fid, cid in self.faiss_id_map.items()}
        self.doc_chunks: Dict[str, List[str]] = {}   # số hiệu -> chunk_id
        self.doc_titles: Dict[str, str] = {}         # số hiệu -> tên văn bản
        for chunk_id, meta in self.chunk_map.items():
            doc_num = normalize_doc_num(meta.get("doc_num"))
            self.doc_chunks.setdefault(doc_num, []).append(chunk_id)
            self.doc_titles.setdefault(doc_num, self._normalize_doc_ref(meta.get("title", "")))
        self.validity = ValidityChecker(set(self.doc_chunks))

        # Load chunks text (nếu cần thiết cho việc hiển thị nhanh, otherwise lấy từ chunk_map)
        self.chunks_text_map = {}
        if os.path.exists(CHUNKS_FILE):
            with open(CHUNKS_FILE, 'r', encoding='utf-8') as f:
                all_chunks = json.load(f)
            for c in all_chunks:
                self.chunks_text_map[c["chunk_id"]] = c.get("embed_text", "")
        elif not any(meta.get("content") for meta in self.chunk_map.values()):
            raise FileNotFoundError(
                f"Thiếu {CHUNKS_FILE}: không có nội dung điều luật thì bot chỉ thấy tên văn bản."
            )

    def _embed_query(self, query: str) -> np.ndarray:
        """Vector câu hỏi, chuẩn hóa như lúc tạo index để điểm số là cosine."""
        vec = np.array([self.chat_service.get_embedding(query)], dtype=np.float32)
        if vec.shape[1] != self.index.d:
            raise ValueError(
                f"Embedding trả về {vec.shape[1]} chiều nhưng index cần {self.index.d}. "
                "Kiểm tra EMBEDDING_MODEL_NAME, phải là Qwen3-Embedding-0.6B."
            )
        faiss.normalize_L2(vec)
        return vec

    def _find_doc_chunks(self, doc_ref: str) -> List[str]:
        """Các chunk của văn bản được nhắc tới: khớp đúng số hiệu, không có thì khớp theo tên."""
        if not (doc_ref or "").strip():
            return []
        exact = self.doc_chunks.get(normalize_doc_num(self._extract_doc_num(doc_ref) or doc_ref))
        if exact:
            return exact
        ref = self._normalize_doc_ref(doc_ref)
        same_title = [n for n, title in self.doc_titles.items() if title == ref]
        doc_nums = same_title or [
            n for n, title in self.doc_titles.items() if ref in title or normalize_doc_num(ref) in n
        ]
        return [cid for n in doc_nums for cid in self.doc_chunks[n]]

    def _get_chunk_content(self, chunk_id: str) -> str:
        """Lấy nội dung full của chunk."""
        # Ưu tiên lấy từ chunks_text_map, nếu không có thì reconstruct từ metadata hoặc trả về rỗng
        if chunk_id in self.chunks_text_map:
            return self.chunks_text_map[chunk_id]
        
        meta = self.chunk_map.get(chunk_id, {})
        # Fallback: ghép metadata nếu không có text sẵn (tùy cấu trúc data của bạn)
        parts = []
        if meta.get("title"): parts.append(meta["title"])
        if meta.get("article"): parts.append(meta["article"])
        if meta.get("content"): parts.append(meta["content"])
        return " | ".join(parts)

    def semantic_search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """
        Tìm kiếm ngữ nghĩa toàn cục:
        1. Embed query.
        2. FAISS search.
        3. Rerank kết quả.
        """
        # 1. Embedding
        vec_np = self._embed_query(query)
        
        # 2. FAISS Search
        scores, ids = self.index.search(vec_np, min(top_k * 2, self.index.ntotal)) # Lấy nhiều hơn để rerank
        
        candidates = []
        docs_text_for_rerank = []
        
        for score, faiss_idx in zip(scores[0], ids[0]):
            if faiss_idx < 0: continue
            chunk_id = self.faiss_id_map.get(int(faiss_idx))
            if chunk_id is None: continue
            
            meta = self.chunk_map.get(chunk_id, {})
            content = self._get_chunk_content(chunk_id)
            
            # Filter threshold sơ bộ
            if float(score) < self.threshold:
                continue
                
            candidates.append({
                "chunk_id": chunk_id,
                "faiss_score": float(score),
                "metadata": meta,
                "content": content
            })
            docs_text_for_rerank.append(content)
        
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
                "notice": self.validity.notice(item["metadata"].get("doc_num")),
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
        matched_ids = self._find_doc_chunks(doc_ref)
        if not matched_ids:
            return []

        # 2. Lọc theo Điều/Khoản nếu có. So khớp đúng số, để "Điều 1" không dính "Điều 10".
        # Không khớp thì bỏ bộ lọc, tìm trong cả văn bản.
        for field, wanted in (("article", article_filter), ("clause", clause_filter)):
            number = self._leading_number(wanted)
            if number:
                filtered = [
                    cid for cid in matched_ids
                    if self._leading_number(self.chunk_map[cid].get(field)) == number
                ]
                matched_ids = filtered or matched_ids

        # 3. Semantic ranking CHỈ trong tập đã lọc
        if len(matched_ids) > 1:
            faiss_ids = [self.chunk_to_faiss[cid] for cid in matched_ids if cid in self.chunk_to_faiss]
            if faiss_ids:
                selector = faiss.IDSelectorBatch(np.array(faiss_ids, dtype=np.int64))
                _, ids = self.index.search(
                    self._embed_query(query),
                    min(top_k, len(faiss_ids)),
                    params=faiss.SearchParameters(sel=selector),
                )
                matched_ids = [self.faiss_id_map[int(fid)] for fid in ids[0] if fid >= 0]

        # 4. Build result
        results = []
        for cid in matched_ids[:top_k]:
            meta = self.chunk_map.get(cid, {})
            content = self._get_chunk_content(cid)
            results.append({
                "chunk_id": cid,
                "score": 1.0, # Default score cao vì đã filter thủ công
                "metadata": meta,
                "notice": self.validity.notice(meta.get("doc_num")),
                "content": content,
                "source": "doc_ref_search"
            })
            
        return results

    def _normalize_doc_ref(self, text: str) -> str:
        if not text: return ""
        return re.sub(r'\s+', ' ', text.strip().lower())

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
