import os
import json
import re
from typing import List, Dict, Any, Generator, Optional
from services.Chat import ChatService
from services.Search import SearchService
from services.HieuLuc import today_vn

# Định nghĩa Tool cho LLM
SEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_referenced_document",
            "description": (
                "Tìm kiếm nội dung cụ thể trong một văn bản pháp luật được trích dẫn. "
                "Sử dụng KHI VÀ CHỈ KHI ngữ cảnh hiện tại nhắc đến một văn bản khác (vd: Luật X, Thông tư Y) "
                "và bạn BẮT BUỘC cần chi tiết từ văn bản đó để trả lời chính xác câu hỏi."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_ref": {
                        "type": "string",
                        "description": "Số hiệu văn bản pháp luật ĐẦY ĐỦ (ví dụ: '36/2015/QĐ-TTg'). KHÔNG điền [1], [2].",
                    },
                    "dieu_filter": {
                        "type": "string",
                        "description": "(Tùy chọn) Chỉ ghi số điều, ví dụ 'Điều 74'.",
                    },
                    "khoan_filter": {
                        "type": "string",
                        "description": "(Tùy chọn) Chỉ ghi số khoản, ví dụ 'Khoản 3'.",
                    },
                    "content_query": {
                        "type": "string",
                        "description": "(Bắt buộc) Từ khóa hoặc chủ đề cần tìm trong văn bản đó.",
                    },
                },
                "required": ["doc_ref", "content_query"],
            },
        },
    }
]

SUB_QUERY_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "sub_queries",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "reasoning": {"type": "string",'description': "suy luận ngắn gọn"},
                "queries": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["reasoning", "queries"],
            "additionalProperties": False
        }
    }
}


class RAGPipeline:
    def __init__(self):
        self.chat_service = ChatService()
        self.search_service = SearchService()
        # Giới hạn số chunk tối đa trong context để tránh tràn token
        self.MAX_CONTEXT_CHUNKS = 50
        self.MAX_TOOL_ITERATIONS = 3



    def _format_context(self, docs: List[Dict]) -> str:
        """Format context thành dạng [1]: content, [2]: content..."""
        if not docs:
            return "Không có thông tin ngữ cảnh nào."
        return "\n\n".join([
            f"[{i + 1}]: {d.get('content', '')}{self._format_validity(d)}" for i, d in enumerate(docs)
        ])

    def _format_validity(self, doc: Dict) -> str:
        """Số hiệu và tình trạng hiệu lực, để LLM không áp dụng nhầm văn bản cũ."""
        meta = doc.get("metadata", {})
        lines = []
        if meta.get("doc_num"):
            lines.append(f"Số hiệu: {meta['doc_num']}")
        if meta.get("eff_status"):
            lines.append(f"Tình trạng khi thu thập: {meta['eff_status']}")
        if meta.get("eff_from"):
            lines.append(f"Hiệu lực từ: {meta['eff_from']}")
        if doc.get("notice"):
            lines.append(f"LƯU Ý HIỆU LỰC: {doc['notice']}")
        return "".join(f"\n({line})" for line in lines)

    def _deduplicate_docs(self, docs: List[Dict]) -> List[Dict]:
        """Loại bỏ các document trùng lặp dựa trên chunk_id."""
        seen = set()
        unique_docs = []
        for doc in docs:
            doc_id = doc.get('chunk_id') or hash(doc.get('content', ''))
            if doc_id not in seen:
                seen.add(doc_id)
                unique_docs.append(doc)
        return unique_docs



    def _get_last_user_question(self, messages: List[Dict[str, str]]) -> str:
        """Lấy câu hỏi mới nhất của user, dùng để log / fallback."""
        for m in reversed(messages):
            if m.get("role") == "user":
                return m.get("content", "")
        return ""


    def _system_prompt(self) -> str:
        return (
            f"Hôm nay là ngày {today_vn():%d/%m/%Y}. "
            "Bạn là trợ lý pháp luật nội bộ cho phòng kế toán của một doanh nghiệp Việt Nam, chuyên về thuế, "
            "hóa đơn chứng từ, chế độ kế toán, lao động tiền lương và bảo hiểm bắt buộc. "
            "Hãy trả lời chính xác, chuyên nghiệp, chỉ dựa trên ngữ cảnh được cung cấp. "
            "Nếu không tìm thấy thông tin trong ngữ cảnh, hãy nói rõ là không có thông tin."
        )

    def _build_context_message(self, context_docs: List[Dict]) -> Dict[str, str]:
        """Tạo 1 system/user message chứa ngữ cảnh + quy tắc trích dẫn,
        được chèn vào NGAY TRƯỚC lượt hội thoại của user để LLM luôn thấy
        context mới nhất mà không phá vỡ cấu trúc nhiều lượt hội thoại."""
        context_text = self._format_context(context_docs)
        return {
            "role": "system",
            "content": f"""{self._system_prompt()}

Dựa trên ngữ cảnh pháp lý sau để trả lời câu hỏi mới nhất của người dùng trong hội thoại:
{context_text}

CÁCH TRẢ LỜI CHO KẾ TOÁN:
- Mở đầu bằng kết luận ngắn, dùng được ngay. Sau đó nêu căn cứ (số hiệu văn bản, Điều, Khoản) rồi cách áp dụng.
- Nêu rõ thời hạn, mức tiền, thuế suất, hồ sơ, chứng từ nếu ngữ cảnh có. KHÔNG tự đưa ra con số không có trong ngữ cảnh.
- Nếu đáp án phụ thuộc kỳ tính thuế, năm tài chính, loại hình doanh nghiệp hoặc phương pháp tính thuế mà
  người dùng chưa nói, hãy nêu giả định đang dùng và đáp án khác đi thế nào.
- Khi hai văn bản quy định khác nhau, ưu tiên văn bản đang có hiệu lực tại kỳ mà người dùng hỏi.
- Nếu dùng nguồn có dòng "LƯU Ý HIỆU LỰC", PHẢI nói với người dùng rằng văn bản đó hết hiệu lực, đã hoặc sẽ bị thay thế,
  từ ngày nào và bởi văn bản nào nếu dòng đó có ghi. Chỉ áp dụng văn bản cũ cho kỳ trước ngày đó.

QUY TẮC TRÍCH DẪN BẮT BUỘC:
- Mọi thông tin lấy từ ngữ cảnh đều phải trích dẫn nguồn.
- Sử dụng CHÍNH XÁC định dạng [N] (ví dụ: [1], [2], [3]).
- KHÔNG thêm khoảng trắng (không dùng [ 1 ]), KHÔNG dùng định dạng khác.
- Đặt mã trích dẫn ở cuối câu hoặc cuối ý tương ứng.
- Nếu ngữ cảnh NHẮC ĐẾN một văn bản khác (vd: "theo Luật X") và bạn CẦN chi tiết từ văn bản đó để trả lời
  chính xác, hãy gọi tool `search_referenced_document` thay vì trả lời ngay.
- Nếu không tìm thấy thông tin trong ngữ cảnh, hãy nói rõ là không có thông tin.
- Hãy tham khảo các lượt hội thoại trước đó (nếu có) để hiểu đúng ý người dùng, nhưng chỉ trích dẫn [N]
  cho thông tin lấy từ ngữ cảnh pháp lý ở trên.""",
        }

    def process(self, messages: List[Dict[str, str]], stream: bool = True) -> Generator[Dict[str, Any], None, None]:
        """Pipeline xử lý chính.

        messages: lịch sử hội thoại dạng [{"role": "user"/"assistant", "content": "..."}]
        theo đúng thứ tự thời gian, không cần chứa system prompt (pipeline tự thêm).
        """

        # Lọc bỏ mọi system message người dùng gửi lên (pipeline tự quản lý system prompt)
        conversation = [m for m in messages if m.get("role") in ("user", "assistant") and m.get("content")]
        if not conversation:
            yield {"step": "answer", "status": "error", "data": {"error": "Không có nội dung hội thoại hợp lệ."}}
            return

        question = self._get_last_user_question(conversation)
        

        # ==========================================
        # BƯỚC 1: SUB-QUERY (Phân tích câu hỏi, dựa trên TOÀN BỘ hội thoại)
        # ==========================================
        yield {"step": "sub_queries", "status": "processing", "data": None}

        sub_query_prompt = (
    f"Hãy phân tích đoạn hội thoại sau, tập trung vào ý định mới nhất của người dùng, "
    f"và tách câu hỏi thành các sub-queries để tìm kiếm thông tin hiệu quả hơn.\n\n"
    f"QUY TẮC BẮT BUỘC:\n"
    f"1. Mỗi sub-query PHẢI là một câu hỏi ĐẦY ĐỦ NGỮ CẢNH, hiểu được độc lập mà không cần đọc "
    f"các sub-query khác. Nếu câu hỏi gốc có chủ thể/điều kiện chung (trình độ chuyên môn, loại "
    f"hợp đồng, mốc thời gian, đối tượng áp dụng...), BẮT BUỘC phải LẶP LẠI (chèn lại) điều kiện đó "
    f"vào TỪNG sub-query được tách ra — không được lược bỏ dù đã nêu ở sub-query trước.\n"
    f"2. Chỉ tách thành nhiều sub-query khi các ý có thể tìm kiếm ĐỘC LẬP mà không mất nghĩa "
    f"(vd: hai chủ đề pháp lý khác nhau, không chia sẻ chung điều kiện/chủ thể).\n"
    f"3. Nếu câu hỏi gốc chỉ có MỘT ý chính, hoặc các ý nhỏ gắn chặt với nhau và không thể tách rời "
    f"mà vẫn giữ đủ nghĩa, hãy trả về DUY NHẤT 1 sub-query giống với câu hỏi gốc (diễn đạt lại rõ hơn "
    f"nếu cần) thay vì cố tách ra nhiều ý.\n"
    f"4. Viết đầy đủ các từ viết tắt kế toán, thuế (vd: TNDN = thu nhập doanh nghiệp, GTGT = giá trị gia tăng, "
    f"TNCN = thu nhập cá nhân, TSCĐ = tài sản cố định, BHXH = bảo hiểm xã hội, HĐĐT = hóa đơn điện tử).\n\n"
    f"Trả về kết quả dưới dạng JSON thuần túy với key 'queries'.\n\n"
)

        try:
            sub_query_response = ""
            # stream=False -> ChatService yield đúng 1 lần: response.choices[0].message
            for message in self.chat_service.generate_response(
                messages=[
                    {"role": "system", "content": self._system_prompt() + "\n\n" + sub_query_prompt},
                    *messages
                ],
                
                response_format=SUB_QUERY_SCHEMA,
                stream=False,
            ):
                
                sub_query_response = json.loads(message.content)

            sub_queries = sub_query_response.get("queries") or [question]
        except Exception as e:
            print(f"Lỗi khi parse sub-queries: {e}")
            sub_queries = [question]

        yield {"step": "sub_queries", "status": "done", "data": {"queries": sub_queries}}

        # ==========================================
        # BƯỚC 2: SEARCH (Semantic Search ban đầu)
        # ==========================================
        yield {"step": "retrieval", "status": "processing", "data": None}

        retrieved_docs = []
        search_errors = []
        for sq in sub_queries:
            try:
                docs = self.search_service.semantic_search(query=sq, top_k=10)
                retrieved_docs.extend(docs)
            except Exception as e:
                print(f"Lỗi tìm kiếm: {e}")
                search_errors.append(str(e))

        # Mọi truy vấn đều lỗi: dừng và báo, không để LLM trả lời khi chưa tra cứu được gì
        if search_errors and len(search_errors) == len(sub_queries):
            yield {"step": "answer", "status": "error",
                   "data": {"error": f"Không tra cứu được kho văn bản: {search_errors[0]}"}}
            return

        unique_docs = self._deduplicate_docs(retrieved_docs)
        context_docs = unique_docs[:self.MAX_CONTEXT_CHUNKS]

        yield {
            "step": "retrieval",
            "status": "done",
            "data": {"count": len(context_docs)},
        }
        citation_map: Dict[str, Any] = {str(i + 1): d for i, d in enumerate(context_docs)}

        # ==========================================
        # BƯỚC 2.5: CONTEXT READY
        # ------------------------------------------
        # Trả ra citations/sources NGAY khi vừa retrieval xong, TRƯỚC khi
        # LLM bắt đầu trả lời — để sidebar tài liệu tham khảo hiện lên sớm
        # cho người dùng xem trong lúc chờ LLM sinh câu trả lời.
        #
        # QUAN TRỌNG: KHÔNG dùng step="answer", status="done" ở đây, vì đó
        # là tín hiệu "câu trả lời đã hoàn tất" thật sự ở cuối luồng — nếu
        # dùng trùng, frontend sẽ tưởng câu trả lời xong ngay từ đầu (trong
        # khi "text" chưa tồn tại) và có thể tắt luôn UI streaming.
        # Dùng step riêng "context_ready" để frontend cập nhật sidebar mà
        # không đụng vào logic xử lý "answer".
        # ==========================================
        yield {
            "step": "context_ready",
            "status": "done",
            "data": {
                "citations": citation_map,
                "sources": context_docs,
            },
        }

        # ==========================================================
        # BƯỚC 3+4 (GỘP): LLM STREAM — vừa quyết định tool call vừa
        # trả lời trực tiếp trong CÙNG một lần gọi, giống code mẫu.
        # Lặp tối đa MAX_TOOL_ITERATIONS lần nếu LLM liên tục gọi tool.
        # ==========================================================
        # Cấu trúc: [system prompt, system context+quy tắc trích dẫn, ...toàn bộ hội thoại gốc]
        # Giữ nguyên multi-turn để LLM hiểu đúng mạch hội thoại, thay vì gộp hết vào 1 user message.
        llm_messages = [
            self._build_context_message(context_docs),
            *conversation,
        ]

        full_answer = ""

        # Thêm 1 lượt cuối không cho gọi tool, để luôn có câu trả lời sau khi hết lượt tra cứu
        for iteration in range(self.MAX_TOOL_ITERATIONS + 1):
            did_tool_call = False
            did_content = False

            # Buffer để gom các mảnh tool_call arguments bị chia nhỏ qua nhiều chunk
            # key = index của tool call trong response (OpenAI có thể trả nhiều tool_calls song song)
            tool_call_buffers: Dict[int, Dict[str, Any]] = {}

            try:
                response_stream = self.chat_service.generate_response(
                    messages=llm_messages,
                    tools=SEARCH_TOOLS,
                    tool_choice="auto" if iteration < self.MAX_TOOL_ITERATIONS else "none",
                    stream=True,
                )
            except Exception as e:
                yield {"step": "answer", "status": "error", "data": {"error": str(e)}}
                return

            if iteration == 0:
                yield {"step": "tool_call", "status": "processing", "data": None}
                yield {"step": "answer", "status": "start", "data": None}

            try:
                for chunk in response_stream:
                    # ChatService yield {"error": ...} thay vì raise khi có lỗi ở giữa stream
                    if isinstance(chunk, dict) and "error" in chunk:
                        raise Exception(chunk["error"])
                    if not getattr(chunk, "choices", None):
                        continue
                    delta = chunk.choices[0].delta

                    # --- Trả lời trực tiếp (không cần tool) ---
                    if getattr(delta, "content", None):
                        did_content = True
                        piece = delta.content
                        full_answer += piece
                        yield {
                            "step": "answer",
                            "status": "streaming",
                            # citations đã gửi ở "context_ready"; gửi lại theo từng mẩu chữ rất nặng
                            "data": {"chunk": piece},
                        }

                    # --- Tool call (có thể tới theo từng mảnh nhỏ) ---
                    if getattr(delta, "tool_calls", None):
                        did_tool_call = True
                        for tc_delta in delta.tool_calls:
                            idx = tc_delta.index
                            if idx not in tool_call_buffers:
                                tool_call_buffers[idx] = {
                                    "id": tc_delta.id or "",
                                    "name": "",
                                    "arguments": "",
                                }
                            buf = tool_call_buffers[idx]
                            if tc_delta.id:
                                buf["id"] = tc_delta.id
                            if tc_delta.function and tc_delta.function.name:
                                buf["name"] += tc_delta.function.name
                            if tc_delta.function and tc_delta.function.arguments:
                                buf["arguments"] += tc_delta.function.arguments

            except Exception as e:
                yield {"step": "answer", "status": "error", "data": {"error": str(e)}}
                return

            # Nếu vòng này LLM không gọi tool -> đã trả lời xong, thoát loop
            if not did_tool_call:
                break

            # ---- Xử lý các tool call đã gom được ----
            assistant_tool_calls = []
            for idx in sorted(tool_call_buffers.keys()):
                buf = tool_call_buffers[idx]
                assistant_tool_calls.append({
                    "id": buf["id"],
                    "type": "function",
                    "function": {
                        "name": buf["name"],
                        "arguments": buf["arguments"],
                    },
                })

            # Thêm assistant message chứa tool_calls vào history (bắt buộc theo chuẩn OpenAI)
            llm_messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": assistant_tool_calls,
            })

            for tc in assistant_tool_calls:
                if tc["function"]["name"] != "search_referenced_document":
                    # tool lạ, bỏ qua an toàn
                    llm_messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": "Tool không được hỗ trợ.",
                    })
                    continue

                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}

                yield {"step": "tool_call", "status": "detected", "data": {"args": args}}

                try:
                    extra_docs = self.search_service.doc_ref_search(
                        query=args.get("content_query", question),
                        doc_ref=args.get("doc_ref"),
                        article_filter=args.get("dieu_filter"),
                        clause_filter=args.get("khoan_filter"),
                        top_k=5,
                    )
                except Exception as e:
                    print(f"Lỗi thực thi tool: {e}")
                    extra_docs = []
                    yield {"step": "tool_call", "status": "error", "data": {"error": str(e)}}

                if extra_docs:
                    context_docs = self._deduplicate_docs(context_docs + extra_docs)[:self.MAX_CONTEXT_CHUNKS]
                    citation_map = {str(i + 1): d for i, d in enumerate(context_docs)}
                    yield {"step": "tool_call", "status": "executed", "data": {"found_count": len(extra_docs)}}

                    # Context vừa được bổ sung -> phát lại "context_ready" để
                    # frontend cập nhật sidebar với danh sách tài liệu mới nhất.
                    yield {
                        "step": "context_ready",
                        "status": "done",
                        "data": {
                            "citations": citation_map,
                            "sources": context_docs,
                        },
                    }

                    tool_result_content = (
                        f"Đã tìm thấy {len(extra_docs)} đoạn trích từ văn bản {args.get('doc_ref')}. "
                        f"Ngữ cảnh đầy đủ đã được cập nhật ở lượt tiếp theo."
                    )
                else:
                    yield {"step": "tool_call", "status": "executed", "data": {"found_count": 0, "message": "Không tìm thấy thông tin"}}
                    tool_result_content = f"Không tìm thấy thông tin bổ sung trong văn bản {args.get('doc_ref')}."

                llm_messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": tool_result_content,
                })

            # Cập nhật lại phần "ngữ cảnh" cho lượt gọi tiếp theo bằng cách
            # thêm 1 user message mới chứa context đã bổ sung, để model
            # thực sự "nhìn thấy" nội dung mới lấy được (không chỉ là message
            # thông báo suông ở trên).
            llm_messages.append({
                "role": "user",
                "content": (
                    f"Đây là ngữ cảnh đầy đủ đã được cập nhật sau khi tra cứu thêm:\n\n"
                    f"{self._format_context(context_docs)}\n\n"
                    f"Hãy trả lời câu hỏi gốc: {question}\n"
                    f"Nhớ tuân thủ quy tắc trích dẫn [N] như đã nêu. Nếu vẫn còn thiếu thông tin quan trọng "
                    f"và cần tra cứu thêm văn bản khác, hãy tiếp tục gọi tool."
                ),
            })

            yield {"step": "tool_call", "status": "done", "data": None}
            # loop tiếp -> gọi lại LLM với context mới

        if not full_answer.strip():
            yield {"step": "answer", "status": "error",
                   "data": {"error": "Mô hình không trả về câu trả lời. Hãy thử lại hoặc diễn đạt khác."}}
            return

        # ==========================================
        # KẾT THÚC: phát tín hiệu answer/done thật sự
        # ==========================================
        yield {
            "step": "answer",
            "status": "done",
            "data": {
                "text": full_answer,
                "citations": citation_map,
            },
        }
