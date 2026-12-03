from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """A deterministic agent whose memory exists only within each thread.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return a reply using only the in-memory history for ``thread_id``.

        The required core path is deliberately offline and deterministic. The
        optional live provider hook can be added separately without changing
        this interface.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Store this turn, respond deterministically, and account for token use.

        Prompt load is measured after adding the current user message but before
        adding the assistant response, so the current input is counted exactly
        once. Earlier assistant messages remain part of subsequent prompts.
        """

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_text = "\n".join(
            f"{item['role']}: {item['content']}" for item in session.messages
        )
        prompt_tokens = estimate_tokens(prompt_text)
        response = self._offline_response(thread_id, message)

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _offline_response(self, thread_id: str, message: str) -> str:
        """Answer simple recall questions from user messages in this thread only."""

        from memory_store import extract_profile_updates

        session = self.sessions[thread_id]
        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts.update(extract_profile_updates(item["content"]))

        query = message.casefold()
        intent_markers = {
            "name": ("tên", "name", "who am i"),
            "location": ("ở đâu", "nơi ở", "thành phố", "location", "live"),
            "profession": ("nghề", "công việc", "làm gì", "profession", "job"),
            "response_style": ("style", "phong cách", "cách trả lời", "trả lời như thế nào"),
            "interests": ("mối quan tâm", "quan tâm kỹ thuật", "interests"),
            "favorite_drink": ("đồ uống", "uống yêu thích", "drink"),
            "favorite_food": ("món ăn", "food"),
            "pet": ("thú cưng", "nuôi con gì", "pet"),
        }
        requested_fields = [
            field_name
            for field_name, markers in intent_markers.items()
            if any(marker in query for marker in markers)
        ]

        # A broad recap request can use all facts already mentioned in-thread.
        if not requested_fields and any(
            marker in query for marker in ("nhắc lại", "tóm tắt", "nhớ gì", "recap")
        ):
            requested_fields = list(facts)

        available = [
            facts[field_name] for field_name in requested_fields if facts.get(field_name)
        ]
        if available:
            return "Trong cuộc trò chuyện này, mình nhớ: " + "; ".join(available) + "."
        if requested_fields:
            return "Mình chưa biết thông tin đó trong thread này."
        if facts:
            return "Mình đã ghi nhận thông tin trong thread hiện tại."
        return "Mình chưa có đủ thông tin trong thread này để trả lời."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
