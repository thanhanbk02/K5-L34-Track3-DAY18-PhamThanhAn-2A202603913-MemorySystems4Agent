from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model
from vi_text import find_known_locations


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Offline agent with thread, compact-summary, and persistent profile memory.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_public_ids: dict[str, str] = {}
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP3: route between offline mode and live mode.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        internal_thread_id = self._thread_key(user_id, thread_id)
        self.thread_public_ids[internal_thread_id] = thread_id
        return self._reply_offline(user_id, internal_thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return sum(
            count for key, count in self.thread_tokens.items()
            if self.thread_public_ids.get(key) == thread_id
        )

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(
            count for key, count in self.thread_prompt_tokens.items()
            if self.thread_public_ids.get(key) == thread_id
        )

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(
            self.compact_memory.compaction_count(key)
            for key, public_id in self.thread_public_ids.items()
            if public_id == thread_id
        )

    @staticmethod
    def _thread_key(user_id: str, thread_id: str) -> str:
        """Make a collision-free compact-memory key for a user/thread pair."""

        return f"{len(user_id)}:{user_id}:{thread_id}"

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Persist stable facts, process compact context, and account for a turn.

        Pseudocode:
        1. Extract stable profile facts from the incoming message.
        2. Persist those facts into `User.md`.
        3. Append the message into compact memory.
        4. Estimate prompt-context load from `User.md` + summary + recent messages.
        5. Generate a response that can answer long-term recall questions.
        6. Append the assistant reply and update token counters.
        """

        profile = self.profile_store.read_text(user_id)
        updates = extract_profile_updates(message)
        for field_name, value in updates.items():
            label = PROFILE_FIELDS.get(field_name, field_name.replace("_", " ").title())
            marker = f"- {label}: "
            lines = profile.splitlines()
            existing_index = next(
                (index for index, line in enumerate(lines) if line.startswith(marker)),
                None,
            )
            new_entry = f"- {label}: {value}"
            if existing_index is None:
                lines.append(new_entry)
            else:
                lines[existing_index] = new_entry
            profile = "\n".join(lines)
        if updates:
            self.profile_store.write_text(user_id, profile)

        # The user input is stored once and included once in prompt accounting.
        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(thread_id, "assistant", response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + (
            estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """TODO CP3: estimate the context carried into one turn.

        Hint:
        - Include `User.md`
        - Include compact summary text
        - Include recent kept messages
        """

        profile = self.profile_store.read_text(user_id)
        context = self.compact_memory.context(thread_id)
        messages = context["messages"]
        summary = context["summary"]
        assert isinstance(messages, list) and isinstance(summary, str)

        # Current message is already in recent messages or summary; never add it
        # separately. Include the complete profile and compact context once.
        prompt_parts = [profile, summary]
        prompt_parts.extend(item["content"] for item in messages)
        return estimate_tokens("\n".join(part for part in prompt_parts if part))

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """TODO CP3: return a deterministic answer using persisted memory.

        Make sure the advanced agent can answer questions like:
        - "Mình tên gì?"
        - "Hiện tại mình làm nghề gì?"
        - "Nhắc lại style trả lời mình thích"
        - questions in the long stress dataset
        """

        facts = self._parse_profile(self.profile_store.read_text(user_id))
        query = message.casefold()
        intent_markers = {
            "name": ("tên", "name", "who am i"),
            "location": (
                "ở đâu", "nơi ở", "nơi mình đang sống", "đang sống ở",
                "thành phố", "location", "live",
            ),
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
        if "location" not in requested_fields and find_known_locations(message):
            if any(marker in query for marker in ("ở", "nơi", "hiện tại", "location", "live")):
                requested_fields.append("location")

        if not requested_fields and any(
            marker in query for marker in ("tóm tắt về mình", "mô tả mình", "nhớ gì về mình")
        ):
            requested_fields = list(facts)

        values = [facts[field_name] for field_name in requested_fields if facts.get(field_name)]
        if values:
            return "Theo hồ sơ của bạn: " + "; ".join(values) + "."
        if requested_fields:
            return "Mình chưa có thông tin đó trong hồ sơ của bạn."

        # Non-profile follow-ups can still use the current thread's compact
        # context; profile recall above always uses the latest persistent facts.
        context = self.compact_memory.context(thread_id)
        evidence = "\n".join(
            [str(context["summary"]), *(item["content"] for item in context["messages"])]
        )
        if evidence:
            return "Mình sẽ dựa vào lịch sử gần đây và summary của thread này để trả lời."
        return "Mình chưa có đủ thông tin trong bộ nhớ để trả lời chính xác."

    @staticmethod
    def _parse_profile(profile: str) -> dict[str, str]:
        label_to_field = {label.casefold(): key for key, label in PROFILE_FIELDS.items()}
        facts: dict[str, str] = {}
        for line in profile.splitlines():
            if not line.startswith("- ") or ": " not in line:
                continue
            label, value = line[2:].split(": ", 1)
            field_name = label_to_field.get(label.casefold())
            if field_name:
                facts[field_name] = value
        return facts

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
