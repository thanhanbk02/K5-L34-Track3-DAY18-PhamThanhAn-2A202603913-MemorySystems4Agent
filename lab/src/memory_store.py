from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """TODO CP1: implement a simple token estimator.

    Example idea:
    - Strip whitespace
    - Return 0 for empty text
    - Approximate tokens from character count, e.g. len(text) / 4
    """

    normalized = (text or "").strip()
    if not normalized:
        return 0
    # A small deterministic character-based estimate, shared by both agents.
    return (len(normalized) + 3) // 4


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    TODO CP1:
    - Map each user id to one markdown file
    - Support read / write / edit operations
    - Optionally expose helpers like `facts()` or `upsert_fact()`
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id:
            raise ValueError("user_id must be a non-empty string")

        # Hex encoding is reversible and collision-free, and prevents separators,
        # drive prefixes, and '..' from becoming path components. It also avoids
        # case-folding collisions on Windows filesystems.
        root = Path(self.root_dir).resolve()
        candidate = (root / user_id.encode("utf-8").hex() / "User.md").resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("user_id resolves outside the profile directory")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0


_NEGATIVE_FACT_MARKERS = (
    "không còn", "không phải", "chứ không", "đừng nói", "thông tin cũ",
    "chỉ là câu đùa", "chỉ là nơi đi họp", "không sống ở",
)
_ROLE_PATTERN = re.compile(
    r"\b(?:(?:đang\s+)?làm|chuyển\s+sang|"
    r"nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?\s+(?:vẫn\s+)?là|"
    r"(?:mình|tôi|em)\s+(?:hiện\s+)?là)\s+"
    r"(?P<role>[\w+#.-]+(?:\s+[\w+#.-]+){0,2}\s+"
    r"(?:engineer|developer|manager|designer|architect|analyst|scientist|"
    r"consultant|teacher|researcher|administrator|specialist|lead|director))"
    r"(?!\w)",
    re.IGNORECASE,
)


def _clean_value(value: str, limit: int = 240) -> str:
    value = normalize_text(value).strip(" \t,.;:!?\"'“”‘’()[]")
    return value[:limit].rstrip()


def _is_negated_clause(text: str) -> bool:
    lowered = normalize_text(text).casefold()
    return any(marker in lowered for marker in _NEGATIVE_FACT_MARKERS)


def _positive_role(sentence: str) -> str | None:
    """Find a stated occupation while ignoring a role explicitly marked as old/noisy."""

    result = None
    for match in _ROLE_PATTERN.finditer(sentence):
        preceding = sentence[: match.start()]
        # A comma often begins a correction clause: "..., giờ chuyển sang ...".
        clause = re.split(r"[,;]", preceding)[-1]
        if _is_negated_clause(clause) or re.search(r"\bđùa\b", clause, re.IGNORECASE):
            continue
        role = match.group("role")
        role = _clean_value(role)
        if role:
            result = role
    return result


def _positive_location(sentence: str) -> str | None:
    """Find an affirmed current location, not a place mentioned as a trip/meeting."""

    result = None
    normalized = normalize_text(sentence)
    for location, position in find_known_locations(normalized):
        preceding = normalized[:position]
        clause = re.split(r"[,;]", preceding)[-1]
        lowered_clause = clause.casefold()
        tail = normalized[position + len(location):].casefold()
        if _is_negated_clause(clause):
            continue
        if any(marker in tail[:90] for marker in (
            "chỉ là nơi đi họp", "chỉ là nơi họp", "không phải nơi ở",
            "không phải nơi mình ở", "chỉ là nơi công tác",
        )):
            continue
        if any(marker in lowered_clause for marker in (
            "đi họp", "bay ra họp", "đi công tác", "đến thăm", "đang du lịch",
        )):
            continue

        # Require an explicit residence/current-place construction. The broad
        # "làm việc ở" form is useful for statements that explicitly update a
        # temporary current location, but travel/meeting clauses above are ignored.
        if re.search(
            r"\b(?:sống\s+ở|ở|hiện\s+(?:đang\s+)?ở|đang\s+ở|"
            r"chuyển\s+sang\s+(?:sống\s+)?ở|làm\s+việc\s+ở)\s*$",
            lowered_clause,
        ):
            result = location
    return result


def _extract_sentence_updates(sentence: str) -> dict[str, str]:
    sentence = normalize_text(sentence)
    lowered = sentence.casefold()
    if (
        not sentence
        or "?" in sentence
        or re.search(
            r"\b(?:là gì|tên gì|nghề gì|ở đâu|ở thành phố nào|ở tỉnh nào|"
            r"như thế nào|phải không|đúng không)\b",
            lowered,
        )
        or re.search(r"\b(?:nhắc lại|thử nhớ|nhớ lại|nhớ giúp)\b", lowered)
    ):
        return {}

    updates: dict[str, str] = {}

    name_match = re.search(
        r"\b(?:mình|tôi|em)\s+tên\s+là\s+([^,.;!?]+)|"
        r"\btên\s+(?:mình|tôi|em)\s+là\s+([^,.;!?]+)",
        sentence,
        re.IGNORECASE,
    )
    if name_match:
        name = _clean_value(next(group for group in name_match.groups() if group))
        if name and not _is_negated_clause(sentence[: name_match.start()]):
            updates["name"] = name

    location = _positive_location(sentence)
    if location:
        updates["location"] = location

    role = _positive_role(sentence)
    if role:
        updates["profession"] = role

    drink_match = re.search(
        r"(?:đồ\s+uống\s+yêu\s+thích(?:\s+của\s+mình)?\s+là|"
        r"mình\s+(?:vẫn\s+)?uống)\s+([^,.;!?]+)",
        sentence,
        re.IGNORECASE,
    )
    if drink_match:
        drink = _clean_value(drink_match.group(1))
        if drink and not _is_negated_clause(sentence[: drink_match.start()]):
            updates["favorite_drink"] = drink

    food_match = re.search(
        r"món\s+ăn\s+yêu\s+thích(?:\s+của\s+mình)?\s+là\s+([^,.;!?]+)",
        sentence,
        re.IGNORECASE,
    )
    if food_match:
        food = _clean_value(food_match.group(1))
        if food and not _is_negated_clause(sentence[: food_match.start()]):
            updates["favorite_food"] = food

    pet_match = re.search(
        r"(?:mình\s+)?nuôi\s+(?:một\s+)?(?:bé\s+)?([^,.;!?]+)",
        sentence,
        re.IGNORECASE,
    )
    if pet_match:
        pet = _clean_value(pet_match.group(1))
        if pet and not _is_negated_clause(sentence[: pet_match.start()]):
            updates["pet"] = pet

    # Save explicit preferences about response style, not arbitrary instructions.
    style_signal = re.search(
        r"\b(?:(?:mình|tôi)\s+(?:không\s+)?(?:muốn|thích|ưu\s+tiên)|"
        r"hãy|cứ|bạn\s+thử)\b",
        lowered,
    )
    if re.search(
        r"\b(?:trả\s+lời|câu\s+trả\s+lời|style\s+trả\s+lời|"
        r"cách\s+giải\s+thích|mình\s+thích\s+cách\s+giải\s+thích)\b",
        lowered,
    ) and style_signal and re.search(
        r"\b(?:ngắn|gọn|bullet|rõ\s+ý|ví\s+dụ|cấu\s+trúc|lan\s+man|trade-off)\b",
        lowered,
    ) and not _is_negated_clause(sentence):
        updates["response_style"] = _clean_value(sentence)

    # Record technical interests only when the sentence explicitly expresses
    # interest, preference, study, or current focus.
    interest_signal = re.search(
        r"\b(?:mình\s+thích|tôi\s+thích|quan\s+tâm|đang\s+học|"
        r"học\s+thêm|mối\s+quan\s+tâm|đang\s+đọc)\b",
        lowered,
    )
    technical_topic = re.search(
        r"\b(?:python|mlops|rag|evaluation|benchmark|agent|memory|pipeline|async)\b",
        sentence,
        re.IGNORECASE,
    ) or re.search(r"(?<!\w)AI(?!\w)", sentence)
    if interest_signal and technical_topic and not _is_negated_clause(sentence):
        updates["interests"] = _clean_value(sentence)

    return updates


def extract_profile_updates(message: str) -> dict[str, str]:
    """TODO CP1: convert raw user text into stable profile facts.

    Field cần nhớ: xem `PROFILE_FIELDS` ở đầu file.

    Không cần viết regex cho mọi cách nói. Hai hướng đều hợp lệ:
    - đơn giản: giữ các câu khẳng định ổn định (bỏ câu hỏi) làm "ghi chú", recall bằng từ khoá
    - có cấu trúc (bonus): tách thành field theo `PROFILE_FIELDS`

    Có thể dùng helper cho sẵn trong `vi_text.py`: `normalize_text()`, `split_sentences()`,
    `find_known_locations()`.

    Pseudocode:
    1. Tách câu, bỏ câu hỏi.
    2. Lấy fact từ câu khẳng định; cẩn thận với đính chính ("không còn...", "giờ chuyển sang...")
       và nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp").
    3. Return only the facts that are confidently present in the message.
    """

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        updates.update(_extract_sentence_updates(sentence))
    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """TODO CP1: create a compact summary of older messages.

    This can be heuristic text concatenation first.
    Later, you can replace it with an LLM-based summary if desired.
    """

    if max_items <= 0:
        return ""

    facts: dict[str, str] = {}
    notes: list[str] = []

    for message in messages:
        if message.get("role") == "summary":
            # Preserve record boundaries in an earlier generated summary so
            # facts and notes can be carried through repeated compactions.
            for line in message.get("content", "").splitlines():
                line = normalize_text(line)
                if line.startswith("[fact] ") and ": " in line:
                    key, value = line[len("[fact] "):].split(": ", 1)
                    facts[key] = value
                elif line.startswith("[note] "):
                    note = line[len("[note] "):]
                    if note and note not in notes:
                        notes.append(note)
            continue

        content = normalize_text(message.get("content", ""))
        if not content:
            continue

        sentence_updates = extract_profile_updates(content)
        facts.update(sentence_updates)

        # Keep a short excerpt for meaningful non-profile context. Long source
        # messages are bounded so a summary is genuinely smaller than the text
        # it replaces in long-thread runs.
        excerpt = content[:120].rstrip()
        if len(content) > 120:
            excerpt = excerpt.rsplit(" ", 1)[0].rstrip() + "…"
        if excerpt and excerpt not in notes:
            notes.append(excerpt)

    entries = [f"[fact] {key}: {_clean_value(value, 180)}" for key, value in facts.items()]
    entries.extend(f"[note] {note}" for note in notes)
    return "\n".join(entries[:max_items])


@dataclass
class CompactMemoryManager:
    """TODO CP1: implement compact memory for long threads.

    Goal:
    - Keep recent messages in full
    - When the thread grows too large, move older content into a summary
    - Track how many compactions happened for benchmarking
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        # TODO CP1:
        # 1. create thread state if missing
        # 2. append the new message
        # 3. trigger compaction if needed
        thread = self.state.setdefault(
            thread_id,
            {"messages": [], "summary": "", "compactions": 0},
        )
        messages = thread["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})

        summary = thread["summary"]
        assert isinstance(summary, str)
        prompt_parts = [summary, *(message["content"] for message in messages)]
        if estimate_tokens("\n".join(prompt_parts)) <= self.threshold_tokens:
            return

        keep_count = max(0, self.keep_messages)
        if len(messages) <= keep_count:
            return

        split_at = len(messages) - keep_count
        old_messages = messages[:split_at]
        recent_messages = messages[split_at:]
        summary_input: list[dict[str, str]] = []
        if summary:
            summary_input.append({"role": "summary", "content": summary})
        summary_input.extend(old_messages)
        thread["summary"] = summarize_messages(summary_input, max_items=12)
        thread["messages"] = recent_messages
        thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        messages = thread["messages"]
        assert isinstance(messages, list)
        return {
            "messages": [dict(message) for message in messages],
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
