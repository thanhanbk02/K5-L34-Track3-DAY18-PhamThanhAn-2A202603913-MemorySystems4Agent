from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path):
    """Build a private, offline config with a low threshold for quick tests."""

    config = load_config(tmp_path)
    config.state_dir = tmp_path / "runtime"
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.compact_threshold_tokens = 80
    config.compact_keep_messages = 2
    config.live_mode = False
    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """A profile can be created, read, edited once, and kept per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("an") == ""
    assert store.file_size("an") == 0

    first_path = store.write_text("an", "Nơi ở: Huế; nơi từng đi họp: Huế")
    store.write_text("binh", "Nơi ở: Nha Trang")

    assert first_path == store.path_for("an")
    assert store.read_text("an") == "Nơi ở: Huế; nơi từng đi họp: Huế"
    assert store.edit_text("an", "Huế", "Đà Lạt") is True
    assert store.read_text("an") == "Nơi ở: Đà Lạt; nơi từng đi họp: Huế"
    assert store.edit_text("an", "không có", "x") is False
    assert store.read_text("binh") == "Nơi ở: Nha Trang"
    assert store.file_size("an") == len(
        "Nơi ở: Đà Lạt; nơi từng đi họp: Huế".encode("utf-8")
    )
    assert UserProfileStore(tmp_path / "profiles").read_text("an").endswith("Huế")


def test_compact_trigger(tmp_path: Path) -> None:
    """Compaction summarizes old content and preserves exact recent messages."""

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    messages = [
        "Mình tên là Ngọc An.",
        *(f"Bối cảnh kỹ thuật số {index}. " * 30 for index in range(8)),
        "Tin nhắn gần nhất A.",
        "Tin nhắn gần nhất B.",
    ]
    for content in messages:
        manager.append("thread-a", "user", content)

    context = manager.context("thread-a")
    assert manager.compaction_count("thread-a") >= 2
    assert context["compactions"] == manager.compaction_count("thread-a")
    assert "Ngọc An" in context["summary"]
    assert context["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất A."},
        {"role": "user", "content": "Tin nhắn gần nhất B."},
    ]

    manager.append("thread-b", "user", "Bối cảnh độc lập")
    assert manager.compaction_count("thread-b") == 0
    assert manager.context("thread-b")["messages"] == [
        {"role": "user", "content": "Bối cảnh độc lập"}
    ]


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced persists current facts; Baseline and other users remain isolated."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("an", "baseline-old", "Mình tên là Phạm Thanh An.")
    assert "Phạm Thanh An" in baseline.reply(
        "an", "baseline-old", "Mình tên gì?"
    )["response"]
    assert "Phạm Thanh An" not in baseline.reply(
        "an", "baseline-new", "Mình tên gì?"
    )["response"]
    assert baseline.memory_file_size("an") == 0

    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply(
        "an",
        "learning",
        "Mình tên là Phạm Thanh An. Mình đang sống ở Đà Nẵng. "
        "Mình làm backend engineer.",
    )
    advanced.reply(
        "an",
        "learning",
        "Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế.",
    )
    advanced.reply("an", "learning", "Hà Nội chỉ là nơi đi họp, không phải nơi mình ở.")
    advanced.reply(
        "an",
        "learning",
        "Product manager chỉ là câu đùa; nghề của mình vẫn là backend engineer.",
    )
    advanced.reply("an", "question", "Mình có sống ở Đà Nẵng không?")

    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("an", "fresh-thread", "Mình tên gì, đang ở đâu và làm nghề gì?")[
        "response"
    ]
    assert "Phạm Thanh An" in answer
    assert "Huế" in answer and "backend engineer" in answer
    assert "Đà Nẵng" not in answer
    assert "Hà Nội" not in answer and "Product manager" not in answer
    assert restarted.memory_file_size("an") > 0

    restarted.reply("other-user", "fresh-thread", "Mình tên là Người Khác. Mình ở Huế.")
    other_answer = restarted.reply("other-user", "another-thread", "Mình tên gì?")["response"]
    assert "Người Khác" in other_answer
    assert restarted.profile_store.path_for("an") != restarted.profile_store.path_for("other-user")


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Advanced compacts long history and processes less prompt than Baseline."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(36):
        text = ("Tin tức kỹ thuật và bối cảnh dài về một hệ thống phần mềm. " * 10) + str(index)
        baseline.reply("reader", "long-thread", text)
        advanced.reply("reader", "long-thread", text)

    assert advanced.compaction_count("long-thread") > 0
    assert 0 < advanced.prompt_token_usage("long-thread")
    assert advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")
    assert advanced.token_usage("long-thread") > 0
    assert estimate_tokens(" ") == 0
