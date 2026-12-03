from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass, replace
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read the conversations without changing the source dataset."""

    return json.loads(path.read_text(encoding="utf-8"))


def _expected_hits(answer: str, expected: list[str]) -> int:
    """Count case-insensitive substring matches after Unicode NFC normalization."""

    normalized_answer = unicodedata.normalize("NFC", answer).casefold()
    return sum(
        unicodedata.normalize("NFC", text).casefold() in normalized_answer
        for text in expected
    )


def recall_points(answer: str, expected: list[str]) -> float:
    """Score complete, partial, or absent recall as 1, 0.5, or 0."""

    if not expected:
        return 0.0
    hits = _expected_hits(answer, expected)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Return 5 * expected-string coverage, or 0 when expected is empty.

    This deterministic 0-5 heuristic measures coverage only. It cannot detect
    contradictions, stale facts, fluency, or whether the answer means the right
    thing. Benchmark rows average this score over recall questions only.
    """

    if not expected:
        return 0.0
    return 5.0 * _expected_hits(answer, expected) / len(expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate training and immediate recall on a freshly initialized agent.

    Pseudocode:
    1. For each conversation: feed its turns, then immediately ask its recall questions.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Give EVERY recall question its own fresh thread. Include those turns in token totals.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """

    user_ids = dict.fromkeys(conversation["user_id"] for conversation in conversations)
    bytes_before = sum(agent.memory_file_size(user_id) for user_id in user_ids)
    thread_ids: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conversation_index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        # Indexes keep threads unique even when source IDs/users are repeated.
        training_thread = f"train:{conversation_index}:{conversation['id']}"
        thread_ids.append(training_thread)
        for message in conversation["turns"]:
            agent.reply(user_id, training_thread, message)

        for question_index, question in enumerate(conversation["recall_questions"]):
            recall_thread = f"recall:{conversation_index}:{question_index}:{conversation['id']}"
            thread_ids.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, question["question"])["response"]
            # Expected strings stay entirely within scoring, never in agent input.
            expected = question["expected_contains"]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    bytes_after = sum(agent.memory_file_size(user_id) for user_id in user_ids)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread_id) for thread_id in thread_ids),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread_id) for thread_id in thread_ids),
        recall_score=sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        response_quality=sum(quality_scores) / len(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=bytes_after - bytes_before,
        compactions=sum(agent.compaction_count(thread_id) for thread_id in thread_ids),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format the six metrics as a Markdown comparison table."""

    return tabulate(
        [
            [
                row.agent_name,
                row.agent_tokens_only,
                row.prompt_tokens_processed,
                row.recall_score,
                row.response_quality,
                row.memory_growth_bytes,
                row.compactions,
            ]
            for row in rows
        ],
        headers=[
            "Agent", "Agent tokens only", "Prompt tokens processed",
            "Cross-session recall", "Response quality", "Memory growth (bytes)", "Compactions",
        ],
        tablefmt="github",
        floatfmt=".3f",
    )


def main() -> None:
    """Run the two offline suites and save a UTF-8 log beside the printed report.

    PowerShell ``>`` and ``Tee-Object`` write UTF-16 on Windows PowerShell 5.
    Opening that log as UTF-8 or GBK turns the English tables into CJK text,
    so the report file is written here with an explicit UTF-8 encoding.
    """

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        _print_benchmark()
    report = buffer.getvalue()
    sys.stdout.write(report)
    output = Path(__file__).resolve().parents[1] / "results" / "benchmark.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8", newline="\n")


def _print_benchmark() -> None:
    """Run the two offline suites with fresh agents and disposable state.

    Required benchmark sections:
    - Standard benchmark from `lab/raw-data/conversations.json`
    - Long-context stress benchmark from `lab/raw-data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    config = load_config(Path(__file__).resolve().parents[2])

    suites = (
        ("Standard benchmark", "conversations.json"),
        ("Long-Context Stress benchmark", "advanced_long_context.json"),
    )
    print("Offline benchmark; token counts are character-based estimates, not API billing.")
    print("Recall and quality are averaged over recall questions only.")
    print("Quality = 5 * matched expected strings / expected strings (empty expected: 0).")
    print("Tokens, prompt load, and compactions include training and recall threads.")
    print(
        f"Compact threshold: {config.compact_threshold_tokens}; "
        f"recent messages kept: {config.compact_keep_messages}."
    )

    for suite_name, filename in suites:
        conversations = load_conversations(config.data_dir / filename)
        rows: list[BenchmarkRow] = []
        for agent_name, agent_type in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            # A separate directory for each suite/agent/run prevents any profile
            # learned earlier from influencing this measurement. Real state is
            # never cleared, and profiles persist between conversations here.
            with TemporaryDirectory(prefix="memory-benchmark-") as temporary_state:
                suite_config = replace(config, state_dir=Path(temporary_state), live_mode=False)
                agent = agent_type(suite_config, force_offline=True)
                rows.append(run_agent_benchmark(agent_name, agent, conversations, suite_config))

        print(f"\n## {suite_name}\n")
        print(
            f"Conversations: {len(conversations)}; "
            f"training turns: {sum(len(item['turns']) for item in conversations)}; "
            f"recall questions: {sum(len(item['recall_questions']) for item in conversations)}.\n"
        )
        print(format_rows(rows))


if __name__ == "__main__":
    main()
