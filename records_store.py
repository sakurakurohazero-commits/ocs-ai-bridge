# -*- coding: utf-8 -*-
"""
Daily human- and AI-readable Markdown question record store.
Writes each newly answered question to `records/questions_YYYY-MM-DD.md`.
"""

from __future__ import annotations

import datetime
import os
import threading
import time
from typing import Optional

from answer_engine import parse_options

_WRITE_LOCK = threading.Lock()

QTYPE_LABELS = {
    "single": "单选题",
    "multiple": "多选题",
    "judgement": "判断题",
    "completion": "填空题",
    "short": "简答题",
}


def _format_options_md(options: str) -> str:
    raw = (options or "").strip()
    if not raw:
        return ""
    parsed = parse_options(raw)
    if parsed:
        return "\n".join(f"- **{opt.letter}.** {opt.text}" for opt in parsed)
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    return "\n".join(f"- {ln}" for ln in lines)


def append_daily_record(
    records_dir: str,
    question: str,
    qtype: str,
    options: str,
    answer: str,
    provider: str = "",
    model: str = "",
    created_at: Optional[float] = None,
) -> str:
    """
    Append one answered question to `<records_dir>/questions_YYYY-MM-DD.md`.
    Returns the target file path.
    """
    ts = float(created_at if created_at is not None else time.time())
    dt = datetime.datetime.fromtimestamp(ts)
    date_str = dt.strftime("%Y-%m-%d")
    time_str = dt.strftime("%H:%M:%S")

    os.makedirs(records_dir, exist_ok=True)
    file_path = os.path.join(records_dir, f"questions_{date_str}.md")

    type_label = QTYPE_LABELS.get(qtype or "", qtype or "未知题型")
    model_tag = f"{provider}/{model}" if provider and model else (model or provider or "unknown")
    clean_q = " ".join((question or "").split())
    opts_md = _format_options_md(options)
    clean_a = (answer or "").strip()

    block_lines = [
        f"### [{time_str}] {type_label} · `{model_tag}`",
        f"**题目**：{clean_q}",
    ]
    if opts_md:
        block_lines.append("")
        block_lines.append(opts_md)
    block_lines.append("")
    block_lines.append(f"**答案**：`{clean_a}`")
    block_lines.append("")
    block_lines.append("---")
    block_lines.append("")
    block = "\n".join(block_lines)

    with _WRITE_LOCK:
        need_header = not os.path.exists(file_path) or os.path.getsize(file_path) == 0
        with open(file_path, "a", encoding="utf-8") as f:
            if need_header:
                f.write(f"# AI 答题记录 ({date_str})\n\n")
            f.write(block)

    return file_path
