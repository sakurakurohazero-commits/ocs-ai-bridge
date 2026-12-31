# -*- coding: utf-8 -*-
"""
Prompt builder and answer normalization engine for OCS AnswererWrapper.

Key improvements over naive relays:
1. Parses options into indexed (A, B, C...) -> exact original text pairs.
2. Asks the model for structured JSON output (option letters for choice questions,
   boolean/canonical text for judgement, array of blanks for completion).
3. Strips <think>...</think> blocks and markdown code fences automatically.
4. Maps returned option letters back to EXACT original option text so English words
   (e.g., TCP, CPU, DNA, HTML) are never mangled and OCS text matching stays accurate.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple


OPTION_PREFIX_RE = re.compile(
    r"^\s*(?:[\(\[（【]\s*([A-Ja-j])\s*[\)\]）】]\s*[\.、:：]?\s*|([A-Ja-j])\s*[\.、:：]\s*)"
)
STANDALONE_OPTION_LABEL_RE = re.compile(
    r"^\s*(?:[\(\[（【]\s*([A-Ja-j])\s*[\)\]）】]\s*[\.、:：]?|([A-Ja-j])\s*[\.、:：])\s*$"
)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


@dataclass
class ParsedOption:
    letter: str
    text: str


def normalize_qtype(raw_type: str) -> str:
    """Normalize OCS question type into single/multiple/judgement/completion/unknown."""
    t = (raw_type or "").strip().lower()
    mapping = {
        "single": "single",
        "单选": "single",
        "单选题": "single",
        "multiple": "multiple",
        "多选": "multiple",
        "多选题": "multiple",
        "judgement": "judgement",
        "judgment": "judgement",
        "判断": "judgement",
        "判断题": "judgement",
        "completion": "completion",
        "fill": "completion",
        "填空": "completion",
        "填空题": "completion",
    }
    return mapping.get(t, t or "unknown")


def parse_options(options_raw: str) -> List[ParsedOption]:
    """
    Parse raw options text (newline separated or JSON list) into (letter, clean_text) pairs.

    Handles all common LMS formats cleanly:
    1. Chaoxing split-line format: "A.\\n选项内容\\nB.\\n选项内容"
    2. Single-line prefixed format: "A. 选项内容\\nB. 选项内容" (including multi-line continuations)
    3. Unprefixed plain lines: "选项1\\n选项2\\n选项3"
    """
    if not options_raw:
        return []

    raw = options_raw.strip()
    lines: List[str] = []

    if raw.startswith("[") and raw.endswith("]"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                for item in parsed:
                    for sub in str(item).splitlines():
                        s = sub.strip()
                        if s:
                            lines.append(s)
        except json.JSONDecodeError:
            pass

    if not lines:
        lines = [line.strip() for line in raw.splitlines() if line.strip()]

    if not lines:
        return []

    # Check whether the input uses explicit option labels (either standalone "A." or inline "A. xxx")
    def _match_label(line: str) -> Tuple[Optional[str], str, bool]:
        """Return (letter_or_None, remainder_text, is_standalone_label)."""
        m_alone = STANDALONE_OPTION_LABEL_RE.match(line)
        if m_alone:
            letter = (m_alone.group(1) or m_alone.group(2) or "").upper()
            return letter, "", True
        m_pref = OPTION_PREFIX_RE.match(line)
        if m_pref:
            letter = (m_pref.group(1) or m_pref.group(2) or "").upper()
            rest = line[m_pref.end():].strip()
            return letter, rest, (rest == "")
        return None, line, False

    matched_letters = [_match_label(ln)[0] for ln in lines]
    distinct_labels = [x for x in dict.fromkeys(l for l in matched_letters if l is not None)]
    has_explicit_labels = len(distinct_labels) >= 2 and "A" in distinct_labels and "B" in distinct_labels

    letters = "ABCDEFGHIJ"
    result: List[ParsedOption] = []

    if has_explicit_labels:
        current_letter: Optional[str] = None
        current_parts: List[str] = []

        def _flush() -> None:
            nonlocal current_letter, current_parts
            if current_letter is not None:
                text = " ".join(p for p in current_parts if p).strip()
                if text:
                    result.append(ParsedOption(letter=current_letter, text=text))
            current_letter = None
            current_parts = []

        for line in lines:
            letter, rest, is_standalone = _match_label(line)
            if letter is not None:
                _flush()
                current_letter = letter
                if not is_standalone and rest:
                    current_parts.append(rest)
            else:
                if current_letter is None:
                    # Leading unprefixed line before any labeled option
                    idx = len(result)
                    if idx < len(letters):
                        result.append(ParsedOption(letter=letters[idx], text=line))
                else:
                    current_parts.append(line)
        _flush()
        return result[: len(letters)]

    # Plain unprefixed lines: one option per line
    for idx, line in enumerate(lines):
        if idx >= len(letters):
            break
        result.append(ParsedOption(letter=letters[idx], text=line.strip()))
    return result


def normalize_images(images_raw: Any) -> List[str]:
    """
    Normalize OCS 5.0 ${images} input into a clean list of image URLs / data URIs.
    Safely ignores empty values or unexpanded placeholders like '${images}' / 'undefined'.
    """
    if not images_raw:
        return []

    raw_list: List[Any] = []
    if isinstance(images_raw, list):
        raw_list = images_raw
    elif isinstance(images_raw, str):
        s = images_raw.strip()
        if not s or s in ("${images}", "undefined", "null", "None", "[]"):
            return []
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    raw_list = parsed
            except json.JSONDecodeError:
                raw_list = [s]
        else:
            raw_list = [s]

    result: List[str] = []
    for item in raw_list:
        val = ""
        if isinstance(item, dict):
            val = str(item.get("url") or item.get("base64") or item.get("src") or "").strip()
        elif isinstance(item, str):
            val = item.strip()
        if not val or val in ("${images}", "undefined", "null"):
            continue
        if val.startswith(("http://", "https://", "data:image/")):
            result.append(val)
        elif len(val) > 64 and re.fullmatch(r"[A-Za-z0-9+/=\s]+", val):
            compact = "".join(val.split())
            result.append(f"data:image/png;base64,{compact}")
    return result


def build_messages(
    question: str,
    qtype: str,
    parsed_options: List[ParsedOption],
    images: Optional[List[str]] = None,
) -> List[dict]:
    """Build system + user messages tailored to the question type (text or multimodal)."""
    norm_type = normalize_qtype(qtype)

    system_prompt = (
        "你是一个严谨、精准的课程学习答题助手。请严格按照要求仅输出 JSON，不要输出任何额外解释、分析或 Markdown 标记。"
    )

    lines = [f"题目：{question.strip()}"]
    if images:
        lines.append(f"（本题附带 {len(images)} 张图片，请结合图片内容作答）")

    if parsed_options and norm_type in ("single", "multiple", "unknown"):
        lines.append("选项：")
        for opt in parsed_options:
            lines.append(f"{opt.letter}. {opt.text}")

    if norm_type == "single":
        if parsed_options:
            lines.append('题型：单选题。请仅返回 JSON：{"choices": ["正确选项的单个大写字母"]}，例如 {"choices": ["B"]}。')
        else:
            lines.append('题型：单选题。请仅返回 JSON：{"answer": "直接答案文本"}。')
    elif norm_type == "multiple":
        if parsed_options:
            lines.append('题型：多选题。请仅返回 JSON：{"choices": ["字母1", "字母2"]}，按顺序列出所有正确选项字母，例如 {"choices": ["A", "C", "D"]}。')
        else:
            lines.append('题型：多选题。请仅返回 JSON：{"answers": ["答案1", "答案2"]}。')
    elif norm_type == "judgement":
        lines.append('题型：判断题。请仅返回 JSON：{"answer": "正确"} 或 {"answer": "错误"}。')
    elif norm_type == "completion":
        lines.append('题型：填空题。请仅返回 JSON：{"answers": ["第1空答案", "第2空答案"]}；如果只有一个空，数组只放1个元素。')
    else:
        if parsed_options:
            lines.append('请根据题目与选项作答。若为选择题请仅返回 JSON：{"choices": ["正确选项字母"]}；否则返回 {"answer": "简洁答案"}。')
        else:
            lines.append('请仅返回 JSON：{"answer": "简洁准确的最终答案"}。')

    text_content = "\n".join(lines)
    if images:
        user_content: Any = [{"type": "text", "text": text_content}]
        for img_url in images:
            user_content.append({"type": "image_url", "image_url": {"url": img_url}})
    else:
        user_content = text_content

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def strip_model_noise(text: str) -> str:
    """Remove <think> blocks and markdown code fences."""
    cleaned = THINK_BLOCK_RE.sub("", text or "").strip()
    fence = CODE_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    return cleaned


def _try_parse_json(text: str) -> Optional[dict]:
    """Try parsing a JSON object from raw or slightly wrapped model output."""
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _normalize_judgement(raw: str) -> str:
    s = raw.strip().lower()
    true_tokens = {"正确", "对", "true", "√", "✓", "t", "yes", "y", "是", "1"}
    false_tokens = {"错误", "错", "false", "×", "✗", "f", "no", "n", "否", "0"}
    if s in true_tokens:
        return "正确"
    if s in false_tokens:
        return "错误"
    if any(tok in s for tok in ("错误", "不正确", "不对", "false", "×")):
        return "错误"
    if any(tok in s for tok in ("正确", "对", "true", "√")):
        return "正确"
    return raw.strip()


def _map_choices_to_text(choices: List[str], parsed_options: List[ParsedOption]) -> Tuple[List[str], bool]:
    """Map letter choices (or exact option text) to canonical option texts."""
    by_letter = {opt.letter.upper(): opt.text for opt in parsed_options}
    mapped: List[str] = []
    seen = set()

    for item in choices:
        token = str(item).strip()
        if not token:
            continue
        upper = token.upper()
        # Exact single letter match (e.g., "A")
        if upper in by_letter:
            val = by_letter[upper]
        else:
            # Handle "A. xxx" prefix
            m = OPTION_PREFIX_RE.match(token)
            if m and (m.group(1) or m.group(2)).upper() in by_letter:
                val = by_letter[(m.group(1) or m.group(2)).upper()]
            else:
                val = token
        if val not in seen:
            seen.add(val)
            mapped.append(val)

    return mapped, bool(mapped)


def extract_final_answer(raw_response: str, qtype: str, parsed_options: List[ParsedOption]) -> str:
    """
    Convert raw LLM response into an OCS-compatible answer string:
    - single: exact option text (if options present) or plain text
    - multiple: exact option texts joined by '#'
    - judgement: '正确' or '错误'
    - completion: blanks joined by '#'
    """
    norm_type = normalize_qtype(qtype)
    cleaned = strip_model_noise(raw_response)
    data = _try_parse_json(cleaned)

    if data is not None:
        if norm_type == "judgement":
            val = data.get("answer")
            if isinstance(val, bool):
                return "正确" if val else "错误"
            if val is not None:
                return _normalize_judgement(str(val))

        if parsed_options and isinstance(data.get("choices"), list):
            mapped, ok = _map_choices_to_text(data["choices"], parsed_options)
            if ok:
                return mapped[0] if norm_type == "single" else "#".join(mapped)

        if isinstance(data.get("answers"), list):
            parts = [str(x).strip() for x in data["answers"] if str(x).strip()]
            if parts:
                if parsed_options and norm_type in ("single", "multiple"):
                    mapped, ok = _map_choices_to_text(parts, parsed_options)
                    if ok:
                        return mapped[0] if norm_type == "single" else "#".join(mapped)
                return "#".join(parts)

        if data.get("answer") is not None:
            ans = str(data["answer"]).strip()
            if parsed_options and norm_type in ("single", "multiple"):
                # Could be "A" or "A#C" or option text
                tokens = [t.strip() for t in re.split(r"[#,，、\s]+", ans) if t.strip()]
                if tokens and all(t.upper() in {o.letter for o in parsed_options} for t in tokens):
                    mapped, ok = _map_choices_to_text(tokens, parsed_options)
                    if ok:
                        return mapped[0] if norm_type == "single" else "#".join(mapped)
            return ans

    # Fallback when model returned plain text instead of JSON
    if norm_type == "judgement":
        return _normalize_judgement(cleaned)

    if parsed_options and norm_type in ("single", "multiple"):
        valid_letters = {opt.letter for opt in parsed_options}
        # Only treat as letter list if the ENTIRE response is purely letters + separators
        # (prevents corrupting English option text like "TCP/IP", "CPU", "DNA")
        letter_only = re.fullmatch(r"\s*([A-Ja-j](?:[\s#,，、;；]+[A-Ja-j])*)\s*", cleaned)
        if letter_only:
            tokens = re.findall(r"[A-Ja-j]", cleaned.upper())
            tokens = [t for t in tokens if t in valid_letters]
            if tokens:
                mapped, ok = _map_choices_to_text(tokens, parsed_options)
                if ok:
                    return mapped[0] if norm_type == "single" else "#".join(mapped)

    # Strip common conversational prefixes like "答案："
    cleaned = re.sub(r"^(?:正确)?答案\s*[:：]\s*", "", cleaned).strip()
    return cleaned
