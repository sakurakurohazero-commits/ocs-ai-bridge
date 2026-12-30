"""导出 AI 答题缓存为 Markdown 总结。

用法:
    python export_answers.py            # 导出今天新生成的答案
    python export_answers.py 3          # 导出最近 3 小时
输出: output/answers_YYYYMMDD_HHMM.md
"""
import os
import sqlite3
import sys
import time
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "data", "cache.db")
OUT_DIR = os.path.join(BASE, "output")


def main() -> None:
    if len(sys.argv) > 1:
        since = time.time() - float(sys.argv[1]) * 3600
        label = f"最近 {sys.argv[1]} 小时"
    else:
        since = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        label = "今天"

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = conn.execute(
        "SELECT question, qtype, options, answer, model, created_at FROM qa_cache "
        "WHERE created_at >= ? ORDER BY created_at",
        (since,),
    ).fetchall()
    cached_hits = conn.execute(
        "SELECT COUNT(*) FROM usage_logs WHERE created_at >= ? AND cached = 1", (since,)
    ).fetchone()[0]
    conn.close()

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"answers_{datetime.now():%Y%m%d_%H%M}.md")
    lines = [f"# AI 答题总结（{label}，共 {len(rows)} 题）", ""]
    if cached_hits:
        lines += [f"> 另有 {cached_hits} 次命中旧缓存，未列入本表。", ""]
    lines += ["| # | 题型 | 题目 | 答案 | 时间 |", "|---|---|---|---|---|"]
    for i, (q, t, _opts, a, _m, ts) in enumerate(rows, 1):
        q = " ".join(q.split()).replace("|", "\\|")
        a = a.replace("|", "\\|")
        lines.append(f"| {i} | {t} | {q} | **{a}** | {datetime.fromtimestamp(ts):%H:%M:%S} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(rows)} 题, 旧缓存命中 {cached_hits} 次 -> {path}")


if __name__ == "__main__":
    main()
