# -*- coding: utf-8 -*-
"""
Automated self-test suite for OCS AI Bridge.
Spins up a mock OpenAI-compatible upstream server and a real BridgeService HTTP server,
verifying:
1. Single choice exact-text mapping
2. Multiple choice with English acronyms (TCP/IP, CPU, DNA, HTML) - no letter corruption
3. <think>...</think> tag stripping + markdown code fence stripping
4. Judgement normalization
5. Multi-blank completion joining with '#'
6. Automatic failover from provider 1 (failing) to provider 2 (healthy)
7. SQLite cache persistence and hit behavior
8. Access token enforcement
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from server import BridgeService, create_handler_class


class MockUpstreamState:
    fail_first_provider = False
    call_count = 0


def make_mock_upstream_handler(provider_id: str):
    class MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            MockUpstreamState.call_count += 1
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_prompt = body["messages"][-1]["content"]

            if provider_id == "bailian" and MockUpstreamState.fail_first_provider:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"error": "upstream overloaded"}')
                return

            # Simulate realistic model outputs including <think> blocks and code fences
            if "多选题" in user_prompt and "TCP/IP" in user_prompt:
                reply = '<think>分析一下选项，A和C都是网络协议</think>\n```json\n{"choices": ["A", "C"]}\n```'
            elif "单选题" in user_prompt:
                reply = '{"choices": ["B"]}'
            elif "判断题" in user_prompt:
                reply = '{"answer": "true"}'
            elif "填空题" in user_prompt:
                reply = '{"answers": ["曹雪芹", "高鹗"]}'
            else:
                reply = '{"answer": "测试回答"}'

            resp_data = json.dumps(
                {"choices": [{"message": {"content": reply}}]},
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_data)))
            self.end_headers()
            self.wfile.write(resp_data)

    return MockOpenAIHandler


def http_json(url: str, payload=None, headers=None):
    headers = headers or {}
    data = None
    method = "GET"
    if payload is not None:
        method = "POST"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def run_tests() -> None:
    mock1 = ThreadingHTTPServer(("127.0.0.1", 0), make_mock_upstream_handler("bailian"))
    mock2 = ThreadingHTTPServer(("127.0.0.1", 0), make_mock_upstream_handler("siliconflow"))
    t1 = threading.Thread(target=mock1.serve_forever, daemon=True)
    t2 = threading.Thread(target=mock2.serve_forever, daemon=True)
    t1.start()
    t2.start()

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_cache.db")
        cfg = {
            "server": {"host": "127.0.0.1", "port": 0, "access_token": "secret123"},
            "cache": {
                "enabled": True,
                "db_path": db_path,
                "records_dir": os.path.join(tmpdir, "records"),
                "ttl_seconds": 3600,
            },
            "request": {"timeout_seconds": 5, "max_retries": 0, "temperature": 0.1, "max_tokens": 256},
            "providers": [
                {
                    "name": "bailian",
                    "label": "Mock Bailian",
                    "enabled": True,
                    "base_url": f"http://127.0.0.1:{mock1.server_port}/v1",
                    "api_key": "sk-real-looking-bailian-key",
                    "model": "deepseek-v3",
                },
                {
                    "name": "siliconflow",
                    "label": "Mock SiliconFlow",
                    "enabled": True,
                    "base_url": f"http://127.0.0.1:{mock2.server_port}/v1",
                    "api_key": "sk-real-looking-silicon-key",
                    "model": "deepseek-ai/DeepSeek-V3",
                },
            ],
        }
        logger = logging.getLogger("test_bridge")
        logger.setLevel(logging.CRITICAL)
        service = BridgeService(cfg, logger)
        bridge = ThreadingHTTPServer(("127.0.0.1", 0), create_handler_class(service))
        tb = threading.Thread(target=bridge.serve_forever, daemon=True)
        tb.start()

        base = f"http://127.0.0.1:{bridge.server_port}"
        auth = {"X-Access-Token": "secret123"}

        try:
            # 1. Health check (no auth needed)
            st, data = http_json(f"{base}/api/health")
            assert st == 200 and data["status"] == "ok", f"Health failed: {data}"
            assert len(data["active_providers"]) == 2

            # 2. Auth enforcement
            try:
                http_json(f"{base}/api/search", payload={"title": "test"})
                raise AssertionError("Expected 403 without token")
            except urllib.error.HTTPError as e:
                assert e.code == 403, f"Expected 403, got {e.code}"

            # 3. Multiple choice with English acronyms + <think> stripping
            st, res = http_json(
                f"{base}/api/search",
                payload={
                    "title": "以下哪些属于常见网络协议？",
                    "type": "multiple",
                    "options": "A. TCP/IP\nB. CPU\nC. HTTP\nD. DNA",
                },
                headers=auth,
            )
            assert res["code"] == 1 and res["answer"] == "TCP/IP#HTTP", f"Multiple failed: {res}"
            assert res["provider"] == "bailian" and res["cached"] is False

            # 4. Cache hit test (should not increment upstream call_count)
            before = MockUpstreamState.call_count
            st, res2 = http_json(
                f"{base}/api/search",
                payload={
                    "title": "以下哪些属于常见网络协议？",
                    "type": "multiple",
                    "options": "A. TCP/IP\nB. CPU\nC. HTTP\nD. DNA",
                },
                headers=auth,
            )
            assert res2["cached"] is True and res2["answer"] == "TCP/IP#HTTP"
            assert MockUpstreamState.call_count == before, "Cache hit should not call upstream"

            # 5. Single choice exact text
            st, res3 = http_json(
                f"{base}/api/search",
                payload={
                    "title": "中国的首都是？",
                    "type": "single",
                    "options": "A. 上海\nB. 北京\nC. 广州",
                },
                headers=auth,
            )
            assert res3["answer"] == "北京", f"Single failed: {res3}"

            # 6. Judgement normalization
            st, res4 = http_json(
                f"{base}/api/search",
                payload={"title": "地球是圆的。", "type": "judgement"},
                headers=auth,
            )
            assert res4["answer"] == "正确", f"Judgement failed: {res4}"

            # 7. Multi-blank completion
            st, res5 = http_json(
                f"{base}/api/search",
                payload={"title": "《红楼梦》前八十回作者是___，后四十回续写者通常是___。", "type": "completion"},
                headers=auth,
            )
            assert res5["answer"] == "曹雪芹#高鹗", f"Completion failed: {res5}"

            # 8. Failover test: Bailian returns 503 -> automatically falls back to SiliconFlow
            MockUpstreamState.fail_first_provider = True
            st, res6 = http_json(
                f"{base}/api/search",
                payload={
                    "title": "故障切换测试题",
                    "type": "single",
                    "options": "A. 选项一\nB. 选项二",
                },
                headers=auth,
            )
            assert res6["code"] == 1 and res6["provider"] == "siliconflow" and res6["answer"] == "选项二", f"Failover failed: {res6}"

            # 9. Stats check
            st, stats = http_json(f"{base}/api/stats", headers=auth)
            assert stats["cache"]["entries"] == 5 and stats["cache"]["total_hits"] == 1, f"Stats failed: {stats}"

            # 10. Cache CRUD (list, update, delete)
            rows = service.cache.list_entries("首都")
            assert len(rows) == 1, f"Expected 1 cache row, got {len(rows)}"
            assert service.cache.update_answer(rows[0]["cache_key"], "北京市")
            hit = service.cache.get("中国的首都是？", "single", "A. 上海\nB. 北京\nC. 广州")
            assert hit and hit["answer"] == "北京市"
            assert service.cache.delete_entry(rows[0]["cache_key"])
            assert len(service.cache.list_entries("首都")) == 0

            # 11. Multimodal vision routing + disable_thinking + token accounting
            captured = []

            def make_v_handler(tag, ret_model):
                class VH(BaseHTTPRequestHandler):
                    def log_message(self, *a):
                        return

                    def do_POST(self):
                        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                        captured.append((tag, body))
                        resp = json.dumps({
                            "model": ret_model,
                            "choices": [{"message": {"content": '{"choices": ["B"]}'}}],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                        }).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(resp)))
                        self.end_headers()
                        self.wfile.write(resp)
                return VH

            m_text = ThreadingHTTPServer(("127.0.0.1", 0), make_v_handler("text_p", "deepseek-v4.1-flash-1214"))
            m_vis = ThreadingHTTPServer(("127.0.0.1", 0), make_v_handler("vision_p", "deepseek-vl-real"))
            threading.Thread(target=m_text.serve_forever, daemon=True).start()
            threading.Thread(target=m_vis.serve_forever, daemon=True).start()
            v_svc = BridgeService(
                {
                    "server": {"host": "127.0.0.1", "port": 0},
                    "cache": {
                        "enabled": True,
                        "db_path": os.path.join(tmpdir, "v_cache.db"),
                        "records_dir": os.path.join(tmpdir, "v_records"),
                        "ttl_seconds": 3600,
                    },
                    "request": {"timeout_seconds": 5, "max_retries": 0, "temperature": 0.1, "max_tokens": 256},
                    "providers": [
                        {
                            "name": "text_fast", "label": "Text Fast", "enabled": True,
                            "base_url": f"http://127.0.0.1:{m_text.server_port}/v1",
                            "api_key": "sk-valid-key-111111", "model": "deepseek-v4.1-flash-1214",
                            "supports_vision": False, "enable_thinking": False,
                        },
                        {
                            "name": "vision_m", "label": "Vision", "enabled": True,
                            "base_url": f"http://127.0.0.1:{m_vis.server_port}/v1",
                            "api_key": "sk-valid-key-222222", "model": "deepseek-vl",
                            "supports_vision": True, "enable_thinking": True,
                        },
                    ],
                },
                logger,
            )
            try:
                r1 = v_svc.answer_question("纯文本题", "single", "A. 甲\nB. 乙", images="${images}")
                assert r1["provider"] == "text_fast" and r1["usage"]["total_tokens"] == 120
                assert captured[-1][0] == "text_p" and captured[-1][1].get("enable_thinking") is False

                r2 = v_svc.answer_question("看图答题", "single", "A. 1\nB. 2", images=["data:image/png;base64,AAAA"])
                assert r2["provider"] == "vision_m" and r2["used_vision"] is True
                assert r2["returned_model"] == "deepseek-vl-real"
                assert isinstance(captured[-1][1]["messages"][-1]["content"], list)
                assert captured[-1][1]["messages"][-1]["content"][1]["type"] == "image_url"
                assert v_svc.get_session_stats()["total_tokens"] == 240
            finally:
                if v_svc.cache:
                    v_svc.cache.close()
                m_text.shutdown()
                m_text.server_close()
                m_vis.shutdown()
                m_vis.server_close()

            # 12. Per-provider temperature override, "auto" omit, and HTTP 400 temperature auto-fallback
            temp_captured = []

            class TempStrictHandler(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    return

                def do_POST(self):
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                    temp_captured.append(body)
                    if body.get("model") == "kimi-k3.1-pro" and "temperature" in body:
                        err = json.dumps({
                            "error": {
                                "message": "Parameter 'temperature'=0.1 is not supported for kimi-k3 model.",
                                "code": "invalid_parameter_error",
                            }
                        }).encode("utf-8")
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return
                    resp = json.dumps({
                        "model": body.get("model"),
                        "choices": [{"message": {"content": '{"choices": ["B"]}'}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)

            m_temp = ThreadingHTTPServer(("127.0.0.1", 0), TempStrictHandler)
            threading.Thread(target=m_temp.serve_forever, daemon=True).start()
            t_svc = BridgeService(
                {
                    "server": {"host": "127.0.0.1", "port": 0},
                    "cache": {
                        "enabled": False,
                        "db_path": os.path.join(tmpdir, "t_cache.db"),
                        "records_dir": os.path.join(tmpdir, "t_records"),
                        "ttl_seconds": 3600,
                    },
                    "request": {"timeout_seconds": 5, "max_retries": 0, "temperature": 0.1, "max_tokens": 256},
                    "providers": [
                        {
                            "name": "p_custom", "label": "Custom Temp", "enabled": True,
                            "base_url": f"http://127.0.0.1:{m_temp.server_port}/v1",
                            "api_key": "sk-valid-key-333333", "model": "qwen4-max",
                            "temperature": 0.7,
                        },
                        {
                            "name": "p_auto", "label": "Auto Temp", "enabled": True,
                            "base_url": f"http://127.0.0.1:{m_temp.server_port}/v1",
                            "api_key": "sk-valid-key-444444", "model": "glm-5.4",
                            "temperature": "auto",
                        },
                        {
                            "name": "p_kimi", "label": "Kimi Fallback", "enabled": True,
                            "base_url": f"http://127.0.0.1:{m_temp.server_port}/v1",
                            "api_key": "sk-valid-key-555555", "model": "kimi-k3.1-pro",
                        },
                    ],
                },
                logger,
            )
            try:
                rt1 = t_svc.answer_question("测温度1", "single", "A. X\nB. Y", preferred_provider="p_custom")
                assert rt1["code"] == 1 and temp_captured[-1].get("temperature") == 0.7

                rt2 = t_svc.answer_question("测温度2", "single", "A. X\nB. Y", preferred_provider="p_auto")
                assert rt2["code"] == 1 and "temperature" not in temp_captured[-1]

                rt3 = t_svc.answer_question("测温度3", "single", "A. X\nB. Y", preferred_provider="p_kimi")
                assert rt3["code"] == 1 and "temperature" not in temp_captured[-1]
                assert temp_captured[-2].get("temperature") == 0.1
            finally:
                if t_svc.store:
                    t_svc.store.close()
                m_temp.shutdown()
                m_temp.server_close()

            # Test 13: DailyFileHandler + legacy bridge.log daily splitting
            import datetime
            from server import DailyFileHandler, migrate_legacy_bridge_log

            log_test_dir = os.path.join(tmpdir, "daily_logs")
            os.makedirs(log_test_dir, exist_ok=True)
            legacy_log = os.path.join(log_test_dir, "bridge.log")
            with open(legacy_log, "w", encoding="utf-8") as f:
                f.write("2026-12-17 10:00:00 [INFO] day1 line1\n")
                f.write("continuation line\n")
                f.write("2026-12-30 22:00:00 [INFO] day2 line1\n")

            migrated = migrate_legacy_bridge_log(log_test_dir)
            assert not os.path.exists(legacy_log)
            assert len(migrated) == 2
            day1_text = open(os.path.join(log_test_dir, "bridge_2026-12-17.log"), encoding="utf-8").read()
            day2_text = open(os.path.join(log_test_dir, "bridge_2026-12-30.log"), encoding="utf-8").read()
            assert "day1 line1" in day1_text and "continuation line" in day1_text
            assert "day2 line1" in day2_text and "day1" not in day2_text

            dh = DailyFileHandler(log_test_dir, prefix="bridge", keep_days=30)
            dh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
            tlog = logging.getLogger("test_daily_handler")
            tlog.setLevel(logging.INFO)
            tlog.addHandler(dh)
            tlog.info("daily handler test entry")
            dh.close()
            tlog.removeHandler(dh)

            today_file = os.path.join(log_test_dir, f"bridge_{datetime.date.today().strftime('%Y-%m-%d')}.log")
            assert os.path.isfile(today_file)
            assert "daily handler test entry" in open(today_file, encoding="utf-8").read()

            # Test 14: Daily Markdown question records (human & AI readable)
            today_md = os.path.join(tmpdir, "records", f"questions_{datetime.date.today().strftime('%Y-%m-%d')}.md")
            assert os.path.isfile(today_md), f"Expected daily record file: {today_md}"
            md_content = open(today_md, encoding="utf-8").read()
            assert "以下哪些属于常见网络协议？" in md_content
            assert "**A.** TCP/IP" in md_content and "**C.** HTTP" in md_content
            assert "`TCP/IP#HTTP`" in md_content

            # Test 15: Retention & cleanup policies (cache TTL, daily logs, daily records)
            import time
            from cache_store import SQLiteCache
            from records_store import cleanup_old_records

            ret_dir = os.path.join(tmpdir, "retention_test")
            os.makedirs(ret_dir, exist_ok=True)

            # 15a: SQLiteCache purge_expired + ttl=0 never expires
            rc = SQLiteCache(os.path.join(ret_dir, "ret.db"), ttl_seconds=86400)
            try:
                rc.set("old_q", "A", "single", "A. 1\nB. 2", "p", "m")
                rc.set("new_q", "B", "single", "A. 1\nB. 2", "p", "m")
                rc._conn.execute("UPDATE qa_cache SET created_at = ? WHERE question = 'old_q'", (time.time() - 100000,))
                rc._conn.commit()
                assert rc.purge_expired() == 1
                assert rc.get("old_q", "single", "A. 1\nB. 2") is None
                assert rc.get("new_q", "single", "A. 1\nB. 2") is not None
                rc.ttl_seconds = 0
                rc._conn.execute("UPDATE qa_cache SET created_at = ? WHERE question = 'new_q'", (time.time() - 9999999,))
                rc._conn.commit()
                assert rc.purge_expired() == 0
                assert rc.get("new_q", "single", "A. 1\nB. 2") is not None
            finally:
                rc.close()

            # 15b: DailyFileHandler.set_keep_days
            old_day = (datetime.date.today() - datetime.timedelta(days=10)).strftime("%Y-%m-%d")
            recent_day = (datetime.date.today() - datetime.timedelta(days=2)).strftime("%Y-%m-%d")
            old_log = os.path.join(ret_dir, f"bridge_{old_day}.log")
            recent_log = os.path.join(ret_dir, f"bridge_{recent_day}.log")
            open(old_log, "w", encoding="utf-8").write("old\n")
            open(recent_log, "w", encoding="utf-8").write("recent\n")
            dh2 = DailyFileHandler(ret_dir, prefix="bridge", keep_days=0)
            assert dh2.set_keep_days(3) == 1
            assert not os.path.exists(old_log) and os.path.exists(recent_log)
            dh2.close()

            # 15c: cleanup_old_records
            old_rec = os.path.join(ret_dir, f"questions_{old_day}.md")
            recent_rec = os.path.join(ret_dir, f"questions_{recent_day}.md")
            open(old_rec, "w", encoding="utf-8").write("# old\n")
            open(recent_rec, "w", encoding="utf-8").write("# recent\n")
            assert cleanup_old_records(ret_dir, 0) == 0 and os.path.exists(old_rec)
            assert cleanup_old_records(ret_dir, 7) == 1
            assert not os.path.exists(old_rec) and os.path.exists(recent_rec)

            # Test 16: Chaoxing split-line options ("A.\nText\nB.\nText") & exact answer mapping
            from answer_engine import parse_options, extract_final_answer

            cx_opts = parse_options("A.\n创业是一种技能\nB.\n创业是一种活动\nC.\n创业是一种态度\nD.\n创业是一种精神")
            assert [(o.letter, o.text) for o in cx_opts] == [
                ("A", "创业是一种技能"),
                ("B", "创业是一种活动"),
                ("C", "创业是一种态度"),
                ("D", "创业是一种精神"),
            ], f"Unexpected split-line parse: {cx_opts}"
            cx_ans = extract_final_answer('{"choices": ["B", "C", "D"]}', "multiple", cx_opts)
            assert cx_ans == "创业是一种活动#创业是一种态度#创业是一种精神", f"Unexpected answer: {cx_ans}"

            cx_judge = parse_options("A.\n错\nB.\n对")
            assert [(o.letter, o.text) for o in cx_judge] == [("A", "错"), ("B", "对")]

            # Edge cases from real Chaoxing questions: English "A "/"I " starts & "A、B、C三项"
            en_opts = parse_options("A new apartment.\nA film ticket.\nI have worked here.")
            assert [(o.letter, o.text) for o in en_opts] == [
                ("A", "A new apartment."),
                ("B", "A film ticket."),
                ("C", "I have worked here."),
            ]
            cn_opts = parse_options("图表\n文字\n数字\nA、B、C三项")
            assert [(o.letter, o.text) for o in cn_opts] == [
                ("A", "图表"),
                ("B", "文字"),
                ("C", "数字"),
                ("D", "A、B、C三项"),
            ]

            # Test 17: Concurrent identical requests deduplication (in-flight coalescing)
            slow_calls = {"count": 0}

            class SlowMockHandler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(length)
                    slow_calls["count"] += 1
                    time.sleep(0.25)
                    resp = {
                        "id": "slow-1",
                        "model": "slow-model",
                        "choices": [{"message": {"content": '{"choices": ["B"]}'}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    }
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            slow_srv = ThreadingHTTPServer(("127.0.0.1", 0), SlowMockHandler)
            slow_port = slow_srv.server_address[1]
            threading.Thread(target=slow_srv.serve_forever, daemon=True).start()
            try:
                dedup_cfg = {
                    "server": {"host": "127.0.0.1", "port": 0, "access_token": ""},
                    "request": {"timeout_seconds": 5, "max_retries": 0, "temperature": 0.1, "max_tokens": 64},
                    "cache": {
                        "enabled": True,
                        "db_path": os.path.join(tmpdir, "dedup.db"),
                        "records_dir": os.path.join(tmpdir, "dedup_records"),
                        "ttl_seconds": 3600,
                    },
                    "providers": [
                        {
                            "name": "slow-p",
                            "label": "Slow",
                            "enabled": True,
                            "base_url": f"http://127.0.0.1:{slow_port}/v1",
                            "api_key": "sk-slow-1234567890",
                            "model": "slow-model",
                        }
                    ],
                }
                dedup_svc = BridgeService(dedup_cfg, logger)
                results = []

                def worker():
                    results.append(
                        dedup_svc.answer_question("并发去重测试题", "single", "A. 错\nB. 对")
                    )

                t1 = threading.Thread(target=worker)
                t2 = threading.Thread(target=worker)
                t1.start()
                time.sleep(0.03)
                t2.start()
                t1.join()
                t2.join()
                assert len(results) == 2
                assert all(r.get("code") == 1 and r.get("answer") == "对" for r in results), results
                assert slow_calls["count"] == 1, f"Expected 1 upstream call, got {slow_calls['count']}"
                assert any(r.get("coalesced") for r in results), results
                dedup_svc.store.close()
            finally:
                slow_srv.shutdown()
                slow_srv.server_close()

            # Test 18: Remember models rejecting 'temperature' (no second 400 round-trip)
            temp_calls = {"total": 0, "with_temp": 0}

            class NoTempMockHandler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    temp_calls["total"] += 1
                    if "temperature" in payload:
                        temp_calls["with_temp"] += 1
                        err = b'{"error": {"message": "temperature is not supported for this model"}}'
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return
                    resp = {
                        "id": "notemp-1",
                        "model": "kimi-k3.1-pro",
                        "choices": [{"message": {"content": '{"choices": ["A"]}'}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    }
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            notemp_srv = ThreadingHTTPServer(("127.0.0.1", 0), NoTempMockHandler)
            notemp_port = notemp_srv.server_address[1]
            threading.Thread(target=notemp_srv.serve_forever, daemon=True).start()
            try:
                notemp_cfg = {
                    "server": {"host": "127.0.0.1", "port": 0, "access_token": ""},
                    "request": {"timeout_seconds": 5, "max_retries": 0, "temperature": 0.1, "max_tokens": 64},
                    "cache": {
                        "enabled": False,
                        "db_path": os.path.join(tmpdir, "notemp.db"),
                        "records_dir": os.path.join(tmpdir, "notemp_records"),
                        "ttl_seconds": 3600,
                    },
                    "providers": [
                        {
                            "name": "kimi-p",
                            "label": "Kimi",
                            "enabled": True,
                            "base_url": f"http://127.0.0.1:{notemp_port}/v1",
                            "api_key": "sk-kimi-1234567890",
                            "model": "kimi-k3.1-pro",
                        }
                    ],
                }
                notemp_svc = BridgeService(notemp_cfg, logger)
                r1 = notemp_svc.answer_question("第一题", "single", "A. 正确\nB. 错误")
                r2 = notemp_svc.answer_question("第二题", "single", "A. 正确\nB. 错误")
                assert r1.get("code") == 1 and r2.get("code") == 1
                # First question: 1x 400 (with temperature) + 1x 200 (without temperature) = 2 calls
                # Second question: 1x 200 directly (temperature skipped) = 1 call -> total 3 calls, with_temp == 1
                assert temp_calls["with_temp"] == 1, f"Expected temperature sent only once, got {temp_calls}"
                assert temp_calls["total"] == 3, f"Expected 3 total HTTP calls, got {temp_calls}"
                notemp_svc.store.close()
            finally:
                notemp_srv.shutdown()
                notemp_srv.server_close()

            print("ALL 18 AUTOMATED TESTS PASSED!")
        finally:
            bridge.shutdown()
            bridge.server_close()
            if service.cache:
                service.cache.close()
            mock1.shutdown()
            mock1.server_close()
            mock2.shutdown()
            mock2.server_close()


if __name__ == "__main__":
    run_tests()
