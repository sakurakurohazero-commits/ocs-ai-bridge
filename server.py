# -*- coding: utf-8 -*-
"""
OCS AI Bridge - Secure, zero-dependency local AI answer relay for OCSJS 4.x / 5.0.

Features:
- Pure Python stdlib (no pip install needed, works cleanly on Python 3.9 ~ 3.15+)
- Multi-provider support (Alibaba DashScope / SiliconFlow / any OpenAI-compatible API)
- OCS 5.0 multimodal image support (${images}) with automatic vision-provider routing
- Per-provider 'disable_thinking' toggle (sends enable_thinking: false when supported)
- Real response.model verification & cumulative token usage tracking
- Automatic failover across enabled providers + retry on transient errors
- Thread-safe SQLite persistent cache
- Safe defaults: binds 127.0.0.1 only, optional constant-time access token check
"""

from __future__ import annotations

import datetime
import hmac
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

from answer_engine import (
    build_messages,
    extract_final_answer,
    normalize_images,
    normalize_qtype,
    parse_options,
)
from cache_store import SQLiteCache
from records_store import append_daily_record, cleanup_old_records


if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "config.json")


class DailyFileHandler(logging.Handler):
    """
    Windows-safe daily log handler writing directly to `<prefix>_YYYY-MM-DD.log`.
    Avoids rename-based rotation lock errors on Windows and rolls over at midnight.
    """

    def __init__(
        self,
        log_dir: str,
        prefix: str = "bridge",
        encoding: str = "utf-8",
        keep_days: int = 30,
    ):
        super().__init__()
        self.log_dir = log_dir
        self.prefix = prefix
        self.encoding = encoding
        self.keep_days = max(0, int(keep_days))
        self._current_date: Optional[str] = None
        self._stream = None
        os.makedirs(self.log_dir, exist_ok=True)

    def _log_path_for(self, date_str: str) -> str:
        return os.path.join(self.log_dir, f"{self.prefix}_{date_str}.log")

    def _cleanup_old_logs(self, today: datetime.date) -> int:
        if self.keep_days <= 0:
            return 0
        cutoff = today - datetime.timedelta(days=self.keep_days)
        pat = re.compile(rf"^{re.escape(self.prefix)}_(\d{{4}}-\d{{2}}-\d{{2}})\.log$")
        removed = 0
        try:
            for name in os.listdir(self.log_dir):
                m = pat.match(name)
                if not m:
                    continue
                try:
                    file_date = datetime.date.fromisoformat(m.group(1))
                except ValueError:
                    continue
                if file_date < cutoff:
                    try:
                        os.remove(os.path.join(self.log_dir, name))
                        removed += 1
                    except OSError:
                        pass
        except OSError:
            pass
        return removed

    def set_keep_days(self, keep_days: int) -> int:
        self.acquire()
        try:
            self.keep_days = max(0, int(keep_days or 0))
            return self._cleanup_old_logs(datetime.date.today())
        finally:
            self.release()

    def _ensure_stream(self) -> None:
        today = datetime.date.today()
        date_str = today.strftime("%Y-%m-%d")
        if self._stream is not None and self._current_date == date_str:
            return
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        os.makedirs(self.log_dir, exist_ok=True)
        self._stream = open(self._log_path_for(date_str), "a", encoding=self.encoding)
        self._current_date = date_str
        self._cleanup_old_logs(today)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self.acquire()
            try:
                self._ensure_stream()
                if self._stream is not None:
                    self._stream.write(msg + "\n")
                    self._stream.flush()
            finally:
                self.release()
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        self.acquire()
        try:
            if self._stream is not None:
                try:
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
        finally:
            self.release()
        super().close()


def migrate_legacy_bridge_log(log_dir: str, prefix: str = "bridge") -> List[str]:
    """
    Split a legacy monolithic `bridge.log` into daily `<prefix>_YYYY-MM-DD.log` files
    and remove the old file once split succeeds. Uses atomic rename first so it never
    duplicates lines if another process still holds a handle on `bridge.log`.
    """
    legacy_path = os.path.join(log_dir, f"{prefix}.log")
    if not os.path.isfile(legacy_path):
        return []

    staging_path = os.path.join(log_dir, f"{prefix}.log.migrating")
    try:
        os.replace(legacy_path, staging_path)
    except OSError:
        return []

    date_re = re.compile(r"^(\d{4}-\d{2}-\d{2})\s+\d{2}:\d{2}:\d{2}\b")
    fallback_date = datetime.datetime.fromtimestamp(os.path.getmtime(staging_path)).strftime("%Y-%m-%d")
    buckets: Dict[str, List[str]] = {}
    current_date = fallback_date

    with open(staging_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = date_re.match(line)
            if m:
                current_date = m.group(1)
            buckets.setdefault(current_date, []).append(line)

    created_files: List[str] = []
    for date_str, lines in sorted(buckets.items()):
        target = os.path.join(log_dir, f"{prefix}_{date_str}.log")
        with open(target, "a", encoding="utf-8") as out:
            out.writelines(lines)
        created_files.append(target)

    try:
        os.remove(staging_path)
    except OSError:
        pass
    return created_files


def setup_logging(log_level: str = "INFO", keep_days: int = 30) -> logging.Logger:
    log_dir = os.path.join(BASE_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    try:
        migrate_legacy_bridge_log(log_dir)
    except Exception:
        pass

    logger = logging.getLogger("ocs_ai_bridge")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        fh = DailyFileHandler(log_dir, prefix="bridge", encoding="utf-8", keep_days=keep_days)
        fh.setFormatter(fmt)
        logger.addHandler(ch)
        logger.addHandler(fh)
    return logger


def mask_key(key: str) -> str:
    if not key or len(key) < 10:
        return "***"
    return f"{key[:5]}...{key[-4:]}"


def is_placeholder_key(key: str) -> bool:
    k = (key or "").strip()
    if not k:
        return True
    markers = ("替换", "YOUR_", "your-", "xxx", "changeme", "填入")
    return any(m in k for m in markers)


def fetch_available_models(base_url: str, api_key: str, timeout: float = 15.0) -> List[str]:
    """
    Fetch available model IDs from any OpenAI-compatible GET {base_url}/models endpoint.
    Works with Alibaba DashScope, SiliconFlow, and standard OpenAI relays.
    """
    clean_base = (base_url or "").strip().rstrip("/")
    clean_key = (api_key or "").strip()
    if not clean_base:
        raise ValueError("请先填写接口地址 (Base URL)")
    if is_placeholder_key(clean_key):
        raise ValueError("请先填写有效的 API Key")

    url = f"{clean_base}/models"
    req = urllib.request.Request(
        url=url,
        method="GET",
        headers={
            "Authorization": f"Bearer {clean_key}",
            "Accept": "application/json",
            "User-Agent": "OCS-AI-Bridge/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code}: {err_body or e.reason}") from e

    parsed = json.loads(raw)
    items = parsed.get("data") if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        raise RuntimeError(f"接口返回格式异常：{raw[:200]}")

    models: List[str] = []
    seen = set()
    for item in items:
        mid = ""
        if isinstance(item, dict):
            mid = str(item.get("id") or item.get("model") or item.get("name") or "").strip()
        elif isinstance(item, str):
            mid = item.strip()
        if mid and mid not in seen:
            seen.add(mid)
            models.append(mid)

    models.sort(key=lambda s: s.lower())
    return models


def load_config(config_path: str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"未找到配置文件: {config_path}\n请先复制 config.example.json 为 config.json 并填入你的 API Key。"
        )
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


class BridgeService:
    """Core service coordinating cache, multimodal routing, token accounting, and provider failover."""

    def __init__(self, config: Dict[str, Any], logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.started_at = time.time()

        self._stats_lock = threading.Lock()
        self._inflight_lock = threading.Lock()
        self._inflight: Dict[str, Dict[str, Any]] = {}
        self._param_caps_lock = threading.Lock()
        self._no_temp_models: set = set()
        self._no_thinking_models: set = set()
        self.session_stats: Dict[str, int] = {
            "requests": 0,
            "cache_hits": 0,
            "image_requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

        server_cfg = config.get("server", {})
        self.host = str(server_cfg.get("host", "127.0.0.1"))
        self.port = int(server_cfg.get("port", 5000))
        self.access_token = str(server_cfg.get("access_token", "") or "").strip()

        req_cfg = config.get("request", {})
        self.timeout = float(req_cfg.get("timeout_seconds", 25))
        self.max_retries = int(req_cfg.get("max_retries", 1))
        self.temperature = float(req_cfg.get("temperature", 0.1))
        self.max_tokens = int(req_cfg.get("max_tokens", 512))

        cache_cfg = config.get("cache", {})
        self.cache_enabled = bool(cache_cfg.get("enabled", True))
        db_rel = str(cache_cfg.get("db_path", "data/cache.db"))
        db_path = db_rel if os.path.isabs(db_rel) else os.path.join(BASE_DIR, db_rel)
        rec_rel = str(cache_cfg.get("records_dir", "records"))
        self.records_dir = rec_rel if os.path.isabs(rec_rel) else os.path.join(BASE_DIR, rec_rel)
        self.records_keep_days = max(0, int(cache_cfg.get("records_keep_days", 0) or 0))
        ttl = int(cache_cfg.get("ttl_seconds", 2592000))
        self.store = SQLiteCache(db_path=db_path, ttl_seconds=ttl)
        self.cache: Optional[SQLiteCache] = self.store if self.cache_enabled else None
        try:
            self.store.purge_expired()
            if self.records_keep_days > 0:
                cleanup_old_records(self.records_dir, self.records_keep_days)
        except Exception:
            pass
        # One-time backfill from existing bridge.log if usage_logs is empty
        try:
            self.store.import_from_log_if_empty(os.path.join(BASE_DIR, "logs", "bridge.log"))
        except Exception:
            pass

        self.providers: List[Dict[str, Any]] = []
        for p in config.get("providers", []):
            if not p.get("enabled", True):
                continue
            api_key = str(p.get("api_key", "")).strip()
            if is_placeholder_key(api_key):
                self.logger.warning(
                    "跳过未配置 API Key 的线路: %s (%s)",
                    p.get("name", "unknown"),
                    p.get("label", ""),
                )
                continue
            raw_temp = p.get("temperature", None)
            prov_temp: Any = None
            if isinstance(raw_temp, str):
                rt = raw_temp.strip().lower()
                if rt in ("auto", "none", "default"):
                    prov_temp = "auto"
                elif rt:
                    try:
                        prov_temp = float(rt)
                    except ValueError:
                        prov_temp = None
            elif isinstance(raw_temp, (int, float)):
                prov_temp = float(raw_temp)

            self.providers.append(
                {
                    "name": str(p.get("name", "unnamed")).strip(),
                    "label": str(p.get("label", p.get("name", "unnamed"))).strip(),
                    "base_url": str(p.get("base_url", "")).rstrip("/"),
                    "api_key": api_key,
                    "model": str(p.get("model", "")).strip(),
                    "supports_vision": bool(p.get("supports_vision", False)),
                    "enable_thinking": bool(p.get("enable_thinking", False)),
                    "temperature": prov_temp,
                    "extra_body": p.get("extra_body") if isinstance(p.get("extra_body"), dict) else {},
                }
            )

    def get_session_stats(self) -> Dict[str, int]:
        with self._stats_lock:
            return dict(self.session_stats)

    def verify_token(self, header_token: Optional[str], query_token: Optional[str]) -> bool:
        if not self.access_token:
            return True
        provided = (header_token or query_token or "").strip()
        if not provided:
            return False
        return hmac.compare_digest(provided, self.access_token)

    def _call_openai_compat(
        self, provider: Dict[str, Any], messages: List[dict]
    ) -> Tuple[str, str, Dict[str, int]]:
        url = f"{provider['base_url']}/chat/completions"
        thinking_on = bool(provider.get("enable_thinking", False))
        effective_max_tokens = max(self.max_tokens, 2048) if thinking_on else self.max_tokens

        prov_temp = provider.get("temperature", None)
        if prov_temp == "auto":
            include_temp_param = False
            effective_temp: Optional[float] = None
        elif isinstance(prov_temp, (int, float)):
            include_temp_param = True
            effective_temp = float(prov_temp)
        else:
            include_temp_param = True
            effective_temp = self.temperature

        model_key = (provider["base_url"], provider["model"])
        with self._param_caps_lock:
            if model_key in self._no_temp_models:
                include_temp_param = False
            include_thinking_param = model_key not in self._no_thinking_models

        def build_payload(include_thinking_param: bool, with_temp: bool) -> Dict[str, Any]:
            p: Dict[str, Any] = {
                "model": provider["model"],
                "messages": messages,
                "max_tokens": effective_max_tokens,
                "stream": False,
            }
            if with_temp and effective_temp is not None:
                p["temperature"] = effective_temp
            if include_thinking_param:
                p["enable_thinking"] = thinking_on
            if provider["extra_body"]:
                p.update(provider["extra_body"])
            return p

        last_err: Optional[Exception] = None
        attempts = max(1, self.max_retries + 1)
        attempt = 0
        while attempt < attempts:
            attempt += 1
            body = json.dumps(
                build_payload(include_thinking_param, include_temp_param),
                ensure_ascii=False,
            ).encode("utf-8")
            req = urllib.request.Request(
                url=url,
                data=body,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {provider['api_key']}",
                    "User-Agent": "OCS-AI-Bridge/1.0",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw)
                choices = parsed.get("choices") or []
                if not choices:
                    raise RuntimeError(f"响应缺少 choices: {raw[:200]}")
                content = choices[0].get("message", {}).get("content", "")
                if not content or not str(content).strip():
                    raise RuntimeError("模型返回内容为空")

                returned_model = str(parsed.get("model") or provider["model"]).strip()
                raw_usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
                usage = {
                    "prompt_tokens": int(raw_usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(raw_usage.get("completion_tokens") or 0),
                    "total_tokens": int(raw_usage.get("total_tokens") or 0),
                }
                if usage["total_tokens"] == 0 and (usage["prompt_tokens"] or usage["completion_tokens"]):
                    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]

                return str(content).strip(), returned_model, usage
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                # Auto-fallback if a third-party relay rejects 'enable_thinking'
                if e.code == 400 and include_thinking_param and "enable_thinking" in err_body.lower():
                    with self._param_caps_lock:
                        self._no_thinking_models.add(model_key)
                    self.logger.info(
                        "[%s/%s] 模型不支持 enable_thinking，已自动省略并记住该模型",
                        provider["name"],
                        provider["model"],
                    )
                    include_thinking_param = False
                    attempt -= 1
                    continue
                # Auto-fallback if a model (e.g., kimi-k3, o1/o3) rejects custom 'temperature'
                if e.code == 400 and include_temp_param and "temperature" in err_body.lower():
                    with self._param_caps_lock:
                        self._no_temp_models.add(model_key)
                    self.logger.info(
                        "[%s/%s] 模型不支持自定义 temperature，已自动省略并记住该模型（后续请求将直接跳过）",
                        provider["name"],
                        provider["model"],
                    )
                    include_temp_param = False
                    attempt -= 1
                    continue
                last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
                if e.code in (400, 401, 403, 404):
                    break
            except Exception as e:
                last_err = e

            if attempt < attempts:
                time.sleep(0.8 * attempt)

        raise last_err or RuntimeError("未知请求错误")

    def answer_question(
        self,
        question: str,
        qtype: str = "",
        options: str = "",
        images: Any = None,
        preferred_provider: str = "",
        bypass_cache: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.time()
        question = (question or "").strip()
        options = (options or "").strip()
        norm_type = normalize_qtype(qtype)
        norm_images = normalize_images(images)

        if not question and not norm_images:
            return {"code": 0, "msg": "未提供题目内容 (title)"}

        with self._stats_lock:
            self.session_stats["requests"] += 1
            if norm_images:
                self.session_stats["image_requests"] += 1

        # 1. Cache lookup
        if self.cache and not bypass_cache:
            hit = self.cache.get(question, norm_type, options, norm_images)
            if hit:
                with self._stats_lock:
                    self.session_stats["cache_hits"] += 1
                elapsed = time.time() - t0
                try:
                    self.store.record_usage(
                        provider=hit["provider"],
                        model=hit["model"],
                        qtype=norm_type,
                        cached=True,
                        used_vision=bool(norm_images),
                        latency_ms=int(elapsed * 1000),
                    )
                except Exception:
                    pass
                self.logger.info(
                    "[缓存命中] (%s%s) %s -> %s (%.2fs | 0 Token)",
                    norm_type,
                    f"+{len(norm_images)}图" if norm_images else "",
                    question[:40],
                    hit["answer"][:50],
                    elapsed,
                )
                return {
                    "code": 1,
                    "question": question,
                    "answer": hit["answer"],
                    "provider": hit["provider"],
                    "model": hit["model"],
                    "cached": True,
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }

        # 1.5 In-flight deduplication for concurrent identical requests (prevents double billing & overwrite)
        inflight_key: Optional[str] = None
        my_inflight: Optional[Dict[str, Any]] = None
        if not bypass_cache and not preferred_provider:
            inflight_key = SQLiteCache.make_key(question, norm_type, options, norm_images)
            existing_inflight: Optional[Dict[str, Any]] = None
            with self._inflight_lock:
                existing_inflight = self._inflight.get(inflight_key)
                if existing_inflight is None:
                    # Double-check cache inside lock in case a peer just finished and wrote to cache
                    if self.cache:
                        hit2 = self.cache.get(question, norm_type, options, norm_images)
                        if hit2:
                            with self._stats_lock:
                                self.session_stats["cache_hits"] += 1
                            elapsed = time.time() - t0
                            self.logger.info(
                                "[缓存命中] (%s%s) %s -> %s (%.2fs | 0 Token)",
                                norm_type,
                                f"+{len(norm_images)}图" if norm_images else "",
                                question[:40],
                                hit2["answer"][:50],
                                elapsed,
                            )
                            return {
                                "code": 1,
                                "question": question,
                                "answer": hit2["answer"],
                                "provider": hit2["provider"],
                                "model": hit2["model"],
                                "cached": True,
                                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                            }
                    my_inflight = {"event": threading.Event(), "result": None}
                    self._inflight[inflight_key] = my_inflight

            if existing_inflight is not None:
                existing_inflight["event"].wait()
                shared = existing_inflight.get("result")
                if isinstance(shared, dict) and shared.get("code") == 1:
                    with self._stats_lock:
                        self.session_stats["cache_hits"] += 1
                    elapsed = time.time() - t0
                    self.logger.info(
                        "[并发合并] (%s) %s -> %s (%.2fs | 共享同题结果，0 Token)",
                        norm_type,
                        question[:40],
                        str(shared.get("answer", ""))[:50],
                        elapsed,
                    )
                    return {
                        "code": 1,
                        "question": question,
                        "answer": shared["answer"],
                        "provider": shared.get("provider", ""),
                        "model": shared.get("model", ""),
                        "cached": True,
                        "coalesced": True,
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    }
                if isinstance(shared, dict):
                    return dict(shared)

        result_payload: Dict[str, Any] = {"code": 0, "msg": "未知错误"}
        try:
            # 2. Select provider order (with automatic vision routing when images exist)
            candidates = list(self.providers)
            if preferred_provider:
                preferred = [p for p in candidates if p["name"] == preferred_provider]
                if not preferred:
                    result_payload = {"code": 0, "msg": f"未找到已启用的线路: {preferred_provider}"}
                    return result_payload
                candidates = preferred
            elif norm_images:
                vision_providers = [p for p in candidates if p.get("supports_vision")]
                text_providers = [p for p in candidates if not p.get("supports_vision")]
                if vision_providers:
                    candidates = vision_providers + text_providers
                else:
                    self.logger.warning(
                        "检测到带图题目（%d张图），但当前未勾选任何“支持图片/多模态”线路，将降级为纯文本作答。",
                        len(norm_images),
                    )

            if not candidates:
                result_payload = {"code": 0, "msg": "没有可用的 API 线路，请检查 config.json 中的 api_key 配置"}
                return result_payload

            parsed_options = parse_options(options)

            errors: List[str] = []
            for provider in candidates:
                use_images = norm_images if provider.get("supports_vision") else []
                messages = build_messages(question, norm_type, parsed_options, images=use_images)
                try:
                    raw_reply, returned_model, usage = self._call_openai_compat(provider, messages)
                    final_answer = extract_final_answer(raw_reply, norm_type, parsed_options)
                    if not final_answer:
                        raise RuntimeError("解析后答案为空")

                    with self._stats_lock:
                        self.session_stats["prompt_tokens"] += usage["prompt_tokens"]
                        self.session_stats["completion_tokens"] += usage["completion_tokens"]
                        self.session_stats["total_tokens"] += usage["total_tokens"]

                    if self.cache:
                        self.cache.set(
                            question=question,
                            answer=final_answer,
                            qtype=norm_type,
                            options=options,
                            provider=provider["name"],
                            model=returned_model,
                            images=norm_images,
                        )

                    try:
                        append_daily_record(
                            records_dir=self.records_dir,
                            question=question,
                            qtype=norm_type,
                            options=options,
                            answer=final_answer,
                            provider=provider["name"],
                            model=returned_model or provider["model"],
                            keep_days=self.records_keep_days,
                        )
                    except Exception:
                        pass

                    elapsed = time.time() - t0
                    try:
                        self.store.record_usage(
                            provider=provider["name"],
                            model=returned_model or provider["model"],
                            qtype=norm_type,
                            cached=False,
                            used_vision=bool(use_images),
                            prompt_tokens=usage["prompt_tokens"],
                            completion_tokens=usage["completion_tokens"],
                            total_tokens=usage["total_tokens"],
                            latency_ms=int(elapsed * 1000),
                        )
                    except Exception:
                        pass
                    model_note = provider["model"]
                    if returned_model and returned_model != provider["model"]:
                        model_note = f"{provider['model']} -> 实际:{returned_model}"

                    img_tag = f"+{len(use_images)}图" if use_images else ("(降级纯文)" if norm_images else "")
                    tok_str = f"{usage['total_tokens']} Token" if usage["total_tokens"] > 0 else "Token未知"
                    self.logger.info(
                        "[%s/%s] (%s%s) %s -> %s (%.2fs | %s)",
                        provider["name"],
                        model_note,
                        norm_type,
                        img_tag,
                        question[:38],
                        final_answer[:60],
                        elapsed,
                        tok_str,
                    )
                    result_payload = {
                        "code": 1,
                        "question": question,
                        "answer": final_answer,
                        "provider": provider["name"],
                        "model": provider["model"],
                        "returned_model": returned_model,
                        "used_vision": bool(use_images),
                        "usage": usage,
                        "cached": False,
                    }
                    return result_payload
                except Exception as e:
                    err_msg = f"{provider['name']}: {e}"
                    errors.append(err_msg)
                    self.logger.warning("线路调用失败，尝试切换下一条 -> %s", err_msg)

            result_payload = {"code": 0, "msg": "所有线路均调用失败: " + " | ".join(errors)}
            return result_payload
        finally:
            if my_inflight is not None and inflight_key is not None:
                my_inflight["result"] = result_payload
                with self._inflight_lock:
                    if self._inflight.get(inflight_key) is my_inflight:
                        del self._inflight[inflight_key]
                my_inflight["event"].set()


def create_handler_class(service: BridgeService):
    class BridgeHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Access-Token")
            self.end_headers()
            self.wfile.write(body)

        def _parse_url(self) -> Tuple[str, Dict[str, str]]:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
            flat_qs = {k: v[0] for k, v in qs.items() if v}
            return parsed.path.rstrip("/") or "/", flat_qs

        def _read_body_params(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            # Allow up to 12 MB for OCS 5.0 base64 image payloads
            if length > 12 * 1024 * 1024:
                raise ValueError("请求体过大")
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            ctype = (self.headers.get("Content-Type") or "").lower()
            if "application/json" in ctype:
                obj = json.loads(raw)
                return obj if isinstance(obj, dict) else {}
            if "application/x-www-form-urlencoded" in ctype:
                qs = urllib.parse.parse_qs(raw, keep_blank_values=True)
                return {k: v[0] for k, v in qs.items() if v}
            try:
                obj = json.loads(raw)
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                return {}

        def _check_auth(self, query: Dict[str, str]) -> bool:
            header_tok = self.headers.get("X-Access-Token")
            query_tok = query.get("token")
            if not service.verify_token(header_tok, query_tok):
                self._send_json({"code": 0, "msg": "无效的访问令牌 (X-Access-Token / token)"}, status=403)
                return False
            return True

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Access-Token")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path, query = self._parse_url()

            if path in ("/", "/api/health"):
                self._send_json(
                    {
                        "status": "ok",
                        "service": "OCS AI Bridge",
                        "active_providers": [
                            {
                                "name": p["name"],
                                "label": p["label"],
                                "model": p["model"],
                                "supports_vision": p["supports_vision"],
                                "enable_thinking": p["enable_thinking"],
                            }
                            for p in service.providers
                        ],
                        "cache_enabled": service.cache_enabled,
                    }
                )
                return

            if path == "/api/stats":
                if not self._check_auth(query):
                    return
                self._send_json(
                    {
                        "uptime_seconds": round(time.time() - service.started_at, 1),
                        "session": service.get_session_stats(),
                        "usage_totals": service.store.get_today_and_all_tokens(),
                        "providers": [
                            {
                                "name": p["name"],
                                "label": p["label"],
                                "model": p["model"],
                                "supports_vision": p["supports_vision"],
                                "enable_thinking": p["enable_thinking"],
                            }
                            for p in service.providers
                        ],
                        "cache": service.cache.stats() if service.cache else {"enabled": False},
                    }
                )
                return

            if path == "/api/usage":
                if not self._check_auth(query):
                    return
                rng = query.get("range", "30d")
                prov = query.get("provider", "")
                self._send_json(service.store.get_usage_summary(range_key=rng, provider_filter=prov))
                return

            if path == "/api/search":
                if not self._check_auth(query):
                    return
                result = service.answer_question(
                    question=query.get("title", ""),
                    qtype=query.get("type", ""),
                    options=query.get("options", ""),
                    images=query.get("images"),
                    preferred_provider=query.get("provider", ""),
                    bypass_cache=query.get("nocache", "").lower() in ("1", "true"),
                )
                self._send_json(result)
                return

            self._send_json({"code": 0, "msg": f"未知路径: {path}"}, status=404)

        def do_POST(self) -> None:
            path, query = self._parse_url()

            if path == "/api/cache/clear":
                if not self._check_auth(query):
                    return
                if not service.cache:
                    self._send_json({"code": 0, "msg": "缓存未启用"})
                    return
                deleted = service.cache.clear()
                self._send_json({"code": 1, "msg": f"已清空 {deleted} 条缓存"})
                return

            if path == "/api/search":
                if not self._check_auth(query):
                    return
                try:
                    data = self._read_body_params()
                except Exception as e:
                    self._send_json({"code": 0, "msg": f"请求体解析失败: {e}"}, status=400)
                    return

                result = service.answer_question(
                    question=str(data.get("title") or query.get("title") or ""),
                    qtype=str(data.get("type") or query.get("type") or ""),
                    options=str(data.get("options") or query.get("options") or ""),
                    images=data.get("images") if "images" in data else query.get("images"),
                    preferred_provider=str(data.get("provider") or query.get("provider") or ""),
                    bypass_cache=str(data.get("nocache") or query.get("nocache") or "").lower() in ("1", "true"),
                )
                self._send_json(result)
                return

            self._send_json({"code": 0, "msg": f"未知路径: {path}"}, status=404)

    return BridgeHTTPHandler


def run_server(config_path: str = DEFAULT_CONFIG_PATH) -> None:
    config = load_config(config_path)
    srv_cfg = config.get("server", {})
    logger = setup_logging(
        str(srv_cfg.get("log_level", "INFO")),
        keep_days=int(srv_cfg.get("log_keep_days", 30) or 0),
    )
    service = BridgeService(config, logger)

    if service.host == "0.0.0.0":
        logger.warning("当前监听 0.0.0.0，同局域网设备可访问！建议个人使用时保持 127.0.0.1。")

    logger.info("=" * 56)
    logger.info("OCS AI Bridge 已启动 -> http://%s:%d/api/search", service.host, service.port)
    logger.info("缓存状态: %s", "SQLite 持久化已开启" if service.cache_enabled else "已关闭")
    logger.info("访问令牌: %s", "已启用" if service.access_token else "未启用（仅限本机 127.0.0.1 使用）")
    if service.providers:
        logger.info("已加载线路（按优先顺序自动容灾切换）：")
        for idx, p in enumerate(service.providers, 1):
            flags = []
            if p["supports_vision"]:
                flags.append("支持图片")
            if p["enable_thinking"]:
                flags.append("深度思考")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            logger.info(
                "  %d. [%s] %s | 模型: %s%s | Key: %s",
                idx,
                p["name"],
                p["label"],
                p["model"],
                flag_str,
                mask_key(p["api_key"]),
            )
    else:
        logger.warning("当前尚未配置任何有效 API Key！请编辑 config.json 填入百炼或硅基流动的 Key 后重启。")
    logger.info("=" * 56)

    httpd = ThreadingHTTPServer((service.host, service.port), create_handler_class(service))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("收到退出信号，正在关闭服务...")
    finally:
        httpd.server_close()
        if service.store:
            service.store.close()


if __name__ == "__main__":
    cfg_arg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    run_server(cfg_arg)
