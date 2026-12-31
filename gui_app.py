# -*- coding: utf-8 -*-
"""
OCS AI Bridge - Native Windows Desktop GUI (Python stdlib tkinter).
Features:
- Unlimited custom API providers (Add / Edit / Delete / Enable / Reorder priority)
- Per-provider toggles: Supports Vision (OCS 5.0 images) & Disable Thinking (enable_thinking: false)
- Built-in presets (Alibaba DashScope, SiliconFlow, DeepSeek, OpenRouter, Gemini, Custom)
- Live /models fetching with searchable ModelPickerDialog
- Live session Token usage counter & real returned_model verification
- SQLite Cache Manager tab (search, view, edit single answer, delete single row)
- Hot-reload config, live logs, manual tester, one-click OCS 5.0 config copy
"""

from __future__ import annotations

import base64
import ctypes
import datetime
import json
import logging
import os
import queue
import re
import struct
import sys
import threading
import tkinter as tk
import zlib
from http.server import ThreadingHTTPServer
from tkinter import messagebox, scrolledtext, ttk
from typing import Any, Callable, Dict, List, Optional

from cache_store import SQLiteCache
from records_store import cleanup_old_records
from server import (
    BASE_DIR,
    DEFAULT_CONFIG_PATH,
    BridgeService,
    DailyFileHandler,
    create_handler_class,
    fetch_available_models,
    is_placeholder_key,
    load_config,
    migrate_legacy_bridge_log,
)


PROVIDER_PRESETS: List[Dict[str, Any]] = [
    {
        "preset_label": "自定义模型 API / 中转站",
        "name": "custom-api",
        "label": "自定义中转站",
        "base_url": "https://api.example.com/v1",
        "model": "",
        "supports_vision": False,
    },
    {
        "preset_label": "阿里云百炼 (DashScope)",
        "name": "bailian",
        "label": "阿里云百炼",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "deepseek-v3",
        "supports_vision": False,
    },
    {
        "preset_label": "硅基流动 (SiliconFlow)",
        "name": "siliconflow",
        "label": "硅基流动",
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "deepseek-ai/DeepSeek-V3",
        "supports_vision": False,
    },
    {
        "preset_label": "DeepSeek 官方 API",
        "name": "deepseek",
        "label": "DeepSeek 官方",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "supports_vision": False,
    },
    {
        "preset_label": "OpenRouter",
        "name": "openrouter",
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "deepseek/deepseek-chat",
        "supports_vision": False,
    },
    {
        "preset_label": "Google Gemini (OpenAI 兼容，支持图片)",
        "name": "gemini",
        "label": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
        "supports_vision": True,
    },
]


RETENTION_OPTIONS: List[tuple] = [
    ("每天 (1天)", 1),
    ("每3天", 3),
    ("每7天", 7),
    ("每30天", 30),
    ("不清理", 0),
]
RETENTION_LABELS: List[str] = [label for label, _ in RETENTION_OPTIONS]


def _days_to_retention_label(days: int) -> str:
    d = max(0, int(days or 0))
    for label, val in RETENTION_OPTIONS:
        if val == d:
            return label
    if d == 0:
        return "不清理"
    if d <= 1:
        return "每天 (1天)"
    if d <= 3:
        return "每3天"
    if d <= 7:
        return "每7天"
    return "每30天"


def _retention_label_to_days(label: str, default: int = 30) -> int:
    for text, val in RETENTION_OPTIONS:
        if text == label:
            return val
    return default


def make_solid_red_png_data_url(width: int = 32, height: int = 32) -> str:
    """Generate a minimal solid-red PNG data URL (>= 32x32 so strict vision models like Qwen accept it)."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    row = b"\x00" + (b"\xee\x22\x22" * width)
    raw = zlib.compress(row * height, level=9)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", raw) + _chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def enable_windows_dpi_awareness() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


class QueueLogHandler(logging.Handler):
    """Forwards Python logging records into a thread-safe queue for the GUI."""

    def __init__(self, log_queue: queue.Queue) -> None:
        super().__init__()
        self.log_queue = log_queue
        self.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.log_queue.put_nowait(self.format(record))
        except Exception:
            pass


class ModelPickerDialog(tk.Toplevel):
    """Searchable modal dialog for picking a model from the provider's live /models list."""

    def __init__(
        self,
        parent: tk.Misc,
        title: str,
        models: List[str],
        current_model: str,
        on_select: Callable[[str], None],
    ) -> None:
        super().__init__(parent)
        self.title(title)
        self.geometry("520x560")
        self.minsize(420, 420)
        self.configure(bg="#FFFFFF")
        self.transient(parent)
        self.grab_set()

        self.all_models = list(models)
        self.filtered_models = list(models)
        self.on_select = on_select

        self.update_idletasks()
        px = parent.winfo_rootx() + max(0, (parent.winfo_width() - 520) // 2)
        py = parent.winfo_rooty() + max(0, (parent.winfo_height() - 560) // 2)
        self.geometry(f"+{px}+{py}")

        hdr = tk.Frame(self, bg="#FFFFFF", padx=16, pady=12)
        hdr.pack(fill="x")
        tk.Label(
            hdr, text="选择可用模型", bg="#FFFFFF", fg="#111827",
            font=("Microsoft YaHei UI", 12, "bold")
        ).pack(anchor="w")
        tk.Label(
            hdr, text="以下是从你的接口实时拉取的可用模型，支持关键词搜索，双击即可选用：",
            bg="#FFFFFF", fg="#6B7280", font=("Microsoft YaHei UI", 9)
        ).pack(anchor="w", pady=(2, 0))

        search_frame = tk.Frame(self, bg="#FFFFFF", padx=16)
        search_frame.pack(fill="x", pady=(0, 8))

        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *_: self._apply_filter())

        search_box = tk.Frame(search_frame, bg="#F9FAFB", highlightthickness=1, highlightbackground="#D1D5DB")
        search_box.pack(fill="x")
        tk.Label(search_box, text="🔍", bg="#F9FAFB", fg="#6B7280", font=("Segoe UI Emoji", 10)).pack(side="left", padx=(8, 4))
        self.search_entry = tk.Entry(
            search_box,
            textvariable=self.search_var,
            relief="flat",
            bg="#F9FAFB",
            fg="#111827",
            font=("Microsoft YaHei UI", 10),
        )
        self.search_entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 6))
        tk.Button(
            search_box, text="✕", command=lambda: self.search_var.set(""),
            bg="#F9FAFB", fg="#9CA3AF", relief="flat", cursor="hand2", padx=6
        ).pack(side="right")

        self.count_var = tk.StringVar()
        tk.Label(
            search_frame, textvariable=self.count_var, bg="#FFFFFF", fg="#6B7280",
            font=("Microsoft YaHei UI", 8)
        ).pack(anchor="w", pady=(4, 0))

        list_wrap = tk.Frame(self, bg="#FFFFFF", padx=16)
        list_wrap.pack(fill="both", expand=True, pady=(0, 10))

        scrollbar = ttk.Scrollbar(list_wrap, orient="vertical")
        self.listbox = tk.Listbox(
            list_wrap,
            yscrollcommand=scrollbar.set,
            font=("Consolas", 10),
            bg="#F9FAFB",
            fg="#111827",
            selectbackground="#2563EB",
            selectforeground="#FFFFFF",
            activestyle="none",
            relief="solid",
            bd=1,
            highlightthickness=0,
        )
        scrollbar.config(command=self.listbox.yview)
        scrollbar.pack(side="right", fill="y")
        self.listbox.pack(side="left", fill="both", expand=True)

        self.listbox.bind("<Double-Button-1>", lambda _e: self._confirm())
        self.listbox.bind("<Return>", lambda _e: self._confirm())
        self.bind("<Escape>", lambda _e: self.destroy())

        footer = tk.Frame(self, bg="#F9FAFB", padx=16, pady=10)
        footer.pack(fill="x", side="bottom")

        tk.Button(
            footer, text="取消", command=self.destroy,
            bg="#FFFFFF", fg="#374151", relief="solid", bd=1, cursor="hand2",
            font=("Microsoft YaHei UI", 9), padx=14, pady=5
        ).pack(side="right", padx=(8, 0))

        tk.Button(
            footer, text="✓  使用选中模型", command=self._confirm,
            bg="#2563EB", fg="#FFFFFF", activebackground="#1D4ED8", activeforeground="#FFFFFF",
            relief="flat", cursor="hand2", font=("Microsoft YaHei UI", 9, "bold"), padx=16, pady=6
        ).pack(side="right")

        self._apply_filter(preselect=current_model)
        self.search_entry.focus_set()

    def _apply_filter(self, preselect: str = "") -> None:
        query = self.search_var.get().strip().lower()
        tokens = [t for t in query.split() if t]
        if not tokens:
            self.filtered_models = list(self.all_models)
        else:
            self.filtered_models = [
                m for m in self.all_models if all(tok in m.lower() for tok in tokens)
            ]

        self.listbox.delete(0, "end")
        select_idx = -1
        for idx, model_id in enumerate(self.filtered_models):
            self.listbox.insert("end", f"  {model_id}")
            if preselect and model_id == preselect:
                select_idx = idx

        self.count_var.set(f"共 {len(self.all_models)} 个可用模型，当前匹配 {len(self.filtered_models)} 个（支持空格多词搜索，如 deepseek v4）")
        if select_idx >= 0:
            self.listbox.selection_set(select_idx)
            self.listbox.see(select_idx)
        elif self.filtered_models:
            self.listbox.selection_set(0)

    def _confirm(self) -> None:
        sel = self.listbox.curselection()
        if not sel:
            messagebox.showwarning("提示", "请先点击选中一个模型。", parent=self)
            return
        chosen = self.filtered_models[sel[0]]
        self.on_select(chosen)
        self.destroy()


class CacheEditDialog(tk.Toplevel):
    """Modal dialog to view full question/options and edit a single cached answer."""

    def __init__(
        self,
        parent: tk.Tk,
        entry: Dict[str, Any],
        on_save: Callable[[str, str], None],
    ) -> None:
        super().__init__(parent)
        self.title("查看 / 修改单条缓存答案")
        self.geometry("560x440")
        self.minsize(460, 380)
        self.configure(bg="#FFFFFF")
        self.transient(parent)
        self.grab_set()

        self.cache_key = entry["cache_key"]
        self.on_save = on_save

        self.update_idletasks()
        px = parent.winfo_rootx() + max(0, (parent.winfo_width() - 560) // 2)
        py = parent.winfo_rooty() + max(0, (parent.winfo_height() - 440) // 2)
        self.geometry(f"+{px}+{py}")

        body = tk.Frame(self, bg="#FFFFFF", padx=18, pady=14)
        body.pack(fill="both", expand=True)

        tk.Label(body, text=f"题目（{entry.get('qtype') or 'unknown'}）：", bg="#FFFFFF", fg="#374151", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w")
        q_box = tk.Text(body, height=4, font=("Microsoft YaHei UI", 9), bg="#F9FAFB", relief="solid", bd=1)
        q_box.insert("1.0", entry.get("question", ""))
        q_box.configure(state="disabled")
        q_box.pack(fill="x", pady=(4, 10))

        tk.Label(body, text="选项：", bg="#FFFFFF", fg="#374151", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w")
        opt_box = tk.Text(body, height=4, font=("Microsoft YaHei UI", 9), bg="#F9FAFB", relief="solid", bd=1)
        opt_box.insert("1.0", entry.get("options") or "（无）")
        opt_box.configure(state="disabled")
        opt_box.pack(fill="x", pady=(4, 10))

        tk.Label(body, text="缓存答案（多选/多空请用 # 分隔）：", bg="#FFFFFF", fg="#374151", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w")
        self.ans_box = tk.Text(body, height=4, font=("Microsoft YaHei UI", 10), bg="#FFFFFF", relief="solid", bd=1)
        self.ans_box.insert("1.0", entry.get("answer", ""))
        self.ans_box.pack(fill="both", expand=True, pady=(4, 6))

        footer = tk.Frame(self, bg="#F9FAFB", padx=18, pady=10)
        footer.pack(fill="x", side="bottom")
        tk.Button(
            footer, text="取消", command=self.destroy,
            bg="#FFFFFF", fg="#374151", relief="solid", bd=1, cursor="hand2", padx=14, pady=5
        ).pack(side="right", padx=(8, 0))
        tk.Button(
            footer, text="💾 保存新答案", command=self._save,
            bg="#16A34A", fg="#FFFFFF", activebackground="#15803D", activeforeground="#FFFFFF",
            relief="flat", cursor="hand2", font=("Microsoft YaHei UI", 9, "bold"), padx=16, pady=6
        ).pack(side="right")

        self.bind("<Escape>", lambda _e: self.destroy())
        self.ans_box.focus_set()

    def _save(self) -> None:
        new_ans = self.ans_box.get("1.0", "end").strip()
        if not new_ans:
            messagebox.showwarning("提示", "答案不能为空。", parent=self)
            return
        self.on_save(self.cache_key, new_ans)
        self.destroy()


class ProviderEditorDialog(tk.Toplevel):
    """Modal dialog to create or edit an API provider with preset templates, vision & thinking toggles."""

    def __init__(
        self,
        parent: tk.Tk,
        existing_ids: List[str],
        logger: logging.Logger,
        on_save: Callable[[Dict[str, Any]], None],
        provider: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(parent)
        self.is_edit = provider is not None
        self.title("编辑模型提供商" if self.is_edit else "添加模型提供商")
        self.geometry("600x635")
        self.minsize(540, 575)
        self.configure(bg="#FFFFFF")
        self.transient(parent)
        self.grab_set()

        self.existing_ids = set(existing_ids)
        self.logger = logger
        self.on_save = on_save
        self.orig_provider = dict(provider) if provider else {}
        self.fetched_models: List[str] = list(self.orig_provider.get("available_models") or [])

        self.update_idletasks()
        px = parent.winfo_rootx() + max(0, (parent.winfo_width() - 600) // 2)
        py = parent.winfo_rooty() + max(0, (parent.winfo_height() - 635) // 2)
        self.geometry(f"+{px}+{py}")

        # Variables
        self.preset_var = tk.StringVar(value=PROVIDER_PRESETS[0]["preset_label"])
        self.name_var = tk.StringVar(value=str(self.orig_provider.get("name", "")))
        self.label_var = tk.StringVar(value=str(self.orig_provider.get("label", "")))
        self.base_url_var = tk.StringVar(value=str(self.orig_provider.get("base_url", "")))
        raw_key = str(self.orig_provider.get("api_key", ""))
        self.api_key_var = tk.StringVar(value="" if is_placeholder_key(raw_key) else raw_key)
        self.model_var = tk.StringVar(value=str(self.orig_provider.get("model", "")))
        orig_temp = self.orig_provider.get("temperature", None)
        self.temperature_var = tk.StringVar(value="" if orig_temp is None else str(orig_temp))
        self.enabled_var = tk.BooleanVar(value=bool(self.orig_provider.get("enabled", True)))
        self.vision_var = tk.BooleanVar(value=bool(self.orig_provider.get("supports_vision", False)))
        self.enable_thinking_var = tk.BooleanVar(value=bool(self.orig_provider.get("enable_thinking", False)))
        self.show_key_var = tk.BooleanVar(value=False)

        self._build_ui()
        self.bind("<Escape>", lambda _e: self.destroy())

    def _build_ui(self) -> None:
        body = tk.Frame(self, bg="#FFFFFF", padx=20, pady=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)

        row_idx = 0

        if not self.is_edit:
            tk.Label(
                body, text="快速选择厂商模板（也可直接自定义）", bg="#FFFFFF", fg="#374151",
                font=("Microsoft YaHei UI", 9, "bold")
            ).grid(row=row_idx, column=0, columnspan=2, sticky="w", pady=(0, 4))
            row_idx += 1

            preset_combo = ttk.Combobox(
                body,
                textvariable=self.preset_var,
                state="readonly",
                values=[p["preset_label"] for p in PROVIDER_PRESETS],
            )
            preset_combo.grid(row=row_idx, column=0, columnspan=2, sticky="ew", pady=(0, 10))
            preset_combo.bind("<<ComboboxSelected>>", self._on_preset_selected)
            row_idx += 1

        tk.Label(body, text="Provider ID（唯一英文标识）", bg="#FFFFFF", fg="#374151", font=("Microsoft YaHei UI", 9, "bold")).grid(
            row=row_idx, column=0, sticky="w", padx=(0, 8), pady=(0, 4)
        )
        tk.Label(body, text="显示名称", bg="#FFFFFF", fg="#374151", font=("Microsoft YaHei UI", 9, "bold")).grid(
            row=row_idx, column=1, sticky="w", padx=(8, 0), pady=(0, 4)
        )
        row_idx += 1

        ttk.Entry(body, textvariable=self.name_var).grid(row=row_idx, column=0, sticky="ew", padx=(0, 8), pady=(0, 2))
        ttk.Entry(body, textvariable=self.label_var).grid(row=row_idx, column=1, sticky="ew", padx=(8, 0), pady=(0, 2))
        row_idx += 1

        tk.Label(body, text="例：bailian、my-relay（小写字母/数字/-）", bg="#FFFFFF", fg="#9CA3AF", font=("Microsoft YaHei UI", 8)).grid(
            row=row_idx, column=0, sticky="w", padx=(0, 8), pady=(0, 8)
        )
        tk.Label(body, text="例：阿里云百炼、XX中转站", bg="#FFFFFF", fg="#9CA3AF", font=("Microsoft YaHei UI", 8)).grid(
            row=row_idx, column=1, sticky="w", padx=(8, 0), pady=(0, 8)
        )
        row_idx += 1

        tk.Label(body, text="API 地址（OpenAI 兼容 Base URL）", bg="#FFFFFF", fg="#374151", font=("Microsoft YaHei UI", 9, "bold")).grid(
            row=row_idx, column=0, columnspan=2, sticky="w", pady=(0, 4)
        )
        row_idx += 1
        ttk.Entry(body, textvariable=self.base_url_var).grid(row=row_idx, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        row_idx += 1

        key_hdr = tk.Frame(body, bg="#FFFFFF")
        key_hdr.grid(row=row_idx, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        tk.Label(key_hdr, text="API 密钥 (API Key)", bg="#FFFFFF", fg="#374151", font=("Microsoft YaHei UI", 9, "bold")).pack(side="left")
        ttk.Checkbutton(
            key_hdr, text="显示密钥", variable=self.show_key_var, command=self._toggle_key_visibility, style="Card.TCheckbutton"
        ).pack(side="right")
        row_idx += 1

        self.key_entry = ttk.Entry(body, textvariable=self.api_key_var, show="•")
        self.key_entry.grid(row=row_idx, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        row_idx += 1

        model_hdr = tk.Frame(body, bg="#FFFFFF")
        model_hdr.grid(row=row_idx, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        tk.Label(model_hdr, text="使用模型（可直接输入或点右侧实时拉取搜索）", bg="#FFFFFF", fg="#374151", font=("Microsoft YaHei UI", 9, "bold")).pack(side="left")
        self.fetch_btn = tk.Button(
            model_hdr,
            text="🔍 获取可用模型",
            command=self._fetch_models,
            bg="#EFF6FF",
            fg="#2563EB",
            activebackground="#DBEAFE",
            activeforeground="#1D4ED8",
            relief="solid",
            bd=1,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9),
            padx=10,
            pady=2,
        )
        self.fetch_btn.pack(side="right")
        row_idx += 1

        self.model_combo = ttk.Combobox(body, textvariable=self.model_var, values=self.fetched_models)
        self.model_combo.grid(row=row_idx, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        row_idx += 1

        temp_row = tk.Frame(body, bg="#FFFFFF")
        temp_row.grid(row=row_idx, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        tk.Label(
            temp_row, text="独立温度 (Temperature)：", bg="#FFFFFF", fg="#374151",
            font=("Microsoft YaHei UI", 9, "bold")
        ).pack(side="left")
        ttk.Entry(temp_row, textvariable=self.temperature_var, width=10).pack(side="left", padx=(4, 8))
        tk.Label(
            temp_row, text="留空=跟随全局 | auto=由模型默认 | 0.0~2.0",
            bg="#FFFFFF", fg="#9CA3AF", font=("Microsoft YaHei UI", 8)
        ).pack(side="left")
        row_idx += 1

        # Feature toggles card
        toggles = tk.Frame(body, bg="#F9FAFB", highlightthickness=1, highlightbackground="#E5E7EB", padx=12, pady=8)
        toggles.grid(row=row_idx, column=0, columnspan=2, sticky="ew")

        ttk.Checkbutton(
            toggles, text="启用此提供商（参与自动答题与容灾切换）",
            variable=self.enabled_var, style="Card.TCheckbutton"
        ).pack(anchor="w", pady=2)

        ttk.Checkbutton(
            toggles, text="支持图片 / 多模态（勾选后，遇到 OCS 5.0 带图题自动优先路由到此线路）",
            variable=self.vision_var, style="Card.TCheckbutton"
        ).pack(anchor="w", pady=2)

        ttk.Checkbutton(
            toggles, text="开启深度思考（默认关闭以提速省 Token；仅高数/复杂推导题建议勾选）",
            variable=self.enable_thinking_var, style="Card.TCheckbutton"
        ).pack(anchor="w", pady=2)

        footer = tk.Frame(self, bg="#F9FAFB", padx=20, pady=12)
        footer.pack(fill="x", side="bottom")

        tk.Button(
            footer, text="取消", command=self.destroy,
            bg="#FFFFFF", fg="#374151", relief="solid", bd=1, cursor="hand2",
            font=("Microsoft YaHei UI", 9), padx=16, pady=6
        ).pack(side="right", padx=(8, 0))

        tk.Button(
            footer,
            text="保存修改" if self.is_edit else "创建提供商",
            command=self._save,
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            relief="flat",
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=18,
            pady=6,
        ).pack(side="right")

    def _on_preset_selected(self, _event=None) -> None:
        chosen_label = self.preset_var.get()
        for preset in PROVIDER_PRESETS:
            if preset["preset_label"] == chosen_label:
                base_id = preset["name"]
                candidate = base_id
                suffix = 2
                while candidate in self.existing_ids:
                    candidate = f"{base_id}-{suffix}"
                    suffix += 1
                self.name_var.set(candidate)
                self.label_var.set(preset["label"])
                self.base_url_var.set(preset["base_url"])
                if preset["model"]:
                    self.model_var.set(preset["model"])
                self.vision_var.set(bool(preset.get("supports_vision", False)))
                break

    def _toggle_key_visibility(self) -> None:
        self.key_entry.configure(show="" if self.show_key_var.get() else "•")

    def _fetch_models(self) -> None:
        base_url = self.base_url_var.get().strip()
        api_key = self.api_key_var.get().strip()
        if not base_url:
            messagebox.showwarning("缺少接口地址", "请先填写 API 地址 (Base URL)。", parent=self)
            return
        if is_placeholder_key(api_key):
            messagebox.showwarning("缺少 API Key", "请先填写 API 密钥，再获取可用模型。", parent=self)
            return

        self.fetch_btn.configure(state="disabled", text="获取中...")
        self.logger.info("正在从 %s/models 拉取可用模型...", base_url.rstrip("/"))

        def worker() -> None:
            try:
                models = fetch_available_models(base_url, api_key, timeout=15.0)
                self.after(0, lambda: self._on_models_ready(models))
            except Exception as e:
                err = str(e)
                self.logger.error("获取可用模型失败：%s", err)
                self.after(0, lambda: self._on_models_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_models_ready(self, models: List[str]) -> None:
        self.fetch_btn.configure(state="normal", text="🔍 获取可用模型")
        if not models:
            messagebox.showinfo("提示", "接口返回的模型列表为空，请手动输入模型名。", parent=self)
            return
        self.fetched_models = models
        self.model_combo["values"] = models
        self.logger.info("成功拉取 %d 个可用模型。", len(models))

        ModelPickerDialog(
            parent=self,
            title=f"选择模型 - {self.label_var.get().strip() or '模型提供商'}",
            models=models,
            current_model=self.model_var.get().strip(),
            on_select=lambda m: self.model_var.set(m),
        )

    def _on_models_error(self, err: str) -> None:
        self.fetch_btn.configure(state="normal", text="🔍 获取可用模型")
        messagebox.showerror("获取失败", f"拉取可用模型失败：\n\n{err}", parent=self)

    def _save(self) -> None:
        pid = self.name_var.get().strip().lower()
        label = self.label_var.get().strip()
        base_url = self.base_url_var.get().strip().rstrip("/")
        api_key = self.api_key_var.get().strip()
        model = self.model_var.get().strip()

        if not label:
            messagebox.showwarning("缺少名称", "请填写显示名称。", parent=self)
            return
        if not pid:
            pid = re.sub(r"[^a-z0-9_-]+", "-", label.lower()).strip("-") or "provider"
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", pid):
            messagebox.showwarning("标识格式错误", "Provider ID 需以小写字母或数字开头，仅支持小写字母、数字、- 和 _。", parent=self)
            return
        if pid in self.existing_ids:
            messagebox.showwarning("标识重复", f"Provider ID「{pid}」已存在，请换一个名称。", parent=self)
            return
        if not base_url.startswith(("http://", "https://")):
            messagebox.showwarning("地址无效", "API 地址必须以 http:// 或 https:// 开头。", parent=self)
            return

        raw_temp = self.temperature_var.get().strip()
        prov_temp: Any = None
        if raw_temp:
            if raw_temp.lower() in ("auto", "none", "default"):
                prov_temp = "auto"
            else:
                try:
                    t_val = float(raw_temp)
                    if not (0.0 <= t_val <= 2.0):
                        raise ValueError("范围需在 0.0 ~ 2.0")
                    prov_temp = t_val
                except ValueError:
                    messagebox.showwarning(
                        "温度格式错误",
                        "独立温度请留空（跟随全局）、填写 auto（不传该参数），或输入 0.0 ~ 2.0 之间的数字。",
                        parent=self,
                    )
                    return

        result = {
            "name": pid,
            "label": label,
            "enabled": bool(self.enabled_var.get()),
            "base_url": base_url,
            "api_key": api_key,
            "model": model,
            "supports_vision": bool(self.vision_var.get()),
            "enable_thinking": bool(self.enable_thinking_var.get()),
            "temperature": prov_temp,
            "available_models": self.fetched_models,
        }
        self.on_save(result)
        self.destroy()


class BridgeGUIApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("OCS AI 题库助手")
        self.root.geometry("900x760")
        self.root.minsize(800, 640)

        self.bg_main = "#F5F7FA"
        self.bg_card = "#FFFFFF"
        self.fg_primary = "#1F2937"
        self.fg_muted = "#6B7280"
        self.accent = "#2563EB"
        self.success = "#16A34A"
        self.danger = "#DC2626"

        self.root.configure(bg=self.bg_main)
        self._configure_styles()

        self.config_path = DEFAULT_CONFIG_PATH
        self.config: Dict[str, Any] = self._load_or_default_config()

        self.log_queue: queue.Queue = queue.Queue()
        self.file_log_handler: Optional[DailyFileHandler] = None
        self.logger = self._setup_logger()

        self.service: Optional[BridgeService] = None
        self.httpd: Optional[ThreadingHTTPServer] = None
        self.server_thread: Optional[threading.Thread] = None
        self.is_running = False
        self.cache_rows_by_key: Dict[str, Dict[str, Any]] = {}

        self._init_vars()
        self._build_ui()
        self._load_general_vars()
        self._render_provider_list()
        self._refresh_cache_table()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(150, self._poll_logs)
        self.root.after(1500, self._refresh_status_counters)

        if self._has_any_valid_key():
            self.root.after(300, self.start_service)

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("vista")
        except Exception:
            pass
        default_font = ("Microsoft YaHei UI", 9)
        bold_font = ("Microsoft YaHei UI", 9, "bold")
        title_font = ("Microsoft YaHei UI", 13, "bold")

        style.configure(".", font=default_font)
        style.configure("Main.TFrame", background=self.bg_main)
        style.configure("Card.TFrame", background=self.bg_card)
        style.configure("Card.TLabelframe", background=self.bg_card)
        style.configure("Card.TLabelframe.Label", background=self.bg_card, foreground=self.fg_primary, font=bold_font)
        style.configure("Title.TLabel", background=self.bg_card, foreground=self.fg_primary, font=title_font)
        style.configure("Muted.TLabel", background=self.bg_card, foreground=self.fg_muted, font=default_font)
        style.configure("Card.TLabel", background=self.bg_card, foreground=self.fg_primary)
        style.configure("Card.TCheckbutton", background=self.bg_card, foreground=self.fg_primary)
        style.configure("TNotebook", background=self.bg_main)
        style.configure("TNotebook.Tab", padding=(14, 6), font=bold_font)
        style.configure("Treeview", rowheight=26, font=("Microsoft YaHei UI", 9))
        style.configure("Treeview.Heading", font=bold_font)

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger("ocs_ai_bridge_gui")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        logger.addHandler(QueueLogHandler(self.log_queue))

        log_dir = os.path.join(BASE_DIR, "logs")
        os.makedirs(log_dir, exist_ok=True)
        try:
            migrate_legacy_bridge_log(log_dir)
        except Exception:
            pass
        keep_days = int(self.config.get("server", {}).get("log_keep_days", 30) or 0)
        fh = DailyFileHandler(log_dir, prefix="bridge", encoding="utf-8", keep_days=keep_days)
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
        self.file_log_handler = fh
        logger.addHandler(fh)
        return logger

    def _load_or_default_config(self) -> Dict[str, Any]:
        if os.path.exists(self.config_path):
            try:
                cfg = load_config(self.config_path)
                if "providers" not in cfg or not isinstance(cfg["providers"], list):
                    cfg["providers"] = []
                return cfg
            except Exception as e:
                messagebox.showerror("配置读取失败", f"读取 config.json 失败，将使用默认配置：\n{e}")
        return {
            "server": {"host": "127.0.0.1", "port": 5000, "access_token": "", "log_level": "INFO"},
            "cache": {"enabled": True, "db_path": "data/cache.db", "ttl_seconds": 2592000},
            "request": {"timeout_seconds": 25, "max_retries": 1, "temperature": 0.1, "max_tokens": 512},
            "providers": [
                {
                    "name": "bailian",
                    "label": "阿里云百炼",
                    "enabled": True,
                    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                    "api_key": "",
                    "model": "deepseek-v3",
                    "supports_vision": False,
                    "enable_thinking": False,
                    "available_models": [],
                },
                {
                    "name": "siliconflow",
                    "label": "硅基流动",
                    "enabled": True,
                    "base_url": "https://api.siliconflow.cn/v1",
                    "api_key": "",
                    "model": "deepseek-ai/DeepSeek-V3",
                    "supports_vision": False,
                    "enable_thinking": False,
                    "available_models": [],
                },
            ],
        }

    def _has_any_valid_key(self) -> bool:
        for p in self.config.get("providers", []):
            if p.get("enabled", True) and not is_placeholder_key(str(p.get("api_key", ""))):
                return True
        return False

    def _get_cache_db_path(self) -> str:
        rel = str(self.config.get("cache", {}).get("db_path", "data/cache.db"))
        return rel if os.path.isabs(rel) else os.path.join(BASE_DIR, rel)

    def _init_vars(self) -> None:
        self.status_var = tk.StringVar(value="● 未启动")
        self.endpoint_var = tk.StringVar(value="http://127.0.0.1:5000/api/search")
        self.cache_stat_var = tk.StringVar(value="缓存：0 条")
        self.token_stat_var = tk.StringVar(value="今日 Token：0 | 累计：0")

        self.port_var = tk.StringVar(value="5000")
        self.temp_var = tk.StringVar(value="0.1")
        self.timeout_var = tk.StringVar(value="25")
        self.cache_enabled_var = tk.BooleanVar(value=True)
        self.cache_keep_var = tk.StringVar(value="每30天")
        self.log_keep_var = tk.StringVar(value="每30天")
        self.records_keep_var = tk.StringVar(value="不清理")
        self.test_type_var = tk.StringVar(value="single")
        self.cache_search_var = tk.StringVar()

        # Usage statistics tab state
        self.usage_range = "30d"
        self.usage_provider_var = tk.StringVar(value="全部")
        self.usage_range_btns: Dict[str, tk.Button] = {}
        self.usage_daily_data: List[Dict[str, Any]] = []
        self.usage_bar_rects: List[tuple] = []

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg=self.bg_card, bd=0, highlightthickness=1, highlightbackground="#E5E7EB")
        header.pack(fill="x", padx=14, pady=(12, 8))

        top_row = tk.Frame(header, bg=self.bg_card)
        top_row.pack(fill="x", padx=16, pady=(12, 8))

        left_info = tk.Frame(top_row, bg=self.bg_card)
        left_info.pack(side="left", fill="x", expand=True)

        ttk.Label(left_info, text="OCS AI 题库助手", style="Title.TLabel").pack(anchor="w")
        status_line = tk.Frame(left_info, bg=self.bg_card)
        status_line.pack(anchor="w", pady=(3, 0))
        self.status_lbl = tk.Label(
            status_line, textvariable=self.status_var, bg=self.bg_card, fg=self.fg_muted,
            font=("Microsoft YaHei UI", 9, "bold")
        )
        self.status_lbl.pack(side="left")
        tk.Label(status_line, text="  |  ", bg=self.bg_card, fg="#D1D5DB").pack(side="left")
        tk.Label(
            status_line, textvariable=self.endpoint_var, bg=self.bg_card, fg=self.fg_muted,
            font=("Consolas", 9)
        ).pack(side="left")
        tk.Label(status_line, text="  |  ", bg=self.bg_card, fg="#D1D5DB").pack(side="left")
        tk.Label(
            status_line, textvariable=self.cache_stat_var, bg=self.bg_card, fg=self.fg_muted,
            font=("Microsoft YaHei UI", 9)
        ).pack(side="left")
        tk.Label(status_line, text="  |  ", bg=self.bg_card, fg="#D1D5DB").pack(side="left")
        tk.Label(
            status_line, textvariable=self.token_stat_var, bg=self.bg_card, fg=self.accent,
            font=("Microsoft YaHei UI", 9, "bold")
        ).pack(side="left")

        self.toggle_btn = tk.Button(
            top_row,
            text="▶  启动服务",
            command=self.toggle_service,
            bg=self.accent,
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            relief="flat",
            cursor="hand2",
            font=("Microsoft YaHei UI", 10, "bold"),
            padx=18,
            pady=7,
        )
        self.toggle_btn.pack(side="right")

        action_bar = tk.Frame(header, bg="#F9FAFB")
        action_bar.pack(fill="x", padx=1, pady=(0, 1))

        self._make_toolbar_btn(action_bar, "📋 一键复制 OCS 5.0 题库配置", self.copy_ocs_config).pack(
            side="left", padx=(14, 6), pady=7
        )
        self._make_toolbar_btn(action_bar, "🧪 测试全部线路", self.test_connectivity).pack(
            side="left", padx=6, pady=7
        )
        self._make_toolbar_btn(action_bar, "🗑 清空缓存", self.clear_cache).pack(
            side="left", padx=6, pady=7
        )
        self._make_toolbar_btn(action_bar, "📄 打开配置文件", self.open_config_file).pack(
            side="right", padx=(6, 14), pady=7
        )
        self._make_toolbar_btn(action_bar, "📁 在文件夹中打开", lambda: self.open_folder(BASE_DIR)).pack(
            side="right", padx=6, pady=7
        )

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=14, pady=(4, 12))

        self._build_providers_tab()
        self._build_logs_tab()
        self._build_cache_tab()
        self._build_usage_tab()
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    def _make_toolbar_btn(self, parent: tk.Widget, text: str, command) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg="#FFFFFF",
            fg=self.fg_primary,
            activebackground="#EFF6FF",
            activeforeground=self.accent,
            relief="solid",
            bd=1,
            highlightthickness=0,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9),
            padx=10,
            pady=3,
        )

    def _build_providers_tab(self) -> None:
        outer = ttk.Frame(self.notebook, style="Main.TFrame")
        self.notebook.add(outer, text="  模型提供商管理  ")

        bottom_card = tk.Frame(outer, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E7EB")
        bottom_card.pack(side="bottom", fill="x", padx=10, pady=(4, 8))

        param_row = tk.Frame(bottom_card, bg="#FFFFFF")
        param_row.pack(fill="x", padx=12, pady=8)

        ttk.Label(param_row, text="端口：", style="Card.TLabel").pack(side="left")
        ttk.Entry(param_row, textvariable=self.port_var, width=7).pack(side="left", padx=(0, 12))

        ttk.Label(param_row, text="温度：", style="Card.TLabel").pack(side="left")
        ttk.Entry(param_row, textvariable=self.temp_var, width=5).pack(side="left", padx=(0, 12))

        ttk.Label(param_row, text="超时(秒)：", style="Card.TLabel").pack(side="left")
        ttk.Entry(param_row, textvariable=self.timeout_var, width=5).pack(side="left", padx=(0, 12))

        ttk.Checkbutton(
            param_row, text="SQLite 缓存", variable=self.cache_enabled_var, style="Card.TCheckbutton"
        ).pack(side="left")

        tk.Button(
            param_row,
            text="💾 保存服务参数",
            command=self.save_general_settings,
            bg=self.success,
            fg="#FFFFFF",
            activebackground="#15803D",
            activeforeground="#FFFFFF",
            relief="flat",
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=14,
            pady=5,
        ).pack(side="right")

        retention_row = tk.Frame(bottom_card, bg="#FFFFFF")
        retention_row.pack(fill="x", padx=12, pady=(0, 8))

        ttk.Label(retention_row, text="缓存保留：", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            retention_row, textvariable=self.cache_keep_var, values=RETENTION_LABELS, state="readonly", width=10
        ).pack(side="left", padx=(0, 14))

        ttk.Label(retention_row, text="日志保留：", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            retention_row, textvariable=self.log_keep_var, values=RETENTION_LABELS, state="readonly", width=10
        ).pack(side="left", padx=(0, 14))

        ttk.Label(retention_row, text="答题记录保留：", style="Card.TLabel").pack(side="left")
        ttk.Combobox(
            retention_row, textvariable=self.records_keep_var, values=RETENTION_LABELS, state="readonly", width=10
        ).pack(side="left")

        scroll_wrap = tk.Frame(outer, bg=self.bg_main)
        scroll_wrap.pack(side="top", fill="both", expand=True)

        self.prov_canvas = tk.Canvas(scroll_wrap, bg=self.bg_main, highlightthickness=0)
        vbar = ttk.Scrollbar(scroll_wrap, orient="vertical", command=self.prov_canvas.yview)
        self.prov_canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side="right", fill="y")
        self.prov_canvas.pack(side="left", fill="both", expand=True)

        self.prov_inner = tk.Frame(self.prov_canvas, bg=self.bg_main, padx=10, pady=10)
        win_id = self.prov_canvas.create_window((0, 0), window=self.prov_inner, anchor="nw")

        self.prov_inner.bind("<Configure>", lambda _e: self.prov_canvas.configure(scrollregion=self.prov_canvas.bbox("all")))
        self.prov_canvas.bind("<Configure>", lambda e: self.prov_canvas.itemconfigure(win_id, width=e.width))

        def _on_mousewheel(event) -> None:
            if self.notebook.index("current") == 0:
                self.prov_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        self.prov_canvas.bind_all("<MouseWheel>", _on_mousewheel)

    def _render_provider_list(self) -> None:
        for child in self.prov_inner.winfo_children():
            child.destroy()

        intro = tk.Frame(self.prov_inner, bg=self.bg_main)
        intro.pack(fill="x", pady=(0, 8))
        tk.Label(
            intro,
            text="按从上到下顺序优先调用；带图题目自动优先路由至勾选「支持图片」的线路",
            bg=self.bg_main,
            fg=self.fg_muted,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left")

        providers: List[Dict[str, Any]] = self.config.get("providers", [])

        if not providers:
            empty = tk.Frame(self.prov_inner, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E7EB", pady=28)
            empty.pack(fill="x", pady=(0, 10))
            tk.Label(empty, text="暂无模型提供商，点击下方按钮添加一个吧", bg="#FFFFFF", fg=self.fg_muted).pack()

        for idx, p in enumerate(providers):
            self._render_provider_card(idx, p, len(providers))

        add_btn = tk.Button(
            self.prov_inner,
            text="＋  添加模型提供商",
            command=self.add_provider,
            bg="#FFFFFF",
            fg=self.accent,
            activebackground="#EFF6FF",
            activeforeground="#1D4ED8",
            relief="solid",
            bd=1,
            cursor="hand2",
            font=("Microsoft YaHei UI", 10, "bold"),
            pady=10,
        )
        add_btn.pack(fill="x", pady=(6, 4))

    def _render_provider_card(self, idx: int, provider: Dict[str, Any], total: int) -> None:
        card = tk.Frame(self.prov_inner, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E7EB")
        card.pack(fill="x", pady=(0, 8))

        row = tk.Frame(card, bg="#FFFFFF", padx=14, pady=10)
        row.pack(fill="x")

        left = tk.Frame(row, bg="#FFFFFF")
        left.pack(side="left", fill="x", expand=True)

        enabled = bool(provider.get("enabled", True))
        has_key = not is_placeholder_key(str(provider.get("api_key", "")))
        model_name = str(provider.get("model", "")).strip() or "未选择模型"
        label = str(provider.get("label") or provider.get("name") or "未命名")
        pid = str(provider.get("name", ""))

        top_line = tk.Frame(left, bg="#FFFFFF")
        top_line.pack(anchor="w")

        en_var = tk.BooleanVar(value=enabled)
        ttk.Checkbutton(
            top_line,
            variable=en_var,
            command=lambda i=idx, v=en_var: self._toggle_provider_enabled(i, v.get()),
            style="Card.TCheckbutton",
        ).pack(side="left", padx=(0, 6))

        tk.Label(
            top_line, text=f"#{idx + 1}  {label}", bg="#FFFFFF", fg="#111827",
            font=("Microsoft YaHei UI", 10, "bold")
        ).pack(side="left")

        tk.Label(
            top_line, text=f" {pid} ", bg="#F3F4F6", fg="#4B5563",
            font=("Consolas", 8)
        ).pack(side="left", padx=(8, 4))

        if provider.get("supports_vision"):
            tk.Label(
                top_line, text=" 支持图片 ", bg="#EFF6FF", fg="#2563EB",
                font=("Microsoft YaHei UI", 8, "bold")
            ).pack(side="left", padx=2)

        if provider.get("enable_thinking"):
            tk.Label(
                top_line, text=" 深度思考 ", bg="#FEF3C7", fg="#B45309",
                font=("Microsoft YaHei UI", 8, "bold")
            ).pack(side="left", padx=2)

        prov_temp = provider.get("temperature", None)
        if prov_temp is not None and str(prov_temp).strip() != "":
            tk.Label(
                top_line, text=f" 温度:{prov_temp} ", bg="#F3E8FF", fg="#7C3AED",
                font=("Microsoft YaHei UI", 8, "bold")
            ).pack(side="left", padx=2)

        if not enabled:
            dot_text, dot_color = "● 已停用", "#9CA3AF"
        elif has_key:
            dot_text, dot_color = "● 已配置", self.success
        else:
            dot_text, dot_color = "● 未配置 API 密钥", self.danger

        tk.Label(
            top_line, text=dot_text, bg="#FFFFFF", fg=dot_color,
            font=("Microsoft YaHei UI", 9, "bold")
        ).pack(side="left", padx=(6, 0))

        sub_line = tk.Frame(left, bg="#FFFFFF")
        sub_line.pack(anchor="w", padx=(24, 0), pady=(3, 0))
        tk.Label(
            sub_line,
            text=f"模型：{model_name}   |   接口：{provider.get('base_url', '')}",
            bg="#FFFFFF",
            fg=self.fg_muted,
            font=("Consolas", 8),
        ).pack(side="left")

        right = tk.Frame(row, bg="#FFFFFF")
        right.pack(side="right")

        tk.Button(
            right, text="↑", command=lambda i=idx: self._move_provider(i, -1),
            bg="#F9FAFB", fg="#374151", relief="solid", bd=1, cursor="hand2",
            width=3, state="normal" if idx > 0 else "disabled"
        ).pack(side="left", padx=2)

        tk.Button(
            right, text="↓", command=lambda i=idx: self._move_provider(i, 1),
            bg="#F9FAFB", fg="#374151", relief="solid", bd=1, cursor="hand2",
            width=3, state="normal" if idx < total - 1 else "disabled"
        ).pack(side="left", padx=(2, 8))

        tk.Button(
            right, text="编辑", command=lambda i=idx: self.edit_provider(i),
            bg="#FFFFFF", fg="#1F2937", activebackground="#EFF6FF", activeforeground=self.accent,
            relief="solid", bd=1, cursor="hand2", font=("Microsoft YaHei UI", 9), padx=12, pady=2
        ).pack(side="left", padx=3)

        tk.Button(
            right, text="删除", command=lambda i=idx: self.delete_provider(i),
            bg="#FFFFFF", fg=self.danger, activebackground="#FEF2F2", activeforeground="#B91C1C",
            relief="solid", bd=1, cursor="hand2", font=("Microsoft YaHei UI", 9), padx=10, pady=2
        ).pack(side="left", padx=(3, 0))

    def _toggle_provider_enabled(self, idx: int, enabled: bool) -> None:
        self.config["providers"][idx]["enabled"] = enabled
        self._persist_and_reload(silent=True)
        self._render_provider_list()

    def _move_provider(self, idx: int, delta: int) -> None:
        providers = self.config["providers"]
        target = idx + delta
        if 0 <= target < len(providers):
            providers[idx], providers[target] = providers[target], providers[idx]
            self._persist_and_reload(silent=True)
            self._render_provider_list()

    def add_provider(self) -> None:
        existing_ids = [str(p.get("name", "")) for p in self.config.get("providers", [])]

        def on_created(new_p: Dict[str, Any]) -> None:
            self.config.setdefault("providers", []).append(new_p)
            self._persist_and_reload(silent=True)
            self._render_provider_list()
            self.logger.info("已添加模型提供商：%s (%s)", new_p["label"], new_p["model"] or "未选模型")

        ProviderEditorDialog(self.root, existing_ids, self.logger, on_save=on_created)

    def edit_provider(self, idx: int) -> None:
        providers = self.config.get("providers", [])
        current = providers[idx]
        existing_ids = [str(p.get("name", "")) for i, p in enumerate(providers) if i != idx]

        def on_updated(updated_p: Dict[str, Any]) -> None:
            providers[idx] = updated_p
            self._persist_and_reload(silent=True)
            self._render_provider_list()
            self.logger.info("已更新模型提供商：%s (%s)", updated_p["label"], updated_p["model"] or "未选模型")

        ProviderEditorDialog(self.root, existing_ids, self.logger, on_save=on_updated, provider=current)

    def delete_provider(self, idx: int) -> None:
        providers = self.config.get("providers", [])
        label = providers[idx].get("label") or providers[idx].get("name")
        if not messagebox.askyesno("确认删除", f"确定要删除提供商「{label}」吗？"):
            return
        providers.pop(idx)
        self._persist_and_reload(silent=True)
        self._render_provider_list()
        self.logger.info("已删除模型提供商：%s", label)

    def open_config_file(self) -> None:
        if not os.path.exists(self.config_path):
            self._persist_and_reload(silent=True)
        try:
            os.startfile(self.config_path)
        except Exception as e:
            messagebox.showerror("打开失败", f"无法打开配置文件：\n{e}")

    def open_folder(self, folder_path: str) -> None:
        try:
            os.makedirs(folder_path, exist_ok=True)
            os.startfile(folder_path)
        except Exception as e:
            messagebox.showerror("打开失败", f"无法打开文件夹：\n{folder_path}\n{e}")

    def _build_logs_tab(self) -> None:
        tab = ttk.Frame(self.notebook, style="Main.TFrame", padding=10)
        self.notebook.add(tab, text="  实时日志 & 手动测题  ")

        test_card = ttk.LabelFrame(tab, text=" 快速测试一道题（不走 OCS，直接测试模型效果） ", style="Card.TLabelframe", padding=10)
        test_card.pack(fill="x", pady=(0, 10))
        test_card.columnconfigure(1, weight=1)

        ttk.Label(test_card, text="题目：", style="Card.TLabel").grid(row=0, column=0, sticky="w", pady=3)
        self.test_q_entry = ttk.Entry(test_card)
        self.test_q_entry.insert(0, "中国的首都是哪个城市？")
        self.test_q_entry.grid(row=0, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=3)

        ttk.Label(test_card, text="选项：", style="Card.TLabel").grid(row=1, column=0, sticky="nw", pady=3)
        self.test_opt_text = tk.Text(test_card, height=3, font=("Microsoft YaHei UI", 9), relief="solid", bd=1)
        self.test_opt_text.insert("1.0", "A. 上海\nB. 北京\nC. 广州\nD. 深圳")
        self.test_opt_text.grid(row=1, column=1, sticky="ew", padx=(8, 8), pady=3)

        right_ctrl = tk.Frame(test_card, bg=self.bg_card)
        right_ctrl.grid(row=1, column=2, sticky="ns", pady=3)
        ttk.Combobox(
            right_ctrl, textvariable=self.test_type_var, state="readonly", width=10,
            values=["single", "multiple", "judgement", "completion"]
        ).pack(pady=(0, 6))
        self._make_toolbar_btn(right_ctrl, "发送测试", self.run_manual_test).pack(fill="x")

        log_card = ttk.LabelFrame(tab, text=" 实时运行日志（含实际模型名与 Token 消耗） ", style="Card.TLabelframe", padding=8)
        log_card.pack(fill="both", expand=True)

        log_top = tk.Frame(log_card, bg=self.bg_card)
        log_top.pack(fill="x", pady=(0, 4))
        ttk.Label(log_top, text="所有搜题请求、视觉路由、缓存命中、真实模型名与 Token 消耗都会实时记录：", style="Muted.TLabel").pack(side="left")
        self._make_toolbar_btn(log_top, "清空日志", self.clear_log_box).pack(side="right")
        self._make_toolbar_btn(
            log_top, "📂 打开日志文件夹", lambda: self.open_folder(os.path.join(BASE_DIR, "logs"))
        ).pack(side="right", padx=(0, 6))

        self.log_box = scrolledtext.ScrolledText(
            log_card,
            state="disabled",
            font=("Consolas", 9),
            bg="#111827",
            fg="#E5E7EB",
            insertbackground="#FFFFFF",
            relief="flat",
            padx=8,
            pady=8,
        )
        self.log_box.pack(fill="both", expand=True)

    def _build_cache_tab(self) -> None:
        tab = ttk.Frame(self.notebook, style="Main.TFrame", padding=10)
        self.notebook.add(tab, text="  缓存管理  ")

        top = tk.Frame(tab, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E7EB", padx=10, pady=8)
        top.pack(fill="x", pady=(0, 8))

        tk.Label(top, text="搜索：", bg="#FFFFFF", fg="#374151").pack(side="left")
        search_entry = ttk.Entry(top, textvariable=self.cache_search_var, width=28)
        search_entry.pack(side="left", padx=(4, 8))
        search_entry.bind("<Return>", lambda _e: self._refresh_cache_table())
        self.cache_search_var.trace_add("write", lambda *_: self._refresh_cache_table())

        self._make_toolbar_btn(top, "🔄 刷新", self._refresh_cache_table).pack(side="left", padx=3)
        self._make_toolbar_btn(top, "✏️ 查看 / 修改答案", self._edit_selected_cache).pack(side="left", padx=3)
        self._make_toolbar_btn(top, "🗑 删除选中", self._delete_selected_cache).pack(side="left", padx=3)
        self._make_toolbar_btn(
            top, "📂 打开答题记录", lambda: self.open_folder(os.path.join(BASE_DIR, "records"))
        ).pack(side="right", padx=3)

        table_wrap = tk.Frame(tab, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E7EB")
        table_wrap.pack(fill="both", expand=True)

        cols = ("time", "qtype", "question", "answer", "model", "hits")
        self.cache_tree = ttk.Treeview(table_wrap, columns=cols, show="headings", selectmode="browse")
        self.cache_tree.heading("time", text="时间")
        self.cache_tree.heading("qtype", text="题型")
        self.cache_tree.heading("question", text="题目内容")
        self.cache_tree.heading("answer", text="缓存答案")
        self.cache_tree.heading("model", text="模型")
        self.cache_tree.heading("hits", text="命中")

        self.cache_tree.column("time", width=120, anchor="center", stretch=False)
        self.cache_tree.column("qtype", width=68, anchor="center", stretch=False)
        self.cache_tree.column("question", width=280, anchor="w")
        self.cache_tree.column("answer", width=180, anchor="w")
        self.cache_tree.column("model", width=130, anchor="w", stretch=False)
        self.cache_tree.column("hits", width=48, anchor="center", stretch=False)

        ysb = ttk.Scrollbar(table_wrap, orient="vertical", command=self.cache_tree.yview)
        self.cache_tree.configure(yscrollcommand=ysb.set)
        ysb.pack(side="right", fill="y")
        self.cache_tree.pack(side="left", fill="both", expand=True)

        self.cache_tree.bind("<Double-1>", lambda _e: self._edit_selected_cache())

    def _on_tab_changed(self, _event=None) -> None:
        idx = self.notebook.index("current")
        if idx == 2:
            self._refresh_cache_table()
        elif idx == 3:
            self._refresh_usage_view()

    def _build_usage_tab(self) -> None:
        tab = ttk.Frame(self.notebook, style="Main.TFrame", padding=10)
        self.notebook.add(tab, text="  用量统计  ")

        # Filter bar (CC Switch style range pills + provider dropdown)
        filter_bar = tk.Frame(tab, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E7EB", padx=12, pady=8)
        filter_bar.pack(fill="x", pady=(0, 8))

        ranges = [
            ("today", "当天"),
            ("24h", "近 24 小时"),
            ("7d", "近 7 天"),
            ("14d", "近 14 天"),
            ("30d", "近 30 天"),
            ("all", "全部"),
        ]
        for key, text in ranges:
            btn = tk.Button(
                filter_bar,
                text=text,
                command=lambda k=key: self._set_usage_range(k),
                relief="solid",
                bd=1,
                cursor="hand2",
                font=("Microsoft YaHei UI", 9),
                padx=10,
                pady=3,
            )
            btn.pack(side="left", padx=(0, 5))
            self.usage_range_btns[key] = btn

        self._make_toolbar_btn(filter_bar, "🔄 刷新", self._refresh_usage_view).pack(side="right")
        self.usage_prov_combo = ttk.Combobox(
            filter_bar, textvariable=self.usage_provider_var, state="readonly", width=14, values=["全部"]
        )
        self.usage_prov_combo.pack(side="right", padx=(4, 8))
        self.usage_prov_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_usage_view())
        tk.Label(filter_bar, text="供应商：", bg="#FFFFFF", fg="#4B5563").pack(side="right")

        # 4 KPI Cards Row
        kpi_row = tk.Frame(tab, bg=self.bg_main)
        kpi_row.pack(fill="x", pady=(0, 8))
        for i in range(4):
            kpi_row.columnconfigure(i, weight=1, uniform="kpi")

        self.kpi_reqs_val = tk.StringVar(value="0")
        self.kpi_reqs_sub = tk.StringVar(value="API 调用 0 次")
        self.kpi_toks_val = tk.StringVar(value="0")
        self.kpi_toks_sub = tk.StringVar(value="输入 0 / 输出 0")
        self.kpi_hit_val = tk.StringVar(value="0.0%")
        self.kpi_hit_sub = tk.StringVar(value="缓存命中 0 次")
        self.kpi_lat_val = tk.StringVar(value="0.00 s")
        self.kpi_lat_sub = tk.StringVar(value="仅统计 API 响应")

        self._make_kpi_card(kpi_row, 0, "总请求数", self.kpi_reqs_val, self.kpi_reqs_sub, "#111827")
        self._make_kpi_card(kpi_row, 1, "真实消耗 Tokens", self.kpi_toks_val, self.kpi_toks_sub, "#2563EB")
        self._make_kpi_card(kpi_row, 2, "缓存命中率", self.kpi_hit_val, self.kpi_hit_sub, "#16A34A")
        self._make_kpi_card(kpi_row, 3, "平均响应耗时", self.kpi_lat_val, self.kpi_lat_sub, "#7C3AED")

        # Bar Chart Card ("Tokens · 按天")
        chart_card = tk.Frame(tab, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E7EB", padx=12, pady=8)
        chart_card.pack(fill="x", pady=(0, 8))

        chart_hdr = tk.Frame(chart_card, bg="#FFFFFF")
        chart_hdr.pack(fill="x", pady=(0, 4))
        tk.Label(
            chart_hdr, text="Tokens · 按天", bg="#FFFFFF", fg="#111827",
            font=("Microsoft YaHei UI", 10, "bold")
        ).pack(side="left")
        self.chart_hover_var = tk.StringVar(value="鼠标悬停柱状图可查看当日明细")
        tk.Label(
            chart_hdr, textvariable=self.chart_hover_var, bg="#FFFFFF", fg="#6B7280",
            font=("Microsoft YaHei UI", 8)
        ).pack(side="right")

        self.usage_canvas = tk.Canvas(chart_card, height=170, bg="#FFFFFF", highlightthickness=0)
        self.usage_canvas.pack(fill="x", expand=True)
        self.usage_canvas.bind("<Configure>", lambda _e: self._draw_usage_chart())
        self.usage_canvas.bind("<Motion>", self._on_chart_hover)
        self.usage_canvas.bind("<Leave>", lambda _e: self.chart_hover_var.set("鼠标悬停柱状图可查看当日明细"))

        # Provider / Model Breakdown Table
        tbl_card = tk.Frame(tab, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E7EB", padx=8, pady=6)
        tbl_card.pack(fill="both", expand=True)

        tk.Label(
            tbl_card, text="供应商 / 模型用量明细", bg="#FFFFFF", fg="#111827",
            font=("Microsoft YaHei UI", 9, "bold")
        ).pack(anchor="w", padx=4, pady=(0, 4))

        cols = ("provider", "model", "requests", "cache_hits", "total_tokens", "prompt_tokens", "completion_tokens")
        self.usage_tree = ttk.Treeview(tbl_card, columns=cols, show="headings", selectmode="browse", height=5)
        self.usage_tree.heading("provider", text="供应商")
        self.usage_tree.heading("model", text="模型")
        self.usage_tree.heading("requests", text="请求数")
        self.usage_tree.heading("cache_hits", text="缓存命中")
        self.usage_tree.heading("total_tokens", text="总 Tokens")
        self.usage_tree.heading("prompt_tokens", text="输入 Tokens")
        self.usage_tree.heading("completion_tokens", text="输出 Tokens")

        self.usage_tree.column("provider", width=95, anchor="center", stretch=False)
        self.usage_tree.column("model", width=230, anchor="w")
        self.usage_tree.column("requests", width=75, anchor="center", stretch=False)
        self.usage_tree.column("cache_hits", width=80, anchor="center", stretch=False)
        self.usage_tree.column("total_tokens", width=105, anchor="e", stretch=False)
        self.usage_tree.column("prompt_tokens", width=100, anchor="e", stretch=False)
        self.usage_tree.column("completion_tokens", width=100, anchor="e", stretch=False)

        ysb = ttk.Scrollbar(tbl_card, orient="vertical", command=self.usage_tree.yview)
        self.usage_tree.configure(yscrollcommand=ysb.set)
        ysb.pack(side="right", fill="y")
        self.usage_tree.pack(side="left", fill="both", expand=True)

        self._update_range_btn_styles()

    def _make_kpi_card(
        self, parent: tk.Widget, col: int, title: str, val_var: tk.StringVar, sub_var: tk.StringVar, val_color: str
    ) -> None:
        padx = (0, 6) if col < 3 else (0, 0)
        card = tk.Frame(parent, bg="#FFFFFF", highlightthickness=1, highlightbackground="#E5E7EB", padx=12, pady=10)
        card.grid(row=0, column=col, sticky="nsew", padx=padx)
        tk.Label(card, text=title, bg="#FFFFFF", fg="#6B7280", font=("Microsoft YaHei UI", 8)).pack(anchor="w")
        tk.Label(card, textvariable=val_var, bg="#FFFFFF", fg=val_color, font=("Microsoft YaHei UI", 15, "bold")).pack(anchor="w", pady=(2, 2))
        tk.Label(card, textvariable=sub_var, bg="#FFFFFF", fg="#9CA3AF", font=("Microsoft YaHei UI", 8)).pack(anchor="w")

    def _set_usage_range(self, range_key: str) -> None:
        self.usage_range = range_key
        self._update_range_btn_styles()
        self._refresh_usage_view()

    def _update_range_btn_styles(self) -> None:
        for k, btn in self.usage_range_btns.items():
            if k == self.usage_range:
                btn.configure(bg="#2563EB", fg="#FFFFFF", activebackground="#1D4ED8", activeforeground="#FFFFFF")
            else:
                btn.configure(bg="#FFFFFF", fg="#374151", activebackground="#EFF6FF", activeforeground="#2563EB")

    @staticmethod
    def _fmt_tokens(n: int) -> str:
        if n >= 1_000_000:
            return f"{n / 1_000_000:.2f}M"
        if n >= 10_000:
            return f"{n / 10_000:.2f}万"
        return f"{n:,}"

    def _refresh_usage_view(self) -> None:
        if not hasattr(self, "usage_tree"):
            return
        prov = self.usage_provider_var.get()
        summary = self._with_cache(lambda c: c.get_usage_summary(range_key=self.usage_range, provider_filter=prov))
        if not summary:
            return

        # Update provider dropdown choices
        choices = ["全部"] + list(summary.get("providers", []))
        self.usage_prov_combo["values"] = choices
        if prov not in choices:
            self.usage_provider_var.set("全部")

        self.kpi_reqs_val.set(f"{summary['total_requests']:,}")
        self.kpi_reqs_sub.set(f"API 调用 {summary['api_requests']:,} 次")
        self.kpi_toks_val.set(self._fmt_tokens(summary["total_tokens"]))
        self.kpi_toks_sub.set(
            f"输入 {self._fmt_tokens(summary['prompt_tokens'])} / 输出 {self._fmt_tokens(summary['completion_tokens'])}"
        )
        self.kpi_hit_val.set(f"{summary['cache_hit_rate']:.1f}%")
        self.kpi_hit_sub.set(f"缓存命中 {summary['cache_hits']:,} 次")
        self.kpi_lat_val.set(f"{summary['avg_latency_ms'] / 1000.0:.2f} s")

        self.usage_daily_data = summary.get("daily", [])
        self._draw_usage_chart()

        self.usage_tree.delete(*self.usage_tree.get_children())
        for row in summary.get("by_model", []):
            self.usage_tree.insert(
                "",
                "end",
                values=(
                    row["provider"],
                    row["model"],
                    f"{row['requests']:,}",
                    f"{row['cache_hits']:,}",
                    f"{row['total_tokens']:,}",
                    f"{row['prompt_tokens']:,}",
                    f"{row['completion_tokens']:,}",
                ),
            )

    def _draw_usage_chart(self) -> None:
        c = self.usage_canvas
        c.delete("all")
        self.usage_bar_rects = []

        w = max(c.winfo_width(), 400)
        h = max(c.winfo_height(), 150)
        pad_l, pad_r, pad_t, pad_b = 54, 16, 14, 28
        plot_w = max(w - pad_l - pad_r, 50)
        plot_h = max(h - pad_t - pad_b, 40)

        data = self.usage_daily_data
        if not data:
            c.create_text(w / 2, h / 2, text="暂无用量记录", fill="#9CA3AF", font=("Microsoft YaHei UI", 10))
            return

        max_tok = max((d["tokens"] for d in data), default=0)
        y_top = max(max_tok, 100)

        # Horizontal gridlines (3 levels: 0, 50%, 100%)
        for frac in (0.0, 0.5, 1.0):
            y = pad_t + plot_h * (1.0 - frac)
            c.create_line(pad_l, y, w - pad_r, y, fill="#F3F4F6", width=1)
            lbl = self._fmt_tokens(int(y_top * frac)) if frac > 0 else "0"
            c.create_text(pad_l - 8, y, text=lbl, anchor="e", fill="#9CA3AF", font=("Consolas", 8))

        n = len(data)
        slot_w = plot_w / max(n, 1)
        bar_w = max(min(slot_w * 0.62, 34), 4)
        label_step = max(1, int(n / 10))

        for i, item in enumerate(data):
            cx = pad_l + slot_w * (i + 0.5)
            x1 = cx - bar_w / 2
            x2 = cx + bar_w / 2
            tok = item["tokens"]
            bh = (tok / y_top) * plot_h if y_top > 0 else 0
            if tok > 0 and bh < 3:
                bh = 3
            y2 = pad_t + plot_h
            y1 = y2 - bh

            fill_col = "#38BDF8" if tok > 0 else "#E5E7EB"
            if tok > 0:
                c.create_rectangle(x1, y1, x2, y2, fill=fill_col, outline="")
            else:
                c.create_rectangle(x1, y2 - 1, x2, y2, fill="#E5E7EB", outline="")

            self.usage_bar_rects.append((cx - slot_w / 2, cx + slot_w / 2, item))

            if i % label_step == 0 or i == n - 1:
                c.create_text(cx, y2 + 12, text=item["label"], fill="#6B7280", font=("Consolas", 8))

    def _on_chart_hover(self, event) -> None:
        x = event.x
        for x1, x2, item in self.usage_bar_rects:
            if x1 <= x <= x2:
                self.chart_hover_var.set(
                    f"{item['full_date']}  |  消耗：{item['tokens']:,} Token  |  请求：{item['requests']} 次（缓存命中 {item['cache_hits']} 次）"
                )
                return
        self.chart_hover_var.set("鼠标悬停柱状图可查看当日明细")

    def _with_cache(self, fn: Callable[[SQLiteCache], Any]) -> Any:
        if self.service and self.service.store:
            return fn(self.service.store)
        db_path = self._get_cache_db_path()
        tmp = SQLiteCache(db_path=db_path)
        try:
            tmp.import_from_log_if_empty(os.path.join(BASE_DIR, "logs", "bridge.log"))
            return fn(tmp)
        finally:
            tmp.close()

    def _refresh_cache_table(self) -> None:
        if not hasattr(self, "cache_tree"):
            return
        kw = self.cache_search_var.get().strip()
        rows = self._with_cache(lambda c: c.list_entries(search=kw, limit=300)) or []
        self.cache_tree.delete(*self.cache_tree.get_children())
        self.cache_rows_by_key.clear()

        for entry in rows:
            key = entry["cache_key"]
            self.cache_rows_by_key[key] = entry
            ts = datetime.datetime.fromtimestamp(entry["created_at"]).strftime("%m-%d %H:%M")
            q_short = entry["question"].replace("\n", " ")[:60]
            a_short = entry["answer"].replace("\n", " ")[:40]
            self.cache_tree.insert(
                "", "end", iid=key,
                values=(ts, entry["qtype"], q_short, a_short, entry["model"], entry["hits"])
            )

    def _edit_selected_cache(self) -> None:
        sel = self.cache_tree.selection()
        if not sel:
            messagebox.showinfo("提示", "请先点击选中一条缓存记录。", parent=self.root)
            return
        key = sel[0]
        entry = self.cache_rows_by_key.get(key)
        if not entry:
            return

        def on_save(cache_key: str, new_ans: str) -> None:
            self._with_cache(lambda c: c.update_answer(cache_key, new_ans))
            self.logger.info("已修改缓存答案 -> %s", new_ans[:50])
            self._refresh_cache_table()

        CacheEditDialog(self.root, entry, on_save=on_save)

    def _delete_selected_cache(self) -> None:
        sel = self.cache_tree.selection()
        if not sel:
            messagebox.showinfo("提示", "请先点击选中一条缓存记录。", parent=self.root)
            return
        key = sel[0]
        if not messagebox.askyesno("确认删除", "确定要删除选中的这条缓存记录吗？"):
            return
        self._with_cache(lambda c: c.delete_entry(key))
        self.logger.info("已删除 1 条缓存记录。")
        self._refresh_cache_table()
        self._refresh_status_counters(reschedule=False)

    def _load_general_vars(self) -> None:
        srv = self.config.get("server", {})
        req = self.config.get("request", {})
        cache = self.config.get("cache", {})
        self.port_var.set(str(srv.get("port", 5000)))
        self.temp_var.set(str(req.get("temperature", 0.1)))
        self.timeout_var.set(str(req.get("timeout_seconds", 25)))
        self.cache_enabled_var.set(bool(cache.get("enabled", True)))
        ttl_sec = int(cache.get("ttl_seconds", 2592000) or 0)
        cache_days = 0 if ttl_sec <= 0 else max(1, round(ttl_sec / 86400))
        self.cache_keep_var.set(_days_to_retention_label(cache_days))
        self.log_keep_var.set(_days_to_retention_label(int(srv.get("log_keep_days", 30) or 0)))
        self.records_keep_var.set(_days_to_retention_label(int(cache.get("records_keep_days", 0) or 0)))
        self.endpoint_var.set(f"http://127.0.0.1:{srv.get('port', 5000)}/api/search")

    def save_general_settings(self) -> None:
        try:
            port = int(self.port_var.get().strip())
            if not (1 <= port <= 65535):
                raise ValueError("端口必须在 1 ~ 65535 之间")
            temp = float(self.temp_var.get().strip())
            timeout = float(self.timeout_var.get().strip())
        except Exception as e:
            messagebox.showerror("参数错误", f"请检查服务参数：\n{e}")
            return

        cache_days = _retention_label_to_days(self.cache_keep_var.get(), default=30)
        log_days = _retention_label_to_days(self.log_keep_var.get(), default=30)
        records_days = _retention_label_to_days(self.records_keep_var.get(), default=0)

        self.config.setdefault("server", {})["host"] = "127.0.0.1"
        self.config["server"]["port"] = port
        self.config["server"]["log_keep_days"] = log_days
        self.config.setdefault("request", {})["temperature"] = temp
        self.config["request"]["timeout_seconds"] = timeout
        self.config.setdefault("cache", {})["enabled"] = bool(self.cache_enabled_var.get())
        self.config["cache"]["ttl_seconds"] = cache_days * 86400 if cache_days > 0 else 0
        self.config["cache"]["records_keep_days"] = records_days

        if self.file_log_handler is not None:
            self.file_log_handler.set_keep_days(log_days)
        if records_days > 0:
            rec_rel = str(self.config["cache"].get("records_dir", "records"))
            rec_dir = rec_rel if os.path.isabs(rec_rel) else os.path.join(BASE_DIR, rec_rel)
            cleanup_old_records(rec_dir, records_days)

        self._persist_and_reload(silent=False)
        self._refresh_cache_table()

    def _persist_and_reload(self, silent: bool = True) -> bool:
        try:
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(self.config, f, ensure_ascii=False, indent=2)
            port = self.config.get("server", {}).get("port", 5000)
            self.endpoint_var.set(f"http://127.0.0.1:{port}/api/search")
        except Exception as e:
            messagebox.showerror("保存失败", f"写入 config.json 失败：\n{e}")
            return False

        if self.is_running:
            self.stop_service(silent=True)
            if self._has_any_valid_key():
                self.start_service()
            if not silent:
                messagebox.showinfo("保存成功", "配置已保存，本地服务已自动重载生效！")
        elif not silent:
            messagebox.showinfo("保存成功", "服务参数已保存！")
        return True

    def toggle_service(self) -> None:
        if self.is_running:
            self.stop_service()
        else:
            self._persist_and_reload(silent=True)
            self.start_service()

    def start_service(self) -> None:
        if self.is_running:
            return
        try:
            self.service = BridgeService(self.config, self.logger)
            if not self.service.providers:
                messagebox.showwarning(
                    "暂无可用线路",
                    "请先点击某个提供商右侧的「编辑」，填入有效的 API 密钥并选好模型后再启动服务。",
                )
                if self.service.store:
                    self.service.store.close()
                self.service = None
                return

            self.httpd = ThreadingHTTPServer(
                (self.service.host, self.service.port),
                create_handler_class(self.service),
            )
            self.server_thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
            self.server_thread.start()
            self.is_running = True

            self.status_var.set("● 运行中")
            self.status_lbl.configure(fg=self.success)
            self.toggle_btn.configure(text="■  停止服务", bg=self.danger, activebackground="#B91C1C")
            self.endpoint_var.set(f"http://{self.service.host}:{self.service.port}/api/search")

            names = " → ".join(
                f"{p['label']}({p['model']}{'/图' if p['supports_vision'] else ''})"
                for p in self.service.providers
            )
            self.logger.info("服务已启动！监听 http://%s:%d/api/search", self.service.host, self.service.port)
            self.logger.info("当前生效线路：%s", names)
            self._refresh_status_counters(reschedule=False)
        except OSError as e:
            self.logger.error("启动失败（可能是端口被占用）：%s", e)
            messagebox.showerror("启动失败", f"端口 {self.config['server']['port']} 可能已被占用：\n{e}")
            self.stop_service(silent=True)
        except Exception as e:
            self.logger.error("启动异常：%s", e)
            messagebox.showerror("启动失败", str(e))
            self.stop_service(silent=True)

    def stop_service(self, silent: bool = False) -> None:
        if self.httpd:
            try:
                self.httpd.shutdown()
                self.httpd.server_close()
            except Exception:
                pass
            self.httpd = None
        if self.service and self.service.store:
            try:
                self.service.store.close()
            except Exception:
                pass
        self.service = None
        self.is_running = False

        self.status_var.set("● 未启动")
        self.status_lbl.configure(fg=self.fg_muted)
        self.toggle_btn.configure(text="▶  启动服务", bg=self.accent, activebackground="#1D4ED8")
        if not silent:
            self.logger.info("本地服务已停止。")

    def copy_ocs_config(self) -> None:
        port = self.port_var.get().strip() or "5000"
        token = str(self.config.get("server", {}).get("access_token", "")).strip()
        url = f"http://127.0.0.1:{port}/api/search"
        if token:
            url += f"?token={token}"

        ocs_cfg = [
            {
                "name": "本地AI题库 (多线路+图片支持)",
                "homepage": f"http://127.0.0.1:{port}/api/health",
                "url": url,
                "method": "post",
                "type": "GM_xmlhttpRequest",
                "responseType": "json",
                "data": {
                    "title": "${title}",
                    "type": "${type}",
                    "options": "${options}",
                    "images": "${images}",
                },
                "handler": "return (res) => res.code === 1 && res.answer ? [res.question, res.answer] : undefined",
            }
        ]
        text = json.dumps(ocs_cfg, ensure_ascii=False, indent=2)
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()
        self.logger.info("已复制 OCS 5.0 规范题库配置到剪贴板（含图片题支持）。")
        messagebox.showinfo(
            "已复制到剪贴板",
            "OCS 5.0 题库配置已复制（已含 ${images} 图片题支持）！\n\n接下来：\n1. 打开网课页面的 OCS 悬浮窗\n2. 进入 通用 → 全局设置 → 题库配置\n3. 直接 Ctrl+V 粘贴并点击保存\n4. 首次搜题若篡改猴弹授权框，点“永久允许此域名”即可。",
        )

    def test_connectivity(self) -> None:
        self.notebook.select(1)
        self.logger.info("开始测试所有已启用线路的连通性...")

        def worker() -> None:
            temp_svc = BridgeService(self.config, self.logger)
            try:
                if not temp_svc.providers:
                    self.root.after(0, lambda: messagebox.showwarning("无可用线路", "请先点击提供商的「编辑」填写 API 密钥。"))
                    return
                # 32x32 solid-red PNG so strict vision models (e.g. Qwen requiring >10px) accept it cleanly
                probe_png = make_solid_red_png_data_url(32, 32)
                lines = []
                for p in temp_svc.providers:
                    res = temp_svc.answer_question(
                        question="中国的首都是哪个城市？",
                        qtype="single",
                        options="A. 上海\nB. 北京\nC. 广州",
                        preferred_provider=p["name"],
                        bypass_cache=True,
                    )
                    if res.get("code") == 1:
                        ret_m = res.get("returned_model") or p["model"]
                        tok = res.get("usage", {}).get("total_tokens", 0)
                        vision_line = ""
                        if p.get("supports_vision"):
                            v_res = temp_svc.answer_question(
                                question="这张纯色测试图是什么颜色？",
                                qtype="single",
                                options="A. 红色\nB. 绿色\nC. 蓝色",
                                images=[probe_png],
                                preferred_provider=p["name"],
                                bypass_cache=True,
                            )
                            if v_res.get("code") == 1:
                                vision_line = f"\n   图片多模态实测：✅ 支持（识别结果：「{v_res['answer']}」）"
                            else:
                                vision_line = f"\n   图片多模态实测：❌ 该模型不支持图片输入 -> {v_res.get('msg')}"
                        lines.append(
                            f"✅ {p['label']}\n   请求模型：{p['model']} | 实际返回：{ret_m}\n   文本答案：「{res['answer']}」 | 消耗：{tok} Token{vision_line}"
                        )
                    else:
                        lines.append(f"❌ {p['label']} ({p['model']})：失败 -> {res.get('msg')}")
                summary = "\n\n".join(lines)
                self.root.after(0, lambda: messagebox.showinfo("线路连通性测试结果", summary))
            finally:
                if temp_svc.store:
                    temp_svc.store.close()

        threading.Thread(target=worker, daemon=True).start()

    def run_manual_test(self) -> None:
        if not self.is_running or not self.service:
            messagebox.showwarning("服务未启动", "请先点击右上角“启动服务”，再进行测题。")
            return
        q = self.test_q_entry.get().strip()
        opts = self.test_opt_text.get("1.0", "end").strip()
        qtype = self.test_type_var.get()
        if not q:
            messagebox.showwarning("提示", "请输入题目内容")
            return

        svc = self.service

        def worker() -> None:
            res = svc.answer_question(question=q, qtype=qtype, options=opts, bypass_cache=True)
            if res.get("code") == 1:
                tok = res.get("usage", {}).get("total_tokens", 0)
                ret_m = res.get("returned_model") or res.get("model")
                msg = f"答案：{res['answer']}\n线路：{res.get('provider')} ({ret_m})\n本次消耗：{tok} Token"
                self.root.after(0, lambda: messagebox.showinfo("测试结果", msg))
            else:
                self.root.after(0, lambda: messagebox.showerror("测试失败", str(res.get("msg"))))

        threading.Thread(target=worker, daemon=True).start()

    def clear_cache(self) -> None:
        if not messagebox.askyesno("确认清空", "确定要清空本地所有 SQLite 题目缓存吗？"):
            return
        try:
            deleted = self._with_cache(lambda c: c.clear()) or 0
            self.logger.info("已清空本地缓存（共 %d 条）。", deleted)
            self._refresh_cache_table()
            self._refresh_status_counters(reschedule=False)
            messagebox.showinfo("完成", f"已清空 {deleted} 条缓存。")
        except Exception as e:
            messagebox.showerror("清空失败", str(e))

    def clear_log_box(self) -> None:
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _poll_logs(self) -> None:
        lines = []
        while True:
            try:
                lines.append(self.log_queue.get_nowait())
            except queue.Empty:
                break
        if lines:
            self.log_box.configure(state="normal")
            for line in lines:
                self.log_box.insert("end", line + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
        self.root.after(150, self._poll_logs)

    def _refresh_status_counters(self, reschedule: bool = True) -> None:
        try:
            st = self._with_cache(lambda c: c.stats())
            if st:
                self.cache_stat_var.set(f"缓存：{st['entries']} 条（命中 {st['total_hits']} 次）")
            totals = self._with_cache(lambda c: c.get_today_and_all_tokens())
            if totals:
                self.token_stat_var.set(
                    f"今日 Token：{self._fmt_tokens(totals['today_tokens'])} | 累计：{self._fmt_tokens(totals['all_tokens'])}"
                )
        except Exception:
            pass
        if reschedule:
            self.root.after(2500, self._refresh_status_counters)

    def _on_close(self) -> None:
        if self.is_running:
            if not messagebox.askyesno("退出确认", "本地服务正在运行中，关闭窗口将停止 OCS 搜题服务。\n确定要退出吗？"):
                return
            self.stop_service(silent=True)
        self.root.destroy()


def main() -> None:
    enable_windows_dpi_awareness()
    root = tk.Tk()
    BridgeGUIApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
