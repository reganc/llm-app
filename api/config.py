"""Centralized config: env vars + persisted runtime settings."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

log = logging.getLogger("llm-api")

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR = Path(os.getenv("DATA_DIR", "/app/data"))
CONV_DIR = DATA_DIR / "conversations"
FINETUNE_DIR = DATA_DIR / "finetune"
SETTINGS_FILE = DATA_DIR / "settings.json"
AUX_SITES_FILE = DATA_DIR / "auxiliary_sites.json"
STATIC_DIR = Path(__file__).parent / "static"

for d in (DATA_DIR, CONV_DIR, FINETUNE_DIR):
    d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Config:
    ollama_url: str
    default_model: str
    embed_model: str
    api_key: str
    max_tokens: int
    reasoning_max_tokens: int
    reasoning_timeout_s: float
    cors_origins: list[str]
    rate_limit_enabled: bool
    rate_limit_default: str

    memory_enabled: bool
    chunk_size: int
    chunk_overlap: int
    memory_top_k: int
    memory_min_score: float
    memory_min_score_uploads: float
    database_url: str
    embed_dim: int
    db_pool_min: int
    db_pool_max: int
    hnsw_ef_search: int

    search_enabled: bool
    search_always: bool
    searxng_url: str
    searxng_engines: str
    searxng_fallback_engines: str
    searxng_news_engines: str
    auto_search_threshold: float
    search_results: int
    search_fetch_timeout: int

    firecrawl_url: str
    firecrawl_api_key: str

    x_search_enabled: bool
    x_cli_path: str
    x_search_count: int

    classifier_timeout: float
    context_char_limit: int
    ocr_enabled: bool
    ocr_lang: str
    ocr_workers: int
    ocr_job_pages: int
    max_inject_chars: int
    num_ctx: int
    agent_tools: bool

    routines_enabled: bool
    routine_timezone: str
    watches_enabled: bool
    google_calendar_ics_url: str

    telegram_bot_token: str
    actions_executor_url: str
    actions_executor_token: str
    voice_enabled: bool
    whisper_model: str
    whisper_threads: int


def _csv(name: str, default: str) -> list[str]:
    return [s.strip() for s in os.getenv(name, default).split(",") if s.strip()]


CFG = Config(
    ollama_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434").rstrip("/"),
    default_model=os.getenv("DEFAULT_MODEL", "huihui_ai/qwen3.5-abliterated:9b"),
    embed_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
    api_key=os.getenv("API_KEY", "change-me-in-production"),
    max_tokens=int(os.getenv("MAX_TOKENS", "4096")),
    # Thinking models (qwen3.5+) spend reasoning tokens *before* emitting any
    # content, so num_predict must cover reasoning + answer. A 4096 budget can
    # be fully consumed by reasoning alone, yielding an empty reply.
    reasoning_max_tokens=int(os.getenv("REASONING_MAX_TOKENS", "16384")),
    reasoning_timeout_s=float(os.getenv("REASONING_TIMEOUT_S", "600")),
    cors_origins=_csv("CORS_ORIGINS", "*"),
    rate_limit_enabled=os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true",
    rate_limit_default=os.getenv("RATE_LIMIT", "120/minute"),
    memory_enabled=os.getenv("MEMORY_ENABLED", "true").lower() == "true",
    chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
    chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
    memory_top_k=int(os.getenv("MEMORY_TOP_K", "5")),
    # Auto-recall relevance floor (cosine). Measured on the eval set: relevant
    # hits scored >= 0.70, unrelated ones ~0.50-0.68 (BM25-only hits are 0.55).
    # 0 disables the gate.
    memory_min_score=float(os.getenv("MEMORY_MIN_SCORE", "0.70")),
    # Uploaded files and notes: a question about a whole book scores lower
    # against it than a question about a passage ("home physician remedies"
    # 0.667). Measured 2026-12-14: 0.65 kept the right book for 19-20/20 such
    # questions, from 14/20, with no unrelated question keeping an upload; 0.60
    # let two in. Never above MEMORY_MIN_SCORE. Only for the agent's library_search
    # tool; auto-recall keeps MEMORY_MIN_SCORE. See tests/test_upload_floor.py.
    memory_min_score_uploads=float(os.getenv("MEMORY_MIN_SCORE_UPLOADS", "0.65")),
    database_url=os.getenv("DATABASE_URL", "postgresql://llm:llm@db:5432/llmrag"),
    embed_dim=int(os.getenv("EMBED_DIM", "768")),
    db_pool_min=int(os.getenv("DB_POOL_MIN", "1")),
    db_pool_max=int(os.getenv("DB_POOL_MAX", "8")),
    # Candidates the vector index looks at per search (pgvector default 40).
    # At 40 a small cluster far from the rest (one book among 60k news
    # chunks) was missed outright; 200 costs ~0.5 ms a search.
    hnsw_ef_search=max(40, int(os.getenv("HNSW_EF_SEARCH", "200"))),
    search_enabled=os.getenv("SEARCH_ENABLED", "true").lower() == "true",
    search_always=os.getenv("SEARCH_ALWAYS", "false").lower() == "true",
    searxng_url=os.getenv("SEARXNG_URL", "http://searxng:8080").rstrip("/"),
    # Engines asked per query. Which ones this host's IP can reach drifts
    # (Google/Brave suspended, DuckDuckGo intermittently CAPTCHAs as of
    # 2026-11-20); watch the "searxng unresponsive engines" log to re-tune.
    searxng_engines=os.getenv("SEARXNG_ENGINES", "google cse,duckduckgo"),
    # Asked only when SEARXNG_ENGINES returns nothing. Bing lives here because
    # it outranks better engines with off-topic hits. Empty disables.
    searxng_fallback_engines=os.getenv("SEARXNG_FALLBACK_ENGINES", "bing,google,brave"),
    # Asked for "recent news" routines, limited to the last day, then week.
    searxng_news_engines=os.getenv("SEARXNG_NEWS_ENGINES", "bing news"),
    auto_search_threshold=float(os.getenv("AUTO_SEARCH_THRESHOLD", "0.35")),
    search_results=int(os.getenv("SEARCH_RESULTS", "5")),
    search_fetch_timeout=int(os.getenv("SEARCH_FETCH_TIMEOUT", "15")),
    firecrawl_url=os.getenv("FIRECRAWL_URL", "").rstrip("/"),
    firecrawl_api_key=os.getenv("FIRECRAWL_API_KEY", "fc-local"),
    x_search_enabled=os.getenv("X_SEARCH_ENABLED", "false").lower() == "true",
    x_cli_path=os.getenv("X_CLI_PATH", "/usr/local/bin/x-cli"),
    x_search_count=int(os.getenv("X_SEARCH_COUNT", "10")),
    classifier_timeout=float(os.getenv("CLASSIFIER_TIMEOUT", "4.0")),
    context_char_limit=int(os.getenv("CONTEXT_CHAR_LIMIT", "12000")),
    # Scanned PDF pages are read again with Tesseract (extract.pdf_text).
    # "Latin" is the Latin-script model: it keeps accents ("Abú Saʻíd").
    ocr_enabled=os.getenv("OCR_ENABLED", "true").lower() == "true",
    ocr_lang=os.getenv("OCR_LANG", "Latin"),
    ocr_workers=max(1, int(os.getenv("OCR_WORKERS", "6"))),
    # Uploads with at least this many scanned pages run as a background job.
    ocr_job_pages=max(1, int(os.getenv("OCR_JOB_PAGES", "20"))),
    max_inject_chars=int(os.getenv("MAX_INJECT_CHARS", "5000")),
    num_ctx=int(os.getenv("NUM_CTX", "8192")),
    # Native tool-calling loop (agent.py) for /v1/chat/completions instead of
    # the auto-search router + [SEARCH:] sentinel. On by default; set false to
    # fall back to the legacy path. Per-request `agent` wins either way.
    agent_tools=os.getenv("AGENT_TOOLS", "true").lower() == "true",
    # Scheduled routines (routine_runner.py). False stops the schedule; the
    # API and "run now" keep working.
    routines_enabled=os.getenv("ROUTINES_ENABLED", "true").lower() == "true",
    routine_timezone=os.getenv("ROUTINE_TIMEZONE", "America/Chicago"),
    # Page watches (watch_runner.py). False stops the schedule.
    watches_enabled=os.getenv("WATCHES_ENABLED", "true").lower() == "true",
    # Secret: the address alone gives read access to the calendar. Only calendar_feed reads it.
    google_calendar_ics_url=os.getenv("GOOGLE_CALENDAR_ICS_URL", "").strip(),
    # Secret. Only notify.py uses it; the chat is chosen in Settings.
    telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
    # Approved restarts (actions.py → executor/). Fixed address, never from a model;
    # the token is a secret shared with the executor. Empty = restarts off.
    actions_executor_url=os.getenv("ACTIONS_EXECUTOR_URL", "http://executor:8000").rstrip("/"),
    actions_executor_token=os.getenv("ACTIONS_EXECUTOR_TOKEN", "").strip(),
    # Telegram voice notes → text (voice.py): local faster-whisper on the CPU.
    voice_enabled=os.getenv("VOICE_ENABLED", "true").lower() == "true",
    whisper_model=os.getenv("WHISPER_MODEL", "large-v3-turbo").strip() or "large-v3-turbo",
    whisper_threads=int(os.getenv("WHISPER_THREADS", "8")),
)

# ── Mutable runtime settings (persisted to disk) ─────────────────────────────
_lock = Lock()


def _load_settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


_settings: dict = _load_settings()


def get_setting(key: str, default=None):
    with _lock:
        return _settings.get(key, default)


def set_setting(key: str, value) -> None:
    with _lock:
        _settings[key] = value
        SETTINGS_FILE.write_text(json.dumps(_settings, indent=2))


def get_active_model() -> str:
    """Currently selected default model (settings overrides env).

    A blank stored value falls back to DEFAULT_MODEL: resolving "default" to
    "" makes every Ollama call a 400, which took the gateway down once."""
    return (get_setting("default_model") or "").strip() or CFG.default_model


def get_search_always() -> bool:
    """"Always search the web": the SPA setting overrides SEARCH_ALWAYS."""
    return bool(get_setting("search_always", CFG.search_always))


def get_default_system_prompt_key() -> str:
    return get_setting("default_system_prompt_key", os.getenv("DEFAULT_SYSTEM_PROMPT", "default"))
