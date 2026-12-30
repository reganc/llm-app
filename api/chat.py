"""Chat completions: /v1/chat/completions, /v1/chat/reasoning, /v1/conversations/{id}/messages."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

import agent
import conversations as conv_store
import memory as mem
import ollama as oll
import rewrite
import images
import search
import skills
import x_search
from auth import verify_api_key
from config import CFG, get_active_model, get_search_always
from prompts import SEARCH_ADDENDUM, build_system
from prompts import search_block_prompt as _search_block_prompt

log = logging.getLogger("llm-api.chat")

router = APIRouter(prefix="/v1", tags=["chat"], dependencies=[Depends(verify_api_key)])

metrics: dict = {
    "total_requests": 0,
    "total_tokens_generated": 0,
    "total_errors": 0,
    "reasoning_requests": 0,
    "start_time": time.time(),
}

_SEARCH_REQUEST_RE = re.compile(r'\[SEARCH:\s*(.+?)\]', re.IGNORECASE)

# Phrases that signal the user wants to query their stored library / RAG corpus
# rather than the open web. Matched case-insensitively against the cleaned query.
_LIBRARY_INTENT_RE = re.compile(
    r"\b("
    r"my (library|notes|memory|knowledge ?base|saved (docs?|documents|sources|articles|notes|pages))"
    r"|in (the )?library"
    r"|from (the |my )?(library|knowledge ?base|saved (docs?|documents|sources|notes))"
    r"|what (i|i've|i have) (saved|ingested|stored|crawled|uploaded)"
    r"|the (docs?|documents|articles|pages|sites?) i (saved|ingested|stored|crawled|uploaded|added)"
    r"|library says"
    r"|in my crawls?"
    r")\b",
    re.IGNORECASE,
)

# Questions about what the library holds, not what it says: library mode
# answers them from the catalog (every upload and note) instead of passages
# from at most _LIBRARY_TOP_SOURCES sources ("List everything in my library"
# saw 6 of 22).
_CATALOG_QUESTION_RE = re.compile(
    r"\b(which|what|list|any|how many|is there|are there)\b[^.?!]{0,40}?"
    r"\b(books?|documents?|docs|files?|texts?|pdfs?|uploads?|titles?|notes)\b"
    r"|\bwhat(?:'s| is| do i have)? in (?:my|the) library\b"
    r"|\blist (?:all|everything)\b",
    re.IGNORECASE)
_CONTENT_QUESTION_RE = re.compile(
    r"\b(say|says|said|mention|mentions|mentioned|quote|quotes|explain|explains|"
    r"argue|argues|describe|describes)\b", re.IGNORECASE)
_TOPIC_WORD_RE = re.compile(
    r"\b(about|on|regarding|concerning|covering|related to|from|by)\b", re.IGNORECASE)


def catalog_question(query: str) -> bool:
    """Whether `query` asks what the library holds rather than what it says."""
    return bool(_CATALOG_QUESTION_RE.search(query or "")
                and not _CONTENT_QUESTION_RE.search(query or ""))


def catalog_topic(query: str) -> str | None:
    """The question itself to rank the catalog by, or None to list newest
    first when it names no topic ("What's in my library?")."""
    return query if _TOPIC_WORD_RE.search(query or "") else None


# Library mode uses source-aware deep retrieval — a smaller number of
# *sources* with full in-document context, instead of many disjoint chunks.
_LIBRARY_TOP_SOURCES = 6
_LIBRARY_MAX_CHARS = 12000
_CATALOG_LIMIT = 30
_LIBRARY_CANDIDATES = 80

# Pull URLs out of free-form queries so we can do exact-id lookups against
# stored sources alongside semantic retrieval. Trailing punctuation that's
# almost certainly not part of the URL is stripped after the match.
_URL_IN_QUERY_RE = re.compile(r"https?://[^\s<>\")']+", re.IGNORECASE)
_URL_TRAILING_PUNCT = '.,;:!?)]}>\'"`'

# Detect "title-shaped" phrases — quoted strings (straight or smart quotes)
# or long runs of capitalized words. Used to short-circuit retrieval when the
# user pastes a literal article title that BM25/vector retrieval would miss
# because the BM25 tsv only indexes body text.
_QUOTED_PHRASE_RE = re.compile(
    r'[“”"]([^“”"]{12,300})[“”"]'
)
_TITLE_STOPWORDS = {
    "of", "the", "to", "and", "in", "on", "for", "a", "an", "or",
    "from", "by", "as", "with", "vs", "at", "is", "are",
}
_WORD_RE = re.compile(r"[\w’'\-]+", re.UNICODE)

# Above this best-chunk score, the auto-search path puts library adjacent to
# the user message (model attends to it first) but still allows search to
# fire for time-sensitive queries.
_MEMORY_TRUST_SCORE = 0.60


# ── Request models ───────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str
    content: str | list

    def text(self) -> str:
        if isinstance(self.content, list):
            return " ".join(p.get("text", "") for p in self.content
                            if isinstance(p, dict) and p.get("type") == "text")
        return self.content


class ChatRequest(BaseModel):
    model: str = Field(default_factory=get_active_model)
    messages: list[Message]
    stream: bool = False
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    stop: list[str] | None = None
    system_prompt_key: str | None = None
    inject_system: bool = True
    stream_options: dict | None = None  # accepted, ignored (OpenAI compat)
    # Programmatic / structured-output controls. `search`/`memory` are None by
    # default (= fall back to the server's CFG defaults); set False to opt out
    # per request. `raw=True` is a shorthand hard opt-out of the gateway's
    # RAG/search/system-prompt behavior — a clean passthrough for apps that
    # need deterministic output. `response_format` mirrors the OpenAI field and
    # is translated to Ollama's native `format` (JSON mode / JSON schema).
    response_format: dict | None = None
    search: bool | None = None
    memory: bool | None = None
    raw: bool = False
    # False = read memory but never write it: skips storing the conversation
    # turn and ingesting web-search pages. For evals and batch callers whose
    # turns would otherwise be recalled as "memory" by later requests.
    store: bool = True
    # Native tool calling (agent.py): the model decides when to search. None
    # falls back to AGENT_TOOLS. Ignored with response_format or a /command.
    agent: bool | None = None
    # The caller's own tools (OpenAI shape), honoured only with raw=True. They are
    # never run here: the model's calls go back in `message.tool_calls`.
    tools: list[dict] | None = Field(default=None, max_length=64)
    # A saved skill to follow; "/name …" as the last message does the same.
    skill: str | None = Field(default=None, max_length=40)

    model_config = {"extra": "ignore"}

    @field_validator("max_tokens")
    @classmethod
    def clamp_max_tokens(cls, v: int) -> int:
        return min(v, CFG.max_tokens)


class ReasoningRequest(BaseModel):
    model: str = Field(default_factory=get_active_model)
    messages: list[Message]
    stream: bool = False
    system_prompt_key: str = "reasoning"
    temperature: float = Field(default=0.3, ge=0.0, le=1.0)
    # Reasoning tokens count against num_predict, so this budget must cover the
    # thinking phase *and* the answer. Defaults to CFG.reasoning_max_tokens
    # (REASONING_MAX_TOKENS), not the 4096 chat budget.
    max_tokens: int = Field(default_factory=lambda: CFG.reasoning_max_tokens)
    # Same per-request opt-outs as ChatRequest, but `search` is opt-IN here:
    # reasoning tokens are spent reconciling retrieved material, so an
    # irrelevant auto-search can exhaust the whole budget. Pass search=true to
    # enable it. Explicit /search and /x commands are unaffected either way.
    # `memory` (RAG recall) keeps the server default — it is far cheaper and is
    # usually the point of asking this gateway.
    search: bool | None = None
    memory: bool | None = None
    store: bool = True  # see ChatRequest.store

    model_config = {"extra": "ignore"}


class CompletionRequest(BaseModel):
    model: str = Field(default_factory=get_active_model)
    prompt: str
    system: str | None = None
    stream: bool = False
    temperature: float = 0.7
    max_tokens: int = 512

    model_config = {"extra": "ignore"}


class ConversationCreateRequest(BaseModel):
    name: str = "New Conversation"
    system_prompt_key: str = "default"
    custom_system_prompt: str | None = None


class ConversationMessageRequest(BaseModel):
    content: str
    # data:image/...;base64 URLs, for this message only (not stored)
    images: list[str] = Field(default_factory=list, max_length=images.MAX_IMAGES)
    model: str = Field(default_factory=get_active_model)
    temperature: float = 0.7
    max_tokens: int = 2048
    stream: bool = False


# ── Helpers ──────────────────────────────────────────────────────────────────
def _trim(text: str) -> str:
    if len(text) <= CFG.max_inject_chars:
        return text
    return text[:CFG.max_inject_chars] + "\n[... context trimmed ...]"


def _ollama_format(response_format: dict | None) -> str | dict | None:
    """Translate an OpenAI ``response_format`` into Ollama's ``format`` field.

    ``{"type": "json_object"}``                       -> ``"json"``
    ``{"type": "json_schema", "json_schema": {...}}`` -> the JSON-schema dict
    Anything else / ``None``                          -> ``None`` (no structured mode)
    """
    if not response_format:
        return None
    rf_type = response_format.get("type")
    if rf_type == "json_object":
        return "json"
    if rf_type == "json_schema":
        js = response_format.get("json_schema") or {}
        return js.get("schema") or "json"
    return None


def _urls_in_query(query: str) -> list[str]:
    if not query:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for raw in _URL_IN_QUERY_RE.findall(query):
        url = raw.rstrip(_URL_TRAILING_PUNCT)
        if url and url not in seen:
            seen.add(url)
            out.append(url)
    return out


def _extract_title_phrase(query: str) -> str | None:
    """Return a candidate article-title phrase if the query contains one.

    Matches:
      1. Anything inside straight or smart double quotes (12+ chars).
      2. A long run of Title-Cased words (≥4 capitalized tokens), allowing
         common stopwords ("of", "the", "to", …) to glue the run together.

    Returns ``None`` when the query has neither shape.
    """
    if not query:
        return None
    m = _QUOTED_PHRASE_RE.search(query)
    if m:
        phrase = m.group(1).strip()
        if len(phrase) >= 12:
            return phrase
    words = _WORD_RE.findall(query)
    best: list[str] = []
    cur: list[str] = []
    cur_caps = 0
    for w in words:
        if w[:1].isupper():
            cur.append(w)
            cur_caps += 1
        elif cur and w.lower() in _TITLE_STOPWORDS:
            cur.append(w)
        else:
            if cur_caps >= 4 and len(cur) > len(best):
                best = cur
            cur, cur_caps = [], 0
    if cur_caps >= 4 and len(cur) > len(best):
        best = cur
    if best:
        # Trim trailing stopwords so "Triangle To" doesn't end with "To".
        while best and best[-1].lower() in _TITLE_STOPWORDS:
            best.pop()
        if len(best) >= 4:
            return " ".join(best)
    return None


def _merge_url_matches(chunks: list[dict], url_matches: list[dict]) -> list[dict]:
    """Prepend exact-URL matches to chunks, dedup by identifier, cap to
    ``_LIBRARY_TOP_SOURCES`` so the prompt doesn't blow past its budget."""
    if not url_matches:
        return chunks
    out: list[dict] = list(url_matches)
    seen_ids = {c.get("identifier") for c in url_matches if c.get("identifier")}
    for c in chunks:
        if c.get("identifier") in seen_ids:
            continue
        out.append(c)
        if len(out) >= _LIBRARY_TOP_SOURCES:
            break
    return out


def _parse_command(raw: str) -> tuple[str, str | None, str]:
    """Return (cleaned_query, command, raw_query).

    command in {None, 'search', 'x', 'library'}. ``/library`` and ``/lib``
    scope retrieval to the local Chroma knowledge collection and skip web
    search entirely.
    """
    low = raw.lower()
    if low.startswith("/x "):
        return raw[3:].strip(), "x", raw
    if low.startswith("/search "):
        return raw[8:].strip(), "search", raw
    if low.startswith("/library "):
        return raw[9:].strip(), "library", raw
    if low.startswith("/lib "):
        return raw[5:].strip(), "library", raw
    return raw, None, raw


def _request_images(messages: list[Message]) -> list[str]:
    """The most recent user message's attached images, prepared for the model."""
    for m in reversed(messages):
        if m.role == "user" and (urls := images.from_content(m.content)):
            try:
                return images.prepare_all(urls)
            except images.ImageError as e:
                raise HTTPException(422, str(e)) from None
    return []


def _inject_messages(messages: list[Message], system_key: str | None,
                     search_capable: bool) -> list[dict]:
    msgs = [{"role": m.role, "content": m.text()} for m in messages]
    if not any(m["role"] == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": build_system(system_key, search_capable)})
    return msgs


def _add_search_capability(messages: list[dict]) -> list[dict]:
    return [
        {**m, "content": m["content"] + SEARCH_ADDENDUM}
        if m["role"] == "system" else m
        for m in messages
    ]


def _strip_search_capability(messages: list[dict]) -> list[dict]:
    return [
        {**m, "content": m["content"].replace(SEARCH_ADDENDUM, "")}
        if m["role"] == "system" else m
        for m in messages
    ]


def _library_block_prompt(memory_block: str, *, primary: bool) -> str:
    """Render the [RELEVANT CONTEXT FROM YOUR LIBRARY] user-message body.

    When ``primary`` is True the preamble matches the strict, citation-heavy
    style we use for live search so the model doesn't quietly defer to its
    training data instead of the saved corpus, AND we trust the caller's
    ``mem.build_context_block`` budget (no extra ``_trim``) so deep bundles
    aren't truncated below their intended size.

    A catalog (`mem.catalog_block`) gets its own preamble: the passage rules
    ("the closest match is [L#]") had the model suggest a cookbook might be
    "cataloged under a different title" in a list of every upload.
    """
    if memory_block.startswith("LIBRARY CATALOG"):
        return (
            "THE USER'S LIBRARY CATALOG — the complete list of the files and notes "
            "the user uploaded. Answer from it: name each source that matches the "
            "question with its [L#] marker and what its summary says it is about. "
            "If none matches, say plainly that none does. Never suggest a source "
            "might exist under another title: this list is everything.\n\n"
        ) + memory_block
    if primary:
        head = (
            "RELEVANT CONTEXT FROM THE USER'S LIBRARY — documents and pages the user "
            "explicitly saved or crawled into local storage. The user is asking about "
            "their own library; this is the AUTHORITATIVE source for answering and it "
            "supersedes your training data on these topics.\n\n"
            "Each [L#] block below is ONE source from the library. Its title and source "
            "URL appear at the top of the block; the body is matched passages from that "
            "document reassembled in order ([…] marks an in-document gap). Each [L#] is "
            "a DIFFERENT source — never describe two markers as 'the same page'.\n\n"
            "If the block starts with a 'QUERY TOPICS' coverage notice, READ IT FIRST. "
            "It tells you, ground-truth, which [L#] blocks contain all the topics the "
            "user asked about, which contain only one, and which contain none. You must "
            "obey that notice when reasoning about what the library actually covers. "
            "It is for you: never quote or mention the notice, its topic list or "
            "'NONE' in your answer.\n\n"
            "STRICT RULES — follow these exactly:\n"
            "1. Cite library sources inline using their bracket marker — e.g. [L1], [L2]. "
            "The marker appears at the start of each block below; use it like footnotes.\n"
            "2. PREFER QUOTING. When the user asks for a specific name, date, claim, or "
            "passage, copy the wording verbatim from the relevant block.\n"
            "3. If the user is asking whether a specific page or document IS in their "
            "library: answer yes or no first using the SOURCE URLs/titles in the block "
            "headers (a URL match in a header is conclusive). Then briefly summarize "
            "the SUBSTANTIVE content of that source — the actual subjects, names, and "
            "claims it covers — NOT site-wide boilerplate (footers, sticky disclaimers, "
            "navigation lists, generic 'about this report' notices).\n"
            "4. CONNECTION QUESTIONS — when the user asks about the relationship "
            "between two or more topics ('what does X have to do with Y', 'X and Y', "
            "'how is X connected to Y'): you may ONLY claim a connection exists if you "
            "can quote a passage from a single [L#] block that mentions BOTH topics by "
            "name. Listing facts about X alone — even from many sources — is NOT an "
            "answer. If the QUERY TOPICS notice says 'All topics present in: NONE', "
            "or if you cannot find such a passage, say plainly: 'Your library does not "
            "appear to connect [X] and [Y] — [X] is mentioned in [L#] (e.g. \"...\"), "
            "and [Y] is mentioned in [L#] (e.g. \"...\"), but no saved page links them.' "
            "Do not invent a connection. Do not pad with unrelated quotes.\n"
            "5. If the specific answer is NOT present in the library blocks below, say so "
            "explicitly: 'Your library does not contain a direct answer — the closest match "
            "is [L#]: ...'. Do NOT silently fall back to training data.\n"
            "6. If multiple library entries conflict, present both with their [L#] citations.\n"
            "7. Maintain continuity with the conversation above — if the user has been "
            "discussing a topic and now references a saved page, surface the parts of that "
            "page that connect to the ongoing thread.\n\n"
        )
        return head + memory_block  # build_context_block already enforced budget
    head = (
        "[RELEVANT CONTEXT FROM YOUR LIBRARY — these are documents the user has "
        "explicitly saved. When the user asks about a specific document by name, "
        "this is your primary source — quote and cite from it using the [L#] "
        "marker at the start of each block. Maintain continuity with the "
        "conversation above.]\n"
    )
    return head + _trim(memory_block)


def _inject_context(messages: list[dict], *, search_block: str | None,
                    memory_block: str | None,
                    library_primary: bool = False,
                    memory_first: bool = False) -> list[dict]:
    """Inject memory and search blocks before the final user message.

    Both blocks are inserted at index -1, so the second insert ends up
    adjacent to the user message. Whichever block is "primary" is inserted
    LAST so it lands closest to the user's question — models attend more
    strongly to recency, and proximity matters when blocks compete.

    library_primary=True suppresses the search block entirely (caller has
    already decided this is a library-only request) and uses the strict
    library preamble.

    memory_first=True puts the library block closer to the user message
    even when web search also fires — used when memory has a strong hit so
    the saved corpus isn't drowned out by the (larger) search instructions.
    """
    out = list(messages)
    library_ack = "Reviewed the relevant library content. I'll cite [L#] for every fact and quote verbatim where possible."
    search_ack = "Understood. I'll cite [W#]/[X#]/[A#] for every fact, quote exact figures from the results, and explicitly say so if the specific answer isn't present."

    def insert_library() -> None:
        if not memory_block:
            return
        out.insert(-1, {"role": "user",
                        "content": _library_block_prompt(memory_block, primary=library_primary)})
        out.insert(-1, {"role": "assistant", "content": library_ack})

    def insert_search() -> None:
        if not search_block:
            return
        out.insert(-1, {"role": "user", "content": _search_block_prompt(search_block)})
        out.insert(-1, {"role": "assistant", "content": search_ack})

    if library_primary:
        # Pure-library mode: caller passed search_block=None, but guard anyway.
        insert_library()
        return out

    if memory_block and not search_block:
        insert_library()
    elif search_block and not memory_block:
        insert_search()
    elif memory_block and search_block:
        # When memory has a strong hit, swap the order so the library lands
        # adjacent to the user message; otherwise keep search-adjacent
        # (the legacy behavior for ambiguous queries).
        if memory_first:
            insert_search()
            insert_library()
        else:
            insert_library()
            insert_search()
    return out


def _relevant(chunks: list[dict], query: str) -> list[dict]:
    """Auto-recall gate (see memory.filter_relevant). Library mode and exact
    title/URL matches bypass it — the user pointed at those explicitly."""
    return mem.filter_relevant(chunks, query, min_score=CFG.memory_min_score)


async def _retrieval_query(history: list[dict], query: str, *,
                           enabled: bool) -> str:
    """Standalone form of a follow-up for retrieval/search (see rewrite.py).

    The model still answers the user's original words; only memory recall, the
    search router and web search use the rewrite.
    """
    if not enabled:
        return query
    return await rewrite.rewrite_query(history, query)


async def _x_or_web(query: str, *, store: bool) -> dict:
    """X search; if X is unavailable, search the web instead and say so.

    Without this the model got no context at all and described what "people on
    X are saying" from training data.
    """
    result = await x_search.search_x_and_ingest(query, store_memory=store)
    error = result.get("error")
    if not error:
        return result
    web = await search.search_and_ingest(query, store_memory=store, include_x=False)
    note = (f"X SEARCH UNAVAILABLE: {error}\nThe user has been told. "
            "Do not describe what people on X are saying.")
    text = web.get("context_text") or ""
    if text:
        note += " The results below are from the web, not X."
    return {**web, "x_error": error, "context_text": f"{note}\n\n{text}".strip()}


def _x_notice(search_result: dict | None) -> str:
    """What the reader must see when X gave nothing and the web was searched instead."""
    error = (search_result or {}).get("x_error")
    if not error:
        return ""
    error = error.rstrip(" .") + "."
    return f"**This answer has no X posts.** {error} Web results were used instead.\n\n"


def _with_x_notice(data: dict, search_result: dict | None, *, fmt=None) -> dict:
    """Put the notice above the answer. Done here because the model, told to say
    so, still presented web results as what people on X were saying. Structured
    output is left alone; those callers get `web_search.x_error`."""
    msg = data.get("message") or {}
    notice = _x_notice(search_result)
    if not notice or fmt is not None or not (msg.get("content") or "").strip():
        return data
    return {**data, "message": {**msg, "content": notice + msg["content"]}}


async def _resolve_context(query: str, command: str | None,
                           stream: bool, allow_two_pass: bool, *,
                           use_search: bool, use_memory: bool,
                           store: bool = True, saved_only: bool = False,
                           document: str | None = None
                           ) -> tuple[dict | None, list[dict], bool, list[str], str | None]:
    """Run memory retrieval + optional search up-front.

    Returns ``(search_result_or_None, memory_chunks, should_two_pass,
    intent_signals, resolved_command)``. ``resolved_command`` is the command
    after intent promotion ("library" | "search" | "x" | None) so the caller
    can render the right context block.
    """
    intent_signals: list[str] = []
    if not use_memory:
        return None, [], allow_two_pass, intent_signals, command

    # A chat opened on an uploaded document sees only its first part; the
    # whole of it is in the library. Answer from its best passages, as
    # library mode, unless the user typed a command.
    if document and not command and query:
        bundle = await mem.retrieve_in_source(query, document,
                                              max_chars=_LIBRARY_MAX_CHARS)
        if bundle:
            intent_signals.append("document_chat")
            return None, [bundle], False, intent_signals, "library"

    urls = _urls_in_query(query)

    # Library intent — explicit command, or natural-language phrasing like
    # "what does my library say about X". Promote either to library mode so
    # we skip web search entirely and pull a wider slice of the knowledge
    # collection. A query that contains a URL plus library phrasing ("is
    # this in my library?", "in my library https://…") is also routed here
    # so we look up the page directly instead of running a semantic search
    # whose top hits will be sitewide boilerplate.
    if not command and query and _LIBRARY_INTENT_RE.search(query):
        command = "library"
        intent_signals.append("library_phrase")
        log.info("intent: routing to /library (phrase match)")

    # Title-lookup short-circuit — applies to BOTH library and auto modes.
    # When the query quotes or capitalizes a literal article title, look it
    # up by title before semantic retrieval so we don't ride BM25 noise on
    # incidental keywords (e.g. "cheese" in a metaphorical headline pulling
    # dairy articles to the top).
    title_matches: list[dict] = []
    title_phrase = _extract_title_phrase(query) if query else None
    if title_phrase:
        try:
            title_matches = await mem.lookup_by_title(
                title_phrase,
                max_chars=_LIBRARY_MAX_CHARS // 2,
                limit=2,
            )
        except Exception as e:
            log.warning("title lookup failed: %s", e)
            title_matches = []
        if title_matches:
            intent_signals.append("title_match")
            log.info("intent: title-lookup hit on %r (%d sources)",
                     title_phrase[:80], len(title_matches))
            # A direct title hit is library-ish by nature: route to library
            # mode so the strict "answer from saved corpus" prompt fires and
            # web-search is skipped.
            if not command:
                command = "library"
                intent_signals.append("library_via_title")

    if (command == "library" and query and not urls and not title_matches
            and catalog_question(query)):
        topic = catalog_topic(query)
        found = await mem.catalog(topic, limit=_CATALOG_LIMIT)
        if found.get("entries"):
            intent_signals.append("library_catalog")
            return None, mem.catalog_chunks(found, topic), False, intent_signals, command

    if command == "library":
        chunks: list[dict] = []
        url_matches: list[dict] = []
        if urls:
            for u in urls:
                hit = await mem.lookup_by_identifier(u, max_chars=_LIBRARY_MAX_CHARS // 2)
                if hit:
                    url_matches.append(hit)
            if url_matches:
                intent_signals.append("library_url_match")
        if query:
            chunks = await mem.retrieve_deep(
                query,
                top_sources=_LIBRARY_TOP_SOURCES,
                max_chars=_LIBRARY_MAX_CHARS,
                candidate_chunks=_LIBRARY_CANDIDATES,
            )
        chunks = _merge_url_matches(chunks, url_matches)
        chunks = _merge_url_matches(chunks, title_matches)
        return None, chunks, False, intent_signals, command

    chunks = (_relevant(await mem.retrieve(query, saved_only=saved_only), query)
              if query else [])
    if title_matches:
        seen_ids = {c.get("identifier") for c in title_matches if c.get("identifier")}
        chunks = title_matches + [c for c in chunks
                                  if c.get("identifier") not in seen_ids]
    search_result = None
    two_pass = allow_two_pass

    # Promote deterministic intent into a command when the user didn't type one.
    if not command and query and use_search:
        intent = search.detect_intent(query)
        intent_signals = intent.get("signals", []) or []
        if intent.get("force_x") and CFG.x_search_enabled:
            command = "x"
            log.info("intent: routing to /x (signals=%s)", intent_signals)
        elif intent.get("force_search"):
            command = "search"
            log.info("intent: forcing /search (signals=%s)", intent_signals)

    if command == "x":
        search_result = await _x_or_web(query, store=store)
        two_pass = False
    elif command == "search":
        search_result = await search.search_and_ingest(query, store_memory=store)
        two_pass = False
    elif stream and use_search:
        if await search.should_auto_search(chunks, query):
            search_result = await search.search_and_ingest(query, store_memory=store)
            if search_result.get("stored", 0) > 0:
                chunks = _relevant(await mem.retrieve(query), query)
            two_pass = False
    elif use_search and await search.should_auto_search(chunks, query):
        search_result = await search.search_and_ingest(query, store_memory=store)
        if search_result.get("stored", 0) > 0:
            chunks = _relevant(await mem.retrieve(query), query)
        two_pass = False

    return search_result, chunks, two_pass, intent_signals, command


async def _two_pass_chat(messages: list[dict], model: str, temperature: float,
                         max_tokens: int, top_p: float, stop: list | None,
                         *, thinking: bool = False, store: bool = True,
                         timeout: float = 180.0) -> tuple[dict, dict | None]:
    """Let the model request a web search, then answer with the results.

    `thinking` is threaded into every pass, not just the final one: the first
    pass doubles as the answer whenever the model does *not* ask to search, so
    skipping it there would silently drop reasoning on the common path. Callers
    that do not reason leave it False and are unaffected.
    """
    payload = oll.build_payload(messages, model, temperature=temperature,
                                max_tokens=max_tokens, top_p=top_p, stop=stop,
                                thinking=thinking)
    data = await oll.chat(payload, timeout=timeout)
    content = (data.get("message", {}) or {}).get("content", "") or ""
    content = content.strip()

    m = _SEARCH_REQUEST_RE.search(content)
    if not m:
        return data, None
    query = m.group(1).strip()
    result = await search.search_and_ingest(query, store_memory=store)
    if result.get("error") or not result.get("context_text"):
        retry = oll.build_payload(_strip_search_capability(messages), model,
                                  temperature=temperature, max_tokens=max_tokens,
                                  top_p=top_p, stop=stop, thinking=thinking)
        return await oll.chat(retry, timeout=timeout), None

    follow = messages + [
        {"role": "assistant", "content": content},
        {"role": "user", "content": result["context_text"]},
    ]
    payload2 = oll.build_payload(follow, model, temperature=temperature,
                                 max_tokens=max_tokens, top_p=top_p, stop=stop,
                                 thinking=thinking)
    return await oll.chat(payload2, timeout=timeout), result


def _search_summary(search_result: dict | None, command: str | None,
                    intent_signals: list[str] | None = None) -> dict | None:
    if not search_result:
        return None
    return {
        "triggered": True,
        "forced": command in ("search", "x"),
        "query": search_result.get("query"),
        "stored": search_result.get("stored", 0),
        "source": search_result.get("source", "unknown"),
        **({"x_error": search_result["x_error"]} if search_result.get("x_error") else {}),
        "retrieved_at": search_result.get("retrieved_at", ""),
        "results": search_result.get("results", []),
        "intent_signals": intent_signals or [],
    }


def _new_message_id() -> str:
    return f"msg_{uuid.uuid4().hex[:12]}"


def _memory_summary(chunks: list[dict] | None, command: str | None) -> dict | None:
    """Compact summary of which library entries fed the answer.

    Surfaces the [L#] marker, title, and source URL so the SPA can show a
    "Memory · N chunks" badge and (later) a side rail for library hits.
    """
    if not chunks:
        return None
    return {
        "used": len(chunks),
        "mode": "library" if command == "library" else "auto",
        "best_score": max((c.get("score", 0) for c in chunks), default=0),
        "items": [
            {
                "marker": f"L{i}",
                "title": c.get("title") or "",
                "identifier": c.get("identifier") or "",
                "score": c.get("score", 0),
                "source_type": c.get("source_type") or "",
            }
            for i, c in enumerate(chunks, 1)
        ],
    }


async def _stream_with_summary(payload: dict, *, search_result: dict | None,
                               command: str | None, message_id: str,
                               intent_signals: list[str] | None = None,
                               memory_chunks: list[dict] | None = None,
                               retrieval_query: str | None = None,
                               on_token=None, timeout: float = 180.0):
    """Yield Ollama SSE chunks. Emits llm.message_id first, then content,
    then llm.memory + llm.web_search summaries (if any) just before [DONE]."""
    search_sum = _search_summary(search_result, command, intent_signals)
    mem_sum = _memory_summary(memory_chunks, command)
    yield f"event: llm.message_id\ndata: {json.dumps({'id': message_id})}\n\n"
    if retrieval_query:
        yield f"event: llm.retrieval_query\ndata: {json.dumps({'query': retrieval_query})}\n\n"
    if mem_sum:
        yield f"event: llm.memory\ndata: {json.dumps(mem_sum)}\n\n"
    notice = "" if payload.get("format") else _x_notice(search_result)
    record = on_token
    if notice:
        yield oll._sse(f"chatcmpl-{uuid.uuid4().hex[:8]}", payload["model"],
                       delta=notice, done=False)
        if on_token:
            pending = [notice]  # recorded with the first real token, never alone

            def record(token: str) -> None:
                if pending:
                    on_token(pending.pop())
                on_token(token)
    saw_done = False
    async for chunk in oll.stream_chat(payload, on_token=record, timeout=timeout):
        if chunk.startswith("data: [DONE]"):
            saw_done = True
            if search_sum:
                yield f"event: llm.web_search\ndata: {json.dumps(search_sum)}\n\n"
            yield chunk
        else:
            yield chunk
    if not saw_done and search_sum:
        yield f"event: llm.web_search\ndata: {json.dumps(search_sum)}\n\n"


# ── Agent (native tool calling) ──────────────────────────────────────────────
def _with_tool_guidance(messages: list[dict]) -> list[dict]:
    return [{**m, "content": m["content"] + agent.TOOL_GUIDANCE}
            if m["role"] == "system" else m for m in messages]


async def _agent_completion(req: ChatRequest, clean: str, retrieval_query: str, *,
                            use_search: bool, use_memory: bool,
                            skill: dict | None = None, pictures: list[str] | None = None):
    """/v1/chat/completions via the tool-calling loop (see agent.py).

    Memory is still pre-fetched (relevance-gated, with library-intent and
    title lookups) so strong hits cost no round-trip; web search happens only
    when the model calls it. Library mode keeps its strict no-web behavior.
    """
    _, chunks, _, intent_signals, command = await _resolve_context(
        retrieval_query, None, req.stream, False,
        use_search=False, use_memory=use_memory, store=req.store, saved_only=True,
    )
    library_primary = command == "library"
    if not library_primary:
        # Search-ingested pages and past chat turns are snapshots: pre-fetched,
        # they crowd out a fresh search ("v0.32.0, per your library"). Keep only
        # what the user saved; the model can still reach the rest via
        # library_search. Library mode (explicit) keeps everything.
        chunks = [c for c in chunks if mem.is_user_saved(c)]
    library_tool = use_memory
    if pictures and not images.WANTS_WEB.search(clean):
        use_search = False  # a question about the picture itself
    if pictures and not _LIBRARY_INTENT_RE.search(clean):
        library_tool = False  # it searched the library for "What is the total?"
    tools = [] if library_primary else agent.tools_for(web=use_search, library=library_tool)
    trace = agent.Trace()
    memory_block = None
    if chunks:
        mem_chars = _LIBRARY_MAX_CHARS if library_primary else 3000
        trace.add_library_sources(chunks)  # before renumber, like library_search
        memory_block = trace.renumber(
            mem.build_context_block(chunks, max_chars=mem_chars, query=retrieval_query))
    # Deterministic freshness phrasing ("today", "latest", "price of") still
    # forces a search up front: the model will otherwise happily answer a
    # price question from a stale saved page. Only the LLM router is dropped.
    search_block = None
    if use_search and not library_primary:
        intent = search.detect_intent(retrieval_query)
        if intent.get("force_search"):
            intent_signals = intent.get("signals", []) or []
        elif get_search_always():
            intent_signals = ["search_always"]
        if intent.get("force_search") or get_search_always():
            search_block = await agent.prefetch_web(retrieval_query, trace,
                                                    store=req.store)
    messages = _inject_messages(req.messages, req.system_prompt_key, search_capable=False)
    if tools:
        messages = _with_tool_guidance(messages)
    messages = images.attach(skills.apply(messages, skill), pictures or [])
    best_score = max((c.get("score", 0) for c in chunks), default=0)
    messages = _inject_context(messages, search_block=search_block,
                               memory_block=memory_block,
                               library_primary=library_primary,
                               memory_first=best_score >= _MEMORY_TRUST_SCORE)
    base = oll.build_payload(messages, req.model, temperature=req.temperature,
                             max_tokens=req.max_tokens, top_p=req.top_p, stop=req.stop)
    message_id = _new_message_id()

    def remember(reply: str) -> None:
        if req.store and use_memory and reply.strip():
            asyncio.create_task(mem.store_conversation_turn(
                conv_id=f"chat_{int(time.time())}",
                conv_name=f"Chat ({req.system_prompt_key or 'default'})",
                user_msg=clean, assistant_msg=reply, message_id=message_id,
            ))

    def summaries() -> dict:
        out: dict = {"message_id": message_id,
                     "agent": {"rounds": trace.rounds, "tool_calls": trace.calls}}
        if trace.repair:
            out["agent"]["citation_repair"] = trace.repair
        if retrieval_query != clean:
            out["retrieval_query"] = retrieval_query
        if ws := trace.web_summary():
            out["web_search"] = {**ws, "intent_signals": intent_signals}
        if ms := _memory_summary(chunks + trace.library_chunks, command):
            out["memory"] = ms
            out["memory_used"] = ms["used"]
        return out

    if req.stream:
        return StreamingResponse(
            _agent_sse(messages, base, tools, trace, store=req.store,
                       message_id=message_id, summaries=summaries, remember=remember),
            media_type="text/event-stream")
    try:
        data, trace = await agent.run(messages, base, tools, store=req.store, trace=trace)
    except Exception as e:
        metrics["total_errors"] += 1
        log.exception("agent completion failed")
        raise HTTPException(status_code=500, detail=str(e))
    metrics["total_tokens_generated"] += data.get("eval_count", 0)
    remember((data.get("message") or {}).get("content", "") or "")
    return oll.completion_envelope(data, req.model, extra=summaries())


def _event(name: str, payload: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n"


async def _agent_sse(messages: list[dict], base: dict, tools: list[dict],
                     trace: agent.Trace, *, store: bool, message_id: str,
                     summaries, remember):
    """SSE for the agent loop: tokens stream live, each tool call is announced
    as `event: llm.tool_call`, and metadata events follow the answer."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    model = base["model"]
    buf: list[str] = []
    yield _event("llm.message_id", {"id": message_id})
    if rq := summaries().get("retrieval_query"):
        yield _event("llm.retrieval_query", {"query": rq})
    try:
        async for ev in agent.stream(messages, base, tools, store=store,
                                     trace=trace, on_token=buf.append):
            if ev["type"] == "content":
                yield oll._sse(chunk_id, model, delta=ev["text"], done=False)
            elif ev["type"] == "tool_call":
                yield _event("llm.tool_call", {"name": ev["name"], "query": ev["query"]})
            elif ev["type"] == "replace":
                # Tokens already went out; the client swaps in the corrected
                # answer, and it is what gets remembered.
                buf[:] = [ev["text"]]
                yield _event("llm.replace", {"content": ev["text"],
                                             "reason": "citation_repair",
                                             "kind": ev["kind"],
                                             "invalid": ev["invalid"]})
    except Exception as e:
        metrics["total_errors"] += 1
        log.exception("agent stream failed")
        yield oll._sse(chunk_id, model, delta=f"[Error: {e}]", done=False)
    meta = summaries()
    if "memory" in meta:
        yield _event("llm.memory", meta["memory"])
    if "web_search" in meta:
        yield _event("llm.web_search", meta["web_search"])
    yield _event("llm.agent", meta["agent"])
    yield oll._sse(chunk_id, model, delta="", done=True)
    yield "data: [DONE]\n\n"
    remember("".join(buf))


# ── Caller's own tools ───────────────────────────────────────────────────────
async def _client_tools_completion(req: ChatRequest) -> dict:
    """raw=True with `tools`: one model call, no memory, search or commands."""
    if req.stream:
        raise HTTPException(422, "tools with raw=true can't be streamed.")
    messages = [{"role": m.role, "content": m.text()} for m in req.messages]
    payload = oll.build_payload(messages, req.model, temperature=req.temperature,
                                max_tokens=req.max_tokens, top_p=req.top_p, stop=req.stop)
    try:
        data = await oll.chat({**payload, "tools": req.tools})
    except Exception as e:
        metrics["total_errors"] += 1
        log.exception("client tools completion failed")
        raise HTTPException(status_code=500, detail=str(e))
    metrics["total_tokens_generated"] += data.get("eval_count", 0)
    out = oll.completion_envelope(data, req.model, extra={"message_id": _new_message_id()})
    calls = oll.openai_tool_calls(data)
    if calls:
        choice = out["choices"][0]
        choice["message"]["tool_calls"] = calls
        if choice["finish_reason"] == "stop":
            choice["finish_reason"] = "tool_calls"
    return out


# ── Endpoints ────────────────────────────────────────────────────────────────
@router.post("/chat/completions")
async def chat_completions(req: ChatRequest):
    metrics["total_requests"] += 1
    if req.raw and req.tools:
        return await _client_tools_completion(req)

    # Per-request overrides for programmatic / structured-output callers.
    # None -> fall back to the server's CFG default; raw=True is a hard opt-out
    # of the gateway's RAG/search/system-prompt behavior (clean passthrough).
    use_search = CFG.search_enabled if req.search is None else req.search
    use_memory = CFG.memory_enabled if req.memory is None else req.memory
    inject_system = req.inject_system
    if req.raw:
        use_search = use_memory = inject_system = False
    fmt = _ollama_format(req.response_format)

    pictures = _request_images(req.messages)
    raw_query = req.messages[-1].text() if req.messages else ""
    if pictures and not raw_query.strip():
        raw_query = images.DEFAULT_QUESTION
    skill = None
    if inject_system:
        raw_query, skill = skills.split(raw_query)
        if skill:
            req.messages[-1] = Message(role="user", content=raw_query)
        elif req.skill and (skill := skills.get(req.skill)) is None:
            raise HTTPException(404, "skill not found")
    clean, command, _ = _parse_command(raw_query)
    if command:
        req.messages[-1] = Message(role="user", content=clean)

    # Structured output and the search "two-pass" sentinel are incompatible
    # (forced JSON can't emit the [SEARCH:…] marker), so disable two-pass when
    # a response_format is requested.
    allow_two_pass = (
        use_search and inject_system
        and not req.stream and not command
        and req.response_format is None
    )
    retrieval_query = await _retrieval_query(
        [m.model_dump() for m in req.messages[:-1]], clean,
        enabled=use_search or use_memory,
    )
    use_agent = (
        (CFG.agent_tools if req.agent is None else req.agent)
        and (use_search or use_memory) and inject_system
        and not command and req.response_format is None
    )
    if use_agent:
        return await _agent_completion(req, clean, retrieval_query,
                                       use_search=use_search, use_memory=use_memory,
                                       skill=skill, pictures=pictures)
    search_result, chunks, two_pass, intent_signals, command = await _resolve_context(
        retrieval_query, command, req.stream, allow_two_pass,
        use_search=use_search, use_memory=use_memory, store=req.store,
    )

    messages = (
        _inject_messages(req.messages, req.system_prompt_key, search_capable=False)
        if inject_system else [{"role": m.role, "content": m.text()} for m in req.messages]
    )
    messages = images.attach(skills.apply(messages, skill), pictures)

    library_primary = command == "library"
    # When the user explicitly typed /search or /x, the *fresh* results are
    # the answer they want — suppress the [L#] memory block. Prior searches
    # are stored to memory as side-effects, and re-injecting them as
    # "library context" both dilutes the model's attention and conflicts
    # with the strict search-extraction prompt.
    search_primary = command in ("search", "x")
    best_score = max((c.get("score", 0) for c in chunks), default=0)
    memory_first = best_score >= _MEMORY_TRUST_SCORE
    mem_chars = _LIBRARY_MAX_CHARS if library_primary else 3000
    search_block = search_result["context_text"] if search_result and search_result.get("context_text") else None
    memory_block = (
        None if search_primary
        else (mem.build_context_block(chunks, max_chars=mem_chars, query=retrieval_query)
              if chunks else None)
    )
    messages = _inject_context(
        messages,
        search_block=None if library_primary else search_block,
        memory_block=memory_block,
        library_primary=library_primary,
        memory_first=memory_first,
    )

    final_messages = _add_search_capability(messages) if two_pass else messages

    payload = oll.build_payload(final_messages, req.model,
                                temperature=req.temperature, max_tokens=req.max_tokens,
                                top_p=req.top_p, stop=req.stop, stream=req.stream,
                                fmt=fmt)
    message_id = _new_message_id()
    if req.stream:
        async def gen():
            buf: list[str] = []
            async for chunk in _stream_with_summary(
                payload, search_result=search_result, command=command,
                message_id=message_id, intent_signals=intent_signals,
                retrieval_query=retrieval_query if retrieval_query != clean else None,
                memory_chunks=chunks, on_token=buf.append,
            ):
                yield chunk
            reply_text = "".join(buf)
            if req.store and use_memory and inject_system and req.messages:
                asyncio.create_task(mem.store_conversation_turn(
                    conv_id=f"chat_{int(time.time())}",
                    conv_name=f"Chat ({req.system_prompt_key or 'default'})",
                    user_msg=clean, assistant_msg=reply_text,
                    message_id=message_id,
                ))
        return StreamingResponse(gen(), media_type="text/event-stream")

    try:
        if two_pass:
            data, search_result = await _two_pass_chat(
                final_messages, req.model, req.temperature, req.max_tokens,
                req.top_p, req.stop, store=req.store,
            )
        else:
            data = await oll.chat(payload)
        data = _with_x_notice(data, search_result, fmt=fmt)
        reply = data.get("message", {}).get("content", "")
        metrics["total_tokens_generated"] += data.get("eval_count", 0)
        if req.store and use_memory and inject_system and req.messages:
            asyncio.create_task(mem.store_conversation_turn(
                conv_id=f"chat_{int(time.time())}",
                conv_name=f"Chat ({req.system_prompt_key or 'default'})",
                user_msg=clean, assistant_msg=reply,
                message_id=message_id,
            ))
        extra: dict = {"message_id": message_id}
        if retrieval_query != clean:
            extra["retrieval_query"] = retrieval_query
        ws_summary = _search_summary(search_result, command, intent_signals)
        if ws_summary:
            extra["web_search"] = ws_summary
        mem_summary = _memory_summary(chunks, command)
        if mem_summary:
            extra["memory"] = mem_summary
            extra["memory_used"] = mem_summary["used"]
        return oll.completion_envelope(data, req.model, extra=extra)
    except Exception as e:
        metrics["total_errors"] += 1
        log.exception("chat completion failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/reasoning")
async def reasoning(req: ReasoningRequest):
    metrics["total_requests"] += 1
    metrics["reasoning_requests"] += 1
    if any(images.from_content(m.content) for m in req.messages):
        raise HTTPException(422, "Images aren't supported in reasoning mode. Ask without it.")
    raw_query = req.messages[-1].text() if req.messages else ""
    clean, command, _ = _parse_command(raw_query)
    if command:
        req.messages[-1] = Message(role="user", content=clean)

    # Auto web-search defaults OFF for reasoning (unlike /chat/completions,
    # where it defaults to CFG.search_enabled): injected results are the main
    # budget sink for a thinking model. Explicit /search and /x commands still
    # run — they bypass this flag inside _resolve_context.
    use_search = CFG.search_enabled and req.search is True
    # A per-request opt-in can never re-enable memory the server disabled.
    use_memory = CFG.memory_enabled and (req.memory is None or req.memory)
    allow_two_pass = use_search and not req.stream and not command
    retrieval_query = await _retrieval_query(
        [m.model_dump() for m in req.messages[:-1]], clean,
        enabled=use_search or use_memory,
    )
    search_result, chunks, two_pass, intent_signals, command = await _resolve_context(
        retrieval_query, command, req.stream, allow_two_pass,
        use_search=use_search, use_memory=use_memory, store=req.store,
    )

    messages = _inject_messages(req.messages, req.system_prompt_key, search_capable=False)
    library_primary = command == "library"
    search_primary = command in ("search", "x")
    best_score = max((c.get("score", 0) for c in chunks), default=0)
    memory_first = best_score >= _MEMORY_TRUST_SCORE
    mem_chars = _LIBRARY_MAX_CHARS if library_primary else 4000
    search_block = search_result["context_text"] if search_result and search_result.get("context_text") else None
    memory_block = (
        None if search_primary
        else (mem.build_context_block(chunks, max_chars=mem_chars, query=retrieval_query)
              if chunks else None)
    )
    messages = _inject_context(
        messages,
        search_block=None if library_primary else search_block,
        memory_block=memory_block,
        library_primary=library_primary,
        memory_first=memory_first,
    )

    final_messages = _add_search_capability(messages) if two_pass else messages
    reasoning_budget = max(req.max_tokens, CFG.reasoning_max_tokens)
    payload = oll.build_payload(final_messages, req.model,
                                temperature=req.temperature, max_tokens=reasoning_budget,
                                top_p=0.95, stream=req.stream, thinking=True)
    message_id = _new_message_id()
    if req.stream:
        async def gen():
            buf: list[str] = []
            async for chunk in _stream_with_summary(
                payload, search_result=search_result, command=command,
                message_id=message_id, intent_signals=intent_signals,
                retrieval_query=retrieval_query if retrieval_query != clean else None,
                memory_chunks=chunks, on_token=buf.append,
                timeout=CFG.reasoning_timeout_s,
            ):
                yield chunk
            reply_text = "".join(buf)
            # An empty reply (budget consumed by reasoning) must not be written
            # back into RAG memory — it would poison later retrievals.
            if req.store and use_memory and req.messages and reply_text.strip():
                asyncio.create_task(mem.store_conversation_turn(
                    conv_id=f"reasoning_{int(time.time())}",
                    conv_name=f"Reasoning ({req.system_prompt_key})",
                    user_msg=clean, assistant_msg=reply_text,
                    message_id=message_id,
                ))
        return StreamingResponse(gen(), media_type="text/event-stream")
    try:
        if two_pass:
            data, search_result = await _two_pass_chat(
                final_messages, req.model, req.temperature, reasoning_budget, 0.95, None,
                thinking=True, store=req.store, timeout=CFG.reasoning_timeout_s,
            )
        else:
            data = await oll.chat(payload, timeout=CFG.reasoning_timeout_s)
        data = _with_x_notice(data, search_result)
        msg = data.get("message", {}) or {}
        reply = msg.get("content", "") or ""
        thinking = msg.get("thinking", "") or ""
        truncated = data.get("done_reason") == "length"
        if not reply.strip() and thinking.strip():
            log.warning("reasoning: budget %d exhausted during thinking phase "
                        "(eval=%s); returning reasoning text as the answer",
                        reasoning_budget, data.get("eval_count"))
            reply = thinking.strip()
        metrics["total_tokens_generated"] += data.get("eval_count", 0)
        if req.store and use_memory and req.messages and reply.strip():
            asyncio.create_task(mem.store_conversation_turn(
                conv_id=f"reasoning_{int(time.time())}",
                conv_name=f"Reasoning ({req.system_prompt_key})",
                user_msg=clean, assistant_msg=reply,
                message_id=message_id,
            ))
        extra: dict = {"reasoning_mode": True,
                       "system_prompt_used": req.system_prompt_key,
                       "message_id": message_id,
                       "reasoning_truncated": truncated}
        if retrieval_query != clean:
            extra["retrieval_query"] = retrieval_query
        ws_summary = _search_summary(search_result, command, intent_signals)
        if ws_summary:
            extra["web_search"] = ws_summary
        mem_summary = _memory_summary(chunks, command)
        if mem_summary:
            extra["memory"] = mem_summary
            extra["memory_used"] = mem_summary["used"]
        return oll.completion_envelope(data, req.model, extra=extra)
    except Exception as e:
        metrics["total_errors"] += 1
        log.exception("reasoning failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/completions")
async def completions(req: CompletionRequest):
    metrics["total_requests"] += 1
    try:
        data = await oll.generate(req.prompt, model=req.model, system=req.system,
                                  temperature=req.temperature, max_tokens=req.max_tokens,
                                  num_ctx=CFG.num_ctx)
        metrics["total_tokens_generated"] += data.get("eval_count", 0)
        return {
            "id": f"cmpl-{int(time.time())}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [{"text": data.get("response", ""), "index": 0,
                         "finish_reason": ("length" if data.get("done_reason") == "length"
                                           else "stop")}],
            "usage": {
                "prompt_tokens": data.get("prompt_eval_count", 0),
                "completion_tokens": data.get("eval_count", 0),
                "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
            },
        }
    except Exception as e:
        metrics["total_errors"] += 1
        log.exception("completion failed")
        raise HTTPException(status_code=500, detail=str(e))


# ── Conversations ────────────────────────────────────────────────────────────
@router.post("/conversations")
async def create_conversation(req: ConversationCreateRequest):
    return conv_store.create(req.name, req.system_prompt_key, req.custom_system_prompt)


@router.get("/conversations")
async def list_conversations():
    return {"conversations": conv_store.list_all()}


@router.get("/conversations/{conv_id}")
async def get_conversation(conv_id: str):
    conv = conv_store.get(conv_id)
    if not conv:
        raise HTTPException(404, "Conversation not found")
    return conv


@router.delete("/conversations/{conv_id}")
async def delete_conversation(conv_id: str):
    if not conv_store.delete(conv_id):
        raise HTTPException(404, "Conversation not found")
    return {"deleted": conv_id}


def _document_of(conv: dict) -> str | None:
    """Source id of the uploaded document a chat was opened on, when the chat
    holds only part of it (an untruncated one is already all in the chat)."""
    src = conv.get("source") or {}
    if not (src.get("filename") and src.get("truncated")):
        return None
    return mem.source_id_for(src.get("source_type") or "", src["filename"])


@router.post("/conversations/{conv_id}/messages")
async def conversation_message(conv_id: str, req: ConversationMessageRequest):
    conv = conv_store.get(conv_id)
    if not conv:
        raise HTTPException(404, "Conversation not found")

    try:
        pictures = images.prepare_all(req.images)
    except images.ImageError as e:
        raise HTTPException(422, str(e)) from None
    content, skill = skills.split(req.content.strip() or (images.DEFAULT_QUESTION if pictures else ""))
    clean, command, _ = _parse_command(content)
    # The image itself isn't kept: later turns see that there was one.
    conv = conv_store.append_message(conv_id, "user", clean + (" (with an image)" if pictures else ""))

    fresh_system = build_system(conv.get("system_prompt_key"))
    base = [
        {**m, "content": fresh_system} if m["role"] == "system" else m
        for m in conv["messages"]
    ]
    base = images.attach(skills.apply(base, skill), pictures)

    allow_two_pass = CFG.search_enabled and not req.stream and not command
    retrieval_query = await _retrieval_query(
        conv["messages"][:-1], clean,
        enabled=CFG.search_enabled or CFG.memory_enabled,
    )
    search_result, chunks, two_pass, intent_signals, command = await _resolve_context(
        retrieval_query, command, req.stream, allow_two_pass,
        use_search=CFG.search_enabled, use_memory=CFG.memory_enabled,
        document=_document_of(conv),
    )

    library_primary = command == "library"
    search_primary = command in ("search", "x")
    best_score = max((c.get("score", 0) for c in chunks), default=0)
    memory_first = best_score >= _MEMORY_TRUST_SCORE
    mem_chars = _LIBRARY_MAX_CHARS if library_primary else 3000
    search_block = search_result["context_text"] if search_result and search_result.get("context_text") else None
    memory_block = (
        None if search_primary
        else (mem.build_context_block(chunks, max_chars=mem_chars, query=retrieval_query)
              if chunks else None)
    )
    base = _inject_context(
        base,
        search_block=None if library_primary else search_block,
        memory_block=memory_block,
        library_primary=library_primary,
        memory_first=memory_first,
    )

    final_send = _add_search_capability(base) if two_pass else base
    payload = oll.build_payload(final_send, req.model,
                                temperature=req.temperature, max_tokens=req.max_tokens,
                                stream=req.stream)
    message_id = _new_message_id()
    if req.stream:
        async def gen():
            buf: list[str] = []
            async for chunk in _stream_with_summary(
                payload, search_result=search_result, command=command,
                message_id=message_id, intent_signals=intent_signals,
                retrieval_query=retrieval_query if retrieval_query != clean else None,
                memory_chunks=chunks, on_token=buf.append,
            ):
                yield chunk
            reply_text = "".join(buf)
            conv_store.append_message(conv_id, "assistant", reply_text, message_id=message_id)
            if CFG.memory_enabled:
                asyncio.create_task(mem.store_conversation_turn(
                    conv_id, conv["name"], clean, reply_text,
                    message_id=message_id,
                ))
        return StreamingResponse(gen(), media_type="text/event-stream")

    try:
        if two_pass:
            data, search_result = await _two_pass_chat(
                final_send, req.model, req.temperature, req.max_tokens, 0.9, None,
            )
        else:
            data = await oll.chat(payload)
        data = _with_x_notice(data, search_result)
        reply = data.get("message", {}).get("content", "")
        conv = conv_store.append_message(conv_id, "assistant", reply, message_id=message_id)
        metrics["total_tokens_generated"] += data.get("eval_count", 0)
        if CFG.memory_enabled:
            asyncio.create_task(mem.store_conversation_turn(
                conv_id, conv["name"], clean, reply,
                message_id=message_id,
            ))
        out = {
            "conversation_id": conv_id,
            "turn": conv["turn_count"],
            "reply": reply,
            "message_id": message_id,
            "usage": {
                "prompt_tokens": data.get("prompt_eval_count", 0),
                "completion_tokens": data.get("eval_count", 0),
                "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
            },
        }
        if retrieval_query != clean:
            out["retrieval_query"] = retrieval_query
        ws_summary = _search_summary(search_result, command, intent_signals)
        if ws_summary:
            out["web_search"] = ws_summary
        mem_summary = _memory_summary(chunks, command)
        if mem_summary:
            out["memory"] = mem_summary
            out["memory_used"] = mem_summary["used"]
        return out
    except Exception as e:
        conv_store.pop_last(conv_id)
        metrics["total_errors"] += 1
        log.exception("conv message failed")
        raise HTTPException(status_code=500, detail=str(e))
