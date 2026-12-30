"""`raw: true` with `tools`: the caller's own tools, returned and never run here."""
from __future__ import annotations

import dataclasses
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import chat
import ollama as oll

AUTH = {"Authorization": "Bearer test-key"}
URL = "/v1/chat/completions"
TOOLS = [{"type": "function", "function": {"name": "set_value", "parameters": {"type": "object"}}}]


@pytest.fixture
def env(monkeypatch):
    cfg = dataclasses.replace(chat.CFG, api_key="test-key", memory_enabled=True,
                              search_enabled=True, agent_tools=False)
    monkeypatch.setattr(chat, "CFG", cfg)
    monkeypatch.setattr("auth.CFG", cfg)
    state = {"payloads": [], "reply": {"message": {"content": "", "tool_calls": [
        {"function": {"name": "set_value", "arguments": {"value": 5}}}]}, "done_reason": "stop"}}

    async def fake_chat(payload, **_kw):
        state["payloads"].append(payload)
        return state["reply"]

    monkeypatch.setattr(oll, "chat", fake_chat)
    app = FastAPI()
    app.include_router(chat.router)
    state["client"] = TestClient(app)
    return state


def post(env, **body):
    base = {"model": "default", "raw": True, "tools": TOOLS,
            "messages": [{"role": "system", "content": "rules"},
                         {"role": "user", "content": "/search value is 5"}]}
    return env["client"].post(URL, headers=AUTH, json={**base, **body})


def test_calls_come_back_in_openai_shape(env):
    choice = post(env).json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["type"] == "function" and call["function"]["name"] == "set_value"
    assert json.loads(call["function"]["arguments"]) == {"value": 5}


def test_messages_and_tools_pass_through_untouched(env):
    post(env)
    payload = env["payloads"][0]
    assert payload["tools"] == TOOLS and payload["think"] is False
    assert [m["content"] for m in payload["messages"]] == ["rules", "/search value is 5"]


def test_plain_reply_has_no_tool_calls(env):
    env["reply"] = {"message": {"content": "hi"}, "done_reason": "stop"}
    choice = post(env).json()["choices"][0]
    assert choice["finish_reason"] == "stop" and "tool_calls" not in choice["message"]


def test_cut_off_reply_still_says_length(env):
    env["reply"] = {**env["reply"], "done_reason": "length"}
    assert post(env).json()["choices"][0]["finish_reason"] == "length"


def test_streaming_is_refused_and_auth_is_required(env):
    assert post(env, stream=True).status_code == 422
    assert env["client"].post(URL, json={"messages": []}).status_code in (401, 403)


def test_without_raw_the_tools_are_ignored_as_before(env):
    env["reply"] = {"message": {"content": "hi"}, "done_reason": "stop"}
    r = post(env, raw=False, search=False, memory=False, messages=[{"role": "user", "content": "hi"}])
    assert r.status_code == 200 and "tools" not in env["payloads"][-1]
