"""HTTP client for the two local llama-server processes, with offline fallbacks."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request

import numpy as np

from . import config

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _request(method: str, url: str, payload: dict | None = None,
             timeout: int | None = None) -> tuple[int, dict | str]:
    timeout = timeout or config.HTTP_TIMEOUT
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", "replace")
        try:
            return resp.status, json.loads(body)
        except ValueError:
            return resp.status, body


_HEALTH_CACHE: dict[str, tuple[float, bool]] = {}
_HEALTH_LOCK = threading.Lock()
_HEALTH_TTL = 2.0


def health(base: str) -> bool:
    """Probe /health once with a short timeout and cache briefly.

    A dead local port may be swallowed by a system proxy and return 502 after
    ~2 s. Probing both /health and /props doubled that to 4 s and stalled the UI.
    """
    now = time.monotonic()
    with _HEALTH_LOCK:
        hit = _HEALTH_CACHE.get(base)
        if hit and now - hit[0] < _HEALTH_TTL:
            return hit[1]
    ok = False
    try:
        code, body = _request("GET", base.rstrip("/") + "/health", timeout=1)
        ok = code == 200 and not (
            isinstance(body, dict) and body.get("status") == "loading model")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        ok = False
    with _HEALTH_LOCK:
        _HEALTH_CACHE[base] = (now, ok)
    return ok


_PROPS_CACHE: dict = {"at": 0.0, "value": None}
_PROPS_TTL = 10.0


def _live_model() -> str | None:
    """Read the model actually loaded by the running llama-server.

    config.GEN_MODEL only says which one *would* be started; with several
    GGUF files present the UI must not claim a model that is not serving.
    """
    now = time.monotonic()
    if now - _PROPS_CACHE["at"] < _PROPS_TTL:
        return _PROPS_CACHE["value"]
    name = None
    try:
        code, body = _request("GET", config.GEN_URL.rstrip("/") + "/props", timeout=2)
        if code == 200 and isinstance(body, dict):
            raw = str(body.get("model_path") or "")
            if raw:
                name = raw.replace("\\", "/").rsplit("/", 1)[-1]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        pass
    with _HEALTH_LOCK:
        _PROPS_CACHE["at"] = now
        _PROPS_CACHE["value"] = name
    return name


def _available_models() -> list[dict]:
    out = []
    for p in sorted(config.MODEL_DIR.glob("*.gguf")):
        if "embed" in p.name.lower():
            continue
        out.append({"name": p.name, "size": p.stat().st_size})
    return out


def status() -> dict:
    live = _live_model()
    return {
        "gen_url": config.GEN_URL,
        "emb_url": config.EMB_URL,
        "gen_ready": health(config.GEN_URL),
        "emb_ready": health(config.EMB_URL),
        "server_binary": config.LLAMA_SERVER.exists(),
        "gen_model": config.GEN_MODEL.exists(),
        "gen_model_name": live or config.GEN_MODEL.name,
        "gen_model_source": "live" if live else "config",
        "available_gen_models": _available_models(),
        "emb_model": config.EMB_MODEL.exists(),
        "emb_model_name": config.EMB_MODEL.name,
    }


def _hash_vec(text: str, dim: int) -> np.ndarray:
    """Deterministic hashing-trick vector. Offline fallback, literal overlap only."""
    v = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[\u4e00-\u9fff]|[a-z0-9_]+", text.lower())
    grams: list[str] = []
    for t in tokens:
        if len(t) == 1:
            grams.append(t)
        else:
            grams.extend(t[i:i + 2] for i in range(max(1, len(t) - 1)))
    for g in grams:
        h = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        v[idx] += 1.0 if h[4] & 1 else -1.0
    norm = float(np.linalg.norm(v))
    return v / norm if norm else v


def _norm(v: np.ndarray) -> bytes:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    if n:
        v = v / n
    return v.astype("<f4").tobytes()


def _embed_request(part: list[str]) -> tuple[list[bytes], int]:
    """POST one batch to the embedding server; returns (vecs, dim)."""
    code, body = _request(
        "POST", config.EMB_URL.rstrip("/") + "/v1/embeddings",
        {"input": part, "model": "local-embedding"})
    if code != 200 or not isinstance(body, dict):
        raise ValueError("embedding endpoint returned %s" % code)
    items = sorted(body.get("data", []), key=lambda x: x.get("index", 0))
    if len(items) != len(part):
        raise ValueError("embedding count mismatch")
    vecs = [i.get("embedding") for i in items]
    dim = len(vecs[0]) if vecs and vecs[0] else 0
    if not dim:
        raise ValueError("embedding dim mismatch")
    return [_norm(v) for v in vecs], dim


def _embed_batch(texts: list[str]) -> tuple[list[bytes], int]:
    result: list[bytes] = []
    dim = 0
    batch = 24  # server n_ubatch is 512; keep each request well under it
    for start in range(0, len(texts), batch):
        vecs, cur_dim = _embed_request(texts[start:start + batch])
        if dim and cur_dim != dim:
            raise ValueError("embedding dim mismatch")
        dim = cur_dim
        result.extend(vecs)
    return result, dim


def _embed_one_by_one(texts: list[str]) -> tuple[list[bytes], int]:
    """Embed each text alone so a single oversized chunk doesn't drag the
    whole batch (and therefore the whole document) into local-hash."""
    result: list[bytes] = []
    dim = 0
    for t in texts:
        vecs, cur_dim = _embed_request([t])
        if dim and cur_dim != dim:
            raise ValueError("embedding dim mismatch")
        dim = cur_dim
        result.append(vecs[0])
    return result, dim


def embed_texts(texts: list[str]) -> tuple[list[bytes | None], int, str]:
    """Return (vectors, dim, mode). mode is stored with the document.

    mode = 'llama-server' when the real embedding model answered, otherwise
    'local-hash' for the offline fallback. Search only compares equal modes.
    """
    if not texts:
        return [], 0, "empty"
    if health(config.EMB_URL):
        try:
            vecs, dim = _embed_batch(texts)
            return vecs, dim, "llama-server"
        except (urllib.error.URLError, TimeoutError, OSError,
                ValueError, TypeError, KeyError):
            # A single oversized text can fail the whole batch; retry each
            # text alone before giving up on the real embedding model.
            try:
                vecs, dim = _embed_one_by_one(texts)
                return vecs, dim, "llama-server"
            except (urllib.error.URLError, TimeoutError, OSError,
                    ValueError, TypeError, KeyError):
                pass
    dim = config.FALLBACK_DIM
    return [_norm(_hash_vec(t, dim)) for t in texts], dim, "local-hash"


def current_mode() -> str:
    return "llama-server" if health(config.EMB_URL) else "local-hash"


def chat_message(messages: list[dict], max_tokens: int = 320,
                 temperature: float = 0.2,
                 timeout: int | None = None,
                 tools: list[dict] | None = None) -> tuple[dict | None, str]:
    """Return (message, note). message may carry ``tool_calls``.

    Unlike ``chat`` this exposes the full assistant message so the agent loop
    can run function calling (``finish_reason == "tool_calls"``). Pass ``tools``
    (OpenAI function schemas) to enable it; the generator is llama-server and
    the Qwen3 template supports it natively.
    """
    if not health(config.GEN_URL):
        return None, "生成模型未就绪，以下为检索到的原文片段（未做生成）"
    payload = {"messages": messages, "max_tokens": max_tokens,
               "temperature": temperature, "stream": False,
               "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        payload["tools"] = tools
    try:
        code, body = _request(
            "POST", config.GEN_URL.rstrip("/") + "/v1/chat/completions",
            payload, timeout=timeout or config.GEN_TIMEOUT,
        )
        if code == 200 and isinstance(body, dict):
            choices = body.get("choices") or []
            if choices:
                return (choices[0].get("message") or {}), "llama-server"
        return None, "生成模型返回异常，以下为检索到的原文片段"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        return None, "生成模型调用失败：%s" % e


def chat(messages: list[dict], max_tokens: int = 320,
         temperature: float = 0.2,
         timeout: int | None = None) -> tuple[str | None, str]:
    """Return (answer, note). answer is None when the generation model is offline.

    max_tokens is deliberately small: a 0.6B CPU model needs ~20 s to emit 768
    tokens, and when it runs long it tends to copy the retrieved passages back
    verbatim. Short answers are both faster and more faithful.
    """
    msg, note = chat_message(messages, max_tokens, temperature, timeout)
    if msg is None:
        return None, note
    return (msg.get("content") or ""), note


def chat_message_stream(messages: list[dict], max_tokens: int = 320,
                        temperature: float = 0.2,
                        timeout: int | None = None,
                        tools: list[dict] | None = None):
    """Stream an assistant reply token-by-token from llama-server (SSE).

    Yields ``(delta, message)`` tuples: ``delta`` is the incremental ``content``
    string (``""`` for chunks with no text, e.g. the leading role chunk or a
    tool-call terminator); ``message`` is the fully-assembled assistant message
    once the stream finishes, otherwise ``None``. The final yield carries the
    assembled message (with ``tool_calls`` when the model chose a tool).

    Thinking is disabled (``enable_thinking: False``), matching :func:`chat_message`
    so the stream carries answer text only. A transport error after some deltas
    surfaces as RuntimeError; the caller may still use the partial text.
    """
    if not health(config.GEN_URL):
        raise RuntimeError("生成模型未就绪，以下为检索到的原文片段（未做生成）")
    payload = {"messages": messages, "max_tokens": max_tokens,
               "temperature": temperature, "stream": True,
               "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        payload["tools"] = tools
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        config.GEN_URL.rstrip("/") + "/v1/chat/completions",
        data=data, method="POST",
        headers={"Content-Type": "application/json"})
    msg: dict = {"role": "assistant", "content": ""}
    try:
        with _OPENER.open(req, timeout=timeout or config.GEN_TIMEOUT) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except ValueError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    msg["content"] += delta["content"]
                    yield delta["content"], None
                tc = delta.get("tool_calls")
                if tc:
                    # OpenAI streams tool_calls across chunks: merge by index.
                    calls = msg.setdefault("tool_calls", [])
                    for t in tc:
                        i = t.get("index", len(calls))
                        while len(calls) <= i:
                            calls.append({})
                        merged = calls[i]
                        fn = t.get("function") or {}
                        if fn.get("name"):
                            merged["id"] = merged.get("id") or t.get("id")
                            merged["type"] = "function"
                            merged["function"] = {
                                "name": fn["name"],
                                "arguments": merged.get("function", {}).get("arguments", "")}
                        if fn.get("arguments"):
                            f = merged.setdefault("function", {})
                            f["arguments"] = f.get("arguments", "") + fn["arguments"]
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RuntimeError("生成模型调用失败：%s" % e)
    if not msg.get("tool_calls"):
        msg.pop("tool_calls", None)
    yield "", msg
