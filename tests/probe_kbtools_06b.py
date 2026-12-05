"""Probe: can the 0.6B model drive the kb_* management tools? (v2.5.35)

Forces LLAMA_KB_TOOLS_KB=1 (auto would hide kb_* from the tiny model), then
sends phrasings that deliberately MISS the regex fast path in actions.py —
if the regex matched, the request would be answered deterministically and the
model would never see the tool call. Every probe therefore exercises the real
agent loop: model -> tool_calls -> kbtools executor -> model summarises.

Runs against the live generation engine (llama-server :8080), no web restart.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["LLAMA_KB_TOOLS_KB"] = "1"

from kb import kbtools, preflight, rag, tools  # noqa: E402

# This probe calls rag.agent_ask() IN-PROCESS — the exact path that silently
# degrades to local-hash when the embedding engine is down. Fail fast instead
# of reporting "tools work" against empty retrieval.
preflight.require_live_embedding()

_orig_execute = tools.execute


def _logged_execute(name, args):
    t0 = time.time()
    r = _orig_execute(name, args)
    print("  [TOOL] %s(%s) -> %s  (%.1fs)"
          % (name, args, (r or "")[:90].replace("\n", " / "), time.time() - t0),
          flush=True)
    return r


tools.execute = _logged_execute


def fake_start_job(kind, label, fn, **kw):
    print("  [JOB] %s %s" % (kind, label), flush=True)
    return "probe-job"


kbtools.set_request_ctx(True, fake_start_job)

print("active schemas:", [s["function"]["name"] for s in tools.active_schemas()],
      flush=True)
print("hint has kb_load:", "kb_load" in rag._tools_hint(), flush=True)
print("=" * 70, flush=True)

PROBES = [
    ("kb_status",   "请调用工具查询默认知识库有多少文档"),
    ("kb_list_collections", "请调用工具列出现有的所有知识库"),
    ("kb_list_documents",   "请用工具看一下默认知识库里的文档清单"),
    ("kb_load",     "请调用工具，把 tests 目录添加进默认知识库"),
    ("no_tool_expected", "用一句话介绍一下你自己"),
]

for tag, q in PROBES:
    print("\n### [%s] %s" % (tag, q), flush=True)
    t0 = time.time()
    try:
        r = rag.agent_ask(q, brief=False)
        print("  -> kind=%s note=%s (%.1fs)"
              % (r.get("answer_kind"), r.get("note"), time.time() - t0), flush=True)
        print("  -> answer: %s" % (r.get("answer") or "")[:200], flush=True)
    except Exception as e:  # noqa: BLE001
        print("  -> ERROR %s: %s" % (type(e).__name__, e), flush=True)

print("\nDONE", flush=True)
