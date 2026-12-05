"""Live-fire: send the user's EXACT chat message to /api/chat as admin and
watch 小智 (regex fast path) accept it and start the laws ingest job.

Usage: python tests/fire_laws_import.py [watch_seconds]
"""
import base64
import json
import os
import sys
import time
import urllib.parse
import urllib.request

BASE = "http://127.0.0.1:7860"
AUTH = base64.b64encode(b"admin:zhishu@2026").decode()
QUERY = ("把D:\\data\\llama_kb\\laws\\content中的法律知识导入到知识库中")


def call(method, path, body=None, timeout=30):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", "Basic " + AUTH)
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kb import preflight  # noqa: E402
preflight.require_http_service(BASE, "Basic " + AUTH)

watch = int(sys.argv[1]) if len(sys.argv) > 1 else 600
o = call("POST", "/api/chat", {"query": QUERY}, timeout=60)
print("kind:", o.get("answer_kind"), "| note:", o.get("note"))
print("answer:", o.get("answer"))
jid = o.get("job_id")
print("job_id:", jid, flush=True)

if not jid:
    sys.exit(0 if o.get("answer_kind") == "action" else 1)

t0 = time.time()
last = ""
while time.time() - t0 < watch:
    try:
        j = call("GET", "/api/job?id=" + urllib.parse.quote(str(jid)), timeout=10)
    except Exception as e:
        print("poll error:", e, flush=True)
        time.sleep(3)
        continue
    line = "status=%s done=%s" % (j.get("status"), j.get("done"))
    prog = j.get("progress") or j.get("message") or ""
    if prog:
        line += " | %s" % prog
    if line != last:
        print("[%3ds] %s" % (time.time() - t0, line), flush=True)
        last = line
    if j.get("done") or j.get("status") in ("failed", "error"):
        print("final:", json.dumps(j, ensure_ascii=False)[:800], flush=True)
        break
    time.sleep(5)
else:
    print("still running after %ds — job keeps going in background" % watch)
