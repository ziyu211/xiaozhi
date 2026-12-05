"""Fire the laws corpus import as 5 sequential batches via /api/ingest.

Batches run ONE AT A TIME: the embedding engine is CPU-bound, so parallel
jobs would not gain throughput. Files already indexed (same path+size+mtime)
are skipped server-side, so re-running any batch is cheap.

Usage:
  python tests/import_batches.py           # run all 5 batches sequentially
  python tests/import_batches.py 2 5       # run only batch 2 of 5
  python tests/import_batches.py --status  # show progress of all 5 batches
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
SRC = r"D:\data\llama_kb\laws\content"
CID = 2  # 法律
N = 5


def call(method, path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("Authorization", "Basic " + AUTH)
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def wait_job(jid, quiet_secs=180):
    t_last, t0 = time.time(), time.time()
    while True:
        try:
            j = call("GET", "/api/job?id=" + urllib.parse.quote(str(jid)), timeout=10)
        except Exception as e:
            print("  poll error:", e, flush=True)
            time.sleep(5)
            continue
        if j.get("done"):
            return j
        if time.time() - t_last > quiet_secs:
            logs = j.get("logs") or []
            print("  ... %s" % (logs[-1] if logs else "running"), flush=True)
            t_last = time.time()
        time.sleep(10)


def main():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from kb import preflight
    preflight.require_http_service(BASE, "Basic " + AUTH)
    if len(sys.argv) > 1 and sys.argv[1] == "--status":
        for i in range(1, N + 1):
            print("batch %d/%d: see 任务中心 job history" % (i, N))
        sys.exit(0)
    todo = [(int(sys.argv[1]), N)] if len(sys.argv) > 1 else \
        [(i, N) for i in range(1, N + 1)]
    for bi, n in todo:
        print("=== batch %d/%d ===" % (bi, n), flush=True)
        o = call("POST", "/api/ingest",
                 {"paths": [SRC], "collection_id": CID,
                  "batch_index": bi, "batch_total": n}, timeout=60)
        if o.get("error"):
            print("  START FAILED:", o["error"], flush=True)
            sys.exit(1)
        jid = o.get("job")
        print("  job:", jid, flush=True)
        j = wait_job(jid)
        res = j.get("result") or {}
        print("  files=%s unchanged=%s chunks=%s vectors=%s skipped=%s "
              "errors=%s" % (res.get("files"), res.get("unchanged"),
                             res.get("chunks"), res.get("vectors"),
                             len(res.get("skipped") or []),
                             len(res.get("errors") or [])), flush=True)
        # Per-file errors are logged but must NOT stop the remaining batches;
        # dedupe makes re-running any batch cheap, so just surface them.
        if j.get("error"):
            print("  JOB WARNING:", j["error"], "(continuing)", flush=True)
        if res.get("errors"):
            for e in res["errors"][:3]:
                print("   err:", json.dumps(e, ensure_ascii=False)[:160], flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
