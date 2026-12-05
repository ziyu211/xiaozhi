"""Wait for batch 2 job to finish, then write a detailed summary to disk."""
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:7860"
AUTH = base64.b64encode(b"admin:zhishu@2026").decode()
JID = "cf33e50b9cf9"
OUT = Path("tests/.batch2_report.json")


def get(path, timeout=15):
    req = urllib.request.Request(BASE + path)
    req.add_header("Authorization", "Basic " + AUTH)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from kb import preflight, store
    preflight.require_http_service(BASE, "Basic " + AUTH)

    t0 = time.time()
    last_print = 0
    while True:
        try:
            j = get("/api/job?id=" + JID)
        except Exception as e:
            print("poll error:", e, flush=True)
            time.sleep(20)
            continue
        logs = j.get("logs") or []
        if time.time() - last_print > 300:
            docs = store.list_documents(2)
            print("[%+.0fs] 日志%d条 | 库内%d文档/%d片段 | %s" % (
                time.time() - t0, len(logs), len(docs),
                sum(int(d.get("n_chunks") or 0) for d in docs),
                (logs[-1] if logs else "running")[:60]), flush=True)
            last_print = time.time()
        if j.get("done"):
            break
        time.sleep(15)

    docs = store.list_documents(2)
    res = j.get("result") or {}
    report = {
        "job": JID,
        "elapsed_sec": round(time.time() - t0),
        "job_error": j.get("error"),
        "files": res.get("files"),
        "unchanged": res.get("unchanged"),
        "chunks": res.get("chunks"),
        "vectors": res.get("vectors"),
        "skipped": len(res.get("skipped") or []),
        "errors": res.get("errors") or [],
        "log_lines": len(logs),
        "last_logs": logs[-5:],
        "library_docs": len(docs),
        "library_chunks": sum(int(d.get("n_chunks") or 0) for d in docs),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== BATCH 2 DONE ===", flush=True)
    print(json.dumps(report, ensure_ascii=False)[:800], flush=True)


if __name__ == "__main__":
    main()
