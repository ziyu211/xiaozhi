# -*- coding: utf-8 -*-
"""检查法律库 5 批导入进度：任务列表 + 库覆盖率（唯一可信指标）。"""
import json
import sys
import urllib.request
import base64
from pathlib import Path

sys.path.insert(0, ".")

AUTH = base64.b64encode(b"admin:zhishu@2026").decode()
BASE = "http://127.0.0.1:7860"

from kb import preflight
preflight.require_http_service(BASE, "Basic " + AUTH)

def api(path):
    req = urllib.request.Request(BASE + path, headers={"Authorization": "Basic " + AUTH})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

from kb import ingest, store

files = sorted(ingest.scan_paths(["D:/data/llama_kb/laws/content"]), key=lambda f: str(f).lower())
known = {str(Path(d["path"]).resolve()) for d in store.list_documents(2)}

k = len(files)
report = {"total_files": k, "known_docs": len(known)}

# 库内总文档/片段数
try:
    stats = api("/api/stats") if False else None
except Exception:
    stats = None
try:
    colls = api("/api/collections")
    report["collections"] = colls
except Exception as e:
    report["collections_err"] = str(e)

batches = {}
for bi in range(1, 6):
    s = files[k * (bi - 1) // 5 : k * bi // 5]
    covered = sum(1 for f in s if str(f.resolve()) in known)
    batches[str(bi)] = {"total": len(s), "covered": covered, "pct": round(covered * 100.0 / len(s), 1) if s else 100.0}
report["batches"] = batches

# 任务列表
try:
    jobs = api("/api/jobs")
    items = jobs.get("items", jobs if isinstance(jobs, list) else [])
    slim = []
    for j in items:
        logs = j.get("logs") or []
        slim.append({
            "id": j.get("id"),
            "label": j.get("label"),
            "done": j.get("done"),
            "error": j.get("error"),
            "result": j.get("result"),
            "logs_n": len(logs),
            "last_log": (logs[-1].get("message") if isinstance(logs[-1], dict) else str(logs[-1]))[:200] if logs else None,
        })
    report["jobs"] = slim
except Exception as e:
    report["jobs_err"] = str(e)

print(json.dumps(report, ensure_ascii=False, indent=1))
