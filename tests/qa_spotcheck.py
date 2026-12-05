"""Retrieval quality spot-check on the laws knowledge base.

Uses /api/chat with mode=search (no generator call, fast). For each question we
record hit count, retrieval mode, top score, and whether the top snippet
actually contains the key concept (a cheap relevance proxy).
"""
import base64
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kb import preflight  # noqa: E402

BASE = "http://127.0.0.1:7860"
AUTH = base64.b64encode(b"admin:zhishu@2026").decode()
CID = 2  # 法律

# (question, [keyword alternatives]) -- one alternative per concept; the
# corpus has both Chinese and English law text, so each concept lists both.
CASES = [
    ("故意伤害他人身体致人轻伤的量刑标准是什么", ["故意伤害|intentional injury", "轻伤|minor injury", "三年|three years"]),
    ("民法典中关于不动产物权登记生效的规定", ["不动产|immovable", "登记|registration", "效力|effect"]),
    ("劳动合同试用期最长不得超过多少个月", ["试用期|probation", "劳动合同|labor contract"]),
    ("向人民法院请求保护民事权利的诉讼时效期间是多久", ["诉讼时效|limitation", "三年|three years"]),
    ("行政诉讼的起诉期限是多少天", ["起诉|prosecute|sue", "六个月|six months", "行政|administrative"]),
    ("民法典离婚冷静期规定多少天", ["离婚|divorce", "冷静期|thirty days|cooling-off", "三十日|三十天"]),
    ("交通肇事罪的刑事责任如何认定", ["交通肇事|traffic accident", "违反交通运输管理法规|violat"]),
    ("胎儿是否有继承遗产的权利", ["胎儿|fetus|foetus", "继承|inherit", "保留|reserv"]),
    ("个人信息处理应遵循哪些基本原则", ["个人信息|personal information", "合法|lawful", "正当|legitimate"]),
    ("公司股东出资认缴期限的规定", ["股东|shareholder", "出资|capital contribution", "认缴|subscrib"]),
    ("打架斗殴致人重伤判多少年", ["故意伤害|intentional injury", "重伤|serious injur", "三年以上|not less than three"]),
    ("遗嘱继承和法定继承哪个优先", ["遗嘱|testament|will", "法定继承|intestate", "优先|priority|prevail"]),
    ("用人单位拖欠工资劳动者如何维权", ["劳动报酬|remuneration|wages", "支付|payment|pay", "劳动者|worker|employee"]),
    ("食品安全的惩罚性赔偿标准", ["食品安全|food safety", "十倍|ten times", "赔偿|compensation"]),
    ("民间借贷利率司法保护上限是多少", ["民间借贷|private lending", "利率|interest rate", "四倍|four times"]),
    ("正当防卫的构成要件和限度", ["正当防卫|self-defense|justifiable defense", "不法侵害|unlawful infring", "限度|limit"]),
    ("房屋租赁合同最长期限是多少年", ["租赁|lease", "二十年|twenty years", "期限|term"]),
    ("交通事故死亡赔偿金的计算标准", ["死亡赔偿金|death compensation", "城镇居民|urban resident", "人均可支配收入|disposable income"]),
    ("诈骗罪数额较大的立案标准", ["诈骗|fraud", "数额较大|relatively large", "三千|three thousand"]),
    ("未成年人犯罪是否负刑事责任", ["未成年人|juvenile|minor", "刑事责任|criminal liability", "十六周岁|age of 16"]),
]


def search(q, top_k=5):
    body = {"query": q, "collection_id": CID, "mode": "search",
            "top_k": top_k, "min_score": 0.0}
    req = urllib.request.Request(
        BASE + "/api/chat", data=json.dumps(body).encode(), method="POST")
    req.add_header("Authorization", "Basic " + AUTH)
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def main():
    preflight.require_http_service(BASE, "Basic " + AUTH)
    results = []
    t0 = time.time()
    for i, (q, kws) in enumerate(CASES, 1):
        try:
            r = search(q)
        except Exception as e:
            print("[%02d] ERR %s -> %s" % (i, q[:20], e), flush=True)
            results.append({"q": q, "error": str(e)})
            continue
        preflight.require_search_result(r, "第 %02d 题检索" % i)
        hits = r.get("hits") or []
        top_text = " ".join(str(h.get("text") or "") for h in hits[:3]).lower()
        hit_kw = []
        for alts in kws:
            parts = alts.split("|")
            matched = next((p for p in parts if p.lower() in top_text), None)
            hit_kw.append(matched if matched else alts.split("|")[0] + "(MISS)")
        n_hit = sum(1 for h in hit_kw if not h.endswith("(MISS)"))
        scores = [round(float(h.get("score") or 0), 4) for h in hits[:3]]
        rec = {
            "q": q, "hits": len(hits), "mode": r.get("mode"),
            "candidates": r.get("candidates"),
            "top3_scores": scores,
            "kw_expected": kws, "kw_hit": hit_kw,
            "relevance": round(n_hit / max(len(kws), 1), 2),
            "top_source": (hits[0].get("doc") or hits[0].get("title") or "")[:40]
                          if hits else "",
        }
        results.append(rec)
        print("[%02d] hits=%-2d rel=%.2f [%s] %s" % (
            i, rec["hits"], rec["relevance"], ",".join(hit_kw) or "-", q[:26]),
            flush=True)

    ok = [r for r in results if r.get("hits", 0) > 0]
    full = [r for r in ok if r.get("relevance", 0) >= 0.67]
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0),
        "collection_id": CID,
        "summary": {
            "total": len(results),
            "with_hits": len(ok),
            "relevance_ok": len(full),
            "avg_hits": round(sum(r.get("hits", 0) for r in results) / len(results), 2),
            "avg_relevance": round(sum(r.get("relevance", 0) for r in results) / len(results), 2),
        },
        "cases": results,
    }
    out = Path("tests/report_retrieval_qa.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== SUMMARY ===", flush=True)
    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)
    print("saved:", out, flush=True)


if __name__ == "__main__":
    main()
