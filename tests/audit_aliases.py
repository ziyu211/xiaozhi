"""Audit which Chinese legal colloquialisms are still missing from ALIASES.

Runs through /api/chat mode=search (same path as qa_spotcheck.py) so it picks
up the live embedding engine. For each candidate we check whether the query
returns a Chinese chunk containing the expected statutory wording.
"""
import base64
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kb import legal_aliases, preflight  # noqa: E402

BASE = "http://127.0.0.1:7860"
AUTH = base64.b64encode(b"admin:zhishu@2026").decode()
CID = 2

# (colloquial term, question, expected statutory wording fragments)
CANDIDATES = [
    ("N+1", "被辞退的N+1补偿是怎么算的", ["代通知金", "额外支付劳动者一个月工资", "第四十条"]),
    ("加班费", "公司不给加班费怎么办", ["加班费", "延长工作时间", "第四十四条"]),
    ("工伤", "下班途中受伤算工伤吗", ["工伤", "工伤保险条例", "认定工伤"]),
    ("辞职", "辞职需要提前多少天通知公司", ["提前三十日", "解除劳动合同", "第三十七条"]),
    ("彩礼", "结婚彩礼能要回来吗", ["彩礼", "婚前给付", "婚姻家庭编"]),
    ("家暴", "遭遇家暴可以申请人身安全保护令吗", ["家庭暴力", "人身安全保护令", "反家庭暴力法"]),
    ("探视权", "离婚后探视权怎么行使", ["探望权", "探视", "第一千零八十六条"]),
    ("抚养费", "离婚抚养费给到多少岁", ["抚养费", "子女抚养", "第一千零八十五条"]),
    ("醉驾", "醉驾怎么处罚", ["醉酒驾驶", "危险驾驶罪", "第一百三十三条"]),
    ("打架斗殴", "打架斗殴致人重伤判多少年", ["故意伤害", "聚众斗殴", "第二百三十四条"]),
    ("老赖", "老赖会被限制高消费吗", ["失信被执行人", "限制高消费", "失信"]),
    ("高利贷", "高利贷超过多少算违法", ["民间借贷", "一年期贷款市场报价利率四倍", "利率"]),
    ("霸王条款", "霸王条款有效吗", ["格式条款", "不合理地免除", "第四百九十七条"]),
    ("七天无理由退货", "网购七天无理由退货规定", ["七日无理由退货", "第二十五条", "消费者权益保护法"]),
    ("民告官", "民告官起诉期限是多久", ["行政诉讼", "六个月", "第四十六条"]),
    ("竞业限制", "竞业限制补偿金标准", ["竞业限制", "经济补偿", "第二十四条"]),
    ("代通知金", "代通知金是什么", ["代通知金", "额外支付劳动者一个月工资", "第四十条"]),
    ("试用期", "试用期最长不得超过多少个月", ["试用期", "第十九条"]),
    ("定金", "定金和订金有什么区别", ["定金", "第五百八十六条", "定金罚则"]),
    ("违约金", "违约金过高可以请求减少吗", ["违约金", "第五百八十五条", "过分高于"]),
    ("遗嘱继承", "遗嘱继承和法定继承哪个优先", ["遗嘱继承", "法定继承", "第一千一百二十三条"]),
    ("交通事故", "上下班途中发生交通事故算工伤吗", ["工伤", "上下班途中", "第十四条"]),
]

COVERED = {term for term, _ in legal_aliases.ALIASES}


def search(q):
    body = {"query": q, "collection_id": CID, "mode": "search",
            "top_k": 5, "min_score": 0.0}
    req = urllib.request.Request(
        BASE + "/api/chat", data=json.dumps(body).encode(), method="POST")
    req.add_header("Authorization", "Basic " + AUTH)
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8", "replace"))
    # Never treat a degraded response as data (local-hash -> zero hits trap).
    preflight.require_search_result(data, "俗称审计检索")
    return data.get("hits", [])


def main():
    preflight.require_http_service(
        BASE, "Basic " + AUTH)
    print("=== 已覆盖的俗称（当前版本）===")
    for term, wording in legal_aliases.ALIASES:
        print(f"  {term:8} -> {wording[:52]}")

    print("\n=== 候选俗称实测（HTTP API）===")
    print(f"{'俗称':<14}{'状态':<7}{'中文/5':<8}{'最佳':<8}{'对口':<6} 问题")
    gaps = []
    for term, q, expected in CANDIDATES:
        state = "已补" if term in COVERED else "未补"
        hits = search(q)
        zh = [h for h in hits if legal_aliases._is_chinese_dominant(h["text"])]
        best = max((h["score"] for h in hits), default=0.0)
        matched = [h for h in zh if any(e in h["text"] for e in expected)]
        ok = bool(matched)
        if state == "未补" and not ok:
            gaps.append((term, q, best))
        print(f"{term:<14}{state:<7}{len(zh)}/5{'':<4}{best:<8.3f}{'✓' if ok else '✗':<6} {q}")

    print("\n=== 真正需要补的缺口（未补且首轮未对口）===")
    for term, q, best in gaps:
        print(f"  {term:<14} {best:.3f}  {q}")
    print(f"\n合计缺口 {len(gaps)} 个")


if __name__ == "__main__":
    main()
