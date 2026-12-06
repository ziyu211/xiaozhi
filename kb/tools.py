"""Safe in-process tool execution for the local agent loop (function calling).

Only read-only helpers are exposed, so the model can answer "what time is it",
"what is 3*4+5", date arithmetic or a restricted Python expression without
gaining file, network or system access.

* get_time   - current local date and time
* calc       - arithmetic expression (AST-validated, no side effects)
* date_add   - date arithmetic / formatting
* run_python - a single restricted Python expression (AST whitelist + isolated
               subprocess so a runaway loop can be killed by timeout)

run_python is on by default; disable it with LLAMA_KB_TOOLS_RUN_PYTHON=0 in
start.bat. Every result is truncated to keep the context small.
"""
from __future__ import annotations

import ast
import builtins
import datetime
import html
import json
import re
import subprocess
import sys
import urllib.parse
import urllib.request

from . import config, kbtools

MAX_OUTPUT = 4000

# Modules a tool may import / reference. Pure computation and text only.
ALLOWED_MODULES = {
    "math", "datetime", "re", "json", "random", "statistics",
    "itertools", "functools", "collections", "string", "textwrap",
    "unicodedata", "zoneinfo", "decimal", "fractions", "numbers",
    "calendar", "enum", "bisect", "heapq", "time",
}

# Builtins a tool may call / reference. No open/exec/eval/__import__/getattr.
SAFE_BUILTINS = {
    "abs", "round", "min", "max", "sum", "len", "str", "int", "float",
    "bool", "list", "dict", "set", "tuple", "range", "enumerate", "zip",
    "sorted", "reversed", "isinstance", "ord", "chr", "hex", "oct", "bin",
    "divmod", "pow", "all", "any", "repr", "format", "hash", "slice",
}

# Methods that would touch the system / files / network. Blocked even on a
# whitelisted module (e.g. datetime.date.fromtimestamp is harmless, but a
# hostile name can never reach os.system because os is not importable).
BLOCKED_ATTR = {
    "system", "popen", "remove", "rmtree", "unlink", "mkdir", "makedirs",
    "chmod", "chown", "rename", "replace", "startfile", "connect", "sendto",
    "read", "write", "readline", "readlines", "writefile", "remove",
    "spawnv", "spawnve", "spawnvp", "execv", "execve", "execvp", "execl",
    "posix_spawn", "posix_spawnp", "fork", "kill", "abort", "exit",
    "environ", "getcwd", "chdir", "listdir", "scandir", "rmdir", "truncate",
    "open", "modules", "sysconfig", "getenv", "putenv",
}
_MODULE_TYPE = type(builtins)


# A whitelisted module used to be injected as a REAL module object, so
# `random._os.environ` / `random._os.sys.modules["builtins"].open(...)` /
# `random._os.spawnv` were all reachable despite the AST name whitelist.
# A proxy that denies private attrs and any sub-module makes the runtime as
# restrictive as the static check claims to be.
class _SafeModule:
    __slots__ = ("_name", "_mod")

    def __init__(self, name: str, mod):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_mod", mod)

    def __getattr__(self, item: str):
        if item.startswith("_") or item in BLOCKED_ATTR:
            raise AttributeError("禁止访问属性 %s.%s" % (self._name, item))
        value = getattr(self._mod, item)
        if isinstance(value, _MODULE_TYPE):
            raise AttributeError("禁止访问子模块 %s.%s" % (self._name, item))
        return value

    def __repr__(self) -> str:
        return "<safe-module %s>" % self._name


def _safe_modules() -> dict:
    out = {}
    for name in ALLOWED_MODULES:
        try:
            out[name] = _SafeModule(name, __import__(name))
        except Exception:  # noqa: BLE001
            pass
    return out

# The wrapper runs in a fresh isolated subprocess (python -I -S) so a runaway
# expression can be killed by timeout. It re-validates the AST and evals the
# expression in a restricted scope, printing a JSON result on stdout. The
# @ALLOWED@ / @SAFE@ / @BLOCKED@ placeholders are filled below with repr().
_PY_WRAPPER = r"""
import ast, builtins as _bi, json, sys
ALLOWED = @ALLOWED@
SAFE = @SAFE@
BLOCKED = @BLOCKED@
def check(code):
    tree = ast.parse(code, mode="eval")
    names = set(SAFE) | set(ALLOWED) | {"True", "False", "None"}
    # Pre-pass: bound names (lambda params, comprehension targets).
    for n in ast.walk(tree):
        if isinstance(n, ast.Lambda):
            for a in ast.walk(n.args):
                if isinstance(a, ast.arg):
                    names.add(a.arg)
        elif isinstance(n, ast.comprehension):
            for t in ast.walk(n.target):
                if isinstance(t, ast.Name):
                    names.add(t.id)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] not in ALLOWED:
                    raise ValueError("禁止导入: %s" % a.name)
        elif isinstance(n, ast.ImportFrom):
            if n.module and n.module.split(".")[0] not in ALLOWED:
                raise ValueError("禁止导入: %s" % n.module)
        elif isinstance(n, ast.Name):
            if n.id not in names:
                raise ValueError("不允许的标识符: %s" % n.id)
        elif isinstance(n, ast.Attribute):
            if n.attr.startswith("_"):
                raise ValueError("禁止内部属性: .%s" % n.attr)
            if n.attr in BLOCKED:
                raise ValueError("禁止操作: .%s" % n.attr)
        elif isinstance(n, ast.Subscript):
            v = n.value
            if isinstance(v, ast.Attribute) and (
                    v.attr.startswith("_") or v.attr in BLOCKED):
                raise ValueError("禁止下标访问: .%s[...]" % v.attr)
    return tree
code = sys.argv[1]
try:
    tree = check(code)
except ValueError as e:
    print(json.dumps({"ok": False, "error": str(e)})); sys.exit(0)
except SyntaxError as e:
    print(json.dumps({"ok": False, "error": "语法错误: %s" % e})); sys.exit(0)
class SafeModule:
    __slots__ = ("_name", "_mod")
    def __init__(self, name, mod):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_mod", mod)
    def __getattr__(self, item):
        if item.startswith("_") or item in BLOCKED:
            raise AttributeError("禁止访问属性 %s.%s" % (self._name, item))
        value = getattr(self._mod, item)
        if isinstance(value, type(_bi)):
            raise AttributeError("禁止访问子模块 %s.%s" % (self._name, item))
        return value
scope = {"__builtins__": {b: getattr(_bi, b) for b in SAFE
                          if hasattr(_bi, b)}}
for m in ALLOWED:
    try:
        scope[m] = SafeModule(m, __import__(m))
    except Exception:
        pass
try:
    result = eval(compile(tree, "<tool>", "eval"), scope, {})
    print(json.dumps({"ok": True, "result": str(result)}))
except Exception as e:
    print(json.dumps({"ok": False, "error": "%s: %s" % (type(e).__name__, e)}))
""".replace("@ALLOWED@", repr(sorted(ALLOWED_MODULES))).replace(
    "@SAFE@", repr(sorted(SAFE_BUILTINS))).replace(
    "@BLOCKED@", repr(sorted(BLOCKED_ATTR)))


def _truncate(text: str) -> str:
    text = (text or "").strip()
    if len(text) > MAX_OUTPUT:
        return text[:MAX_OUTPUT] + " ...(截断)"
    return text


def _check_expr(code: str) -> ast.Expression:
    """Validate a single Python expression against the whitelist."""
    tree = ast.parse(code, mode="eval")
    names = set(SAFE_BUILTINS) | set(ALLOWED_MODULES) | {"True", "False", "None"}
    # Pre-pass: collect bound names (lambda params, comprehension targets) so
    # [x*x for x in range(5)] does not reject the comprehension variable.
    for n in ast.walk(tree):
        if isinstance(n, ast.Lambda):
            for a in ast.walk(n.args):
                if isinstance(a, ast.arg):
                    names.add(a.arg)
        elif isinstance(n, ast.comprehension):
            for t in ast.walk(n.target):
                if isinstance(t, ast.Name):
                    names.add(t.id)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] not in ALLOWED_MODULES:
                    raise ValueError("禁止导入: %s" % a.name)
        elif isinstance(n, ast.ImportFrom):
            if n.module and n.module.split(".")[0] not in ALLOWED_MODULES:
                raise ValueError("禁止导入: %s" % n.module)
        elif isinstance(n, ast.Name):
            if n.id not in names:
                raise ValueError("不允许的标识符: %s" % n.id)
        elif isinstance(n, ast.Attribute):
            if n.attr.startswith("_"):
                raise ValueError("禁止内部属性: .%s" % n.attr)
            if n.attr in BLOCKED_ATTR:
                raise ValueError("禁止操作: .%s" % n.attr)
        elif isinstance(n, ast.Subscript):
            v = n.value
            if isinstance(v, ast.Attribute) and (
                    v.attr.startswith("_") or v.attr in BLOCKED_ATTR):
                raise ValueError("禁止下标访问: .%s[...]" % v.attr)
    return tree


def _restricted_builtins() -> dict:
    """Builtins available to a tool expression.

    Deliberately excludes open / exec / eval / getattr / setattr / globals /
    vars / input / breakpoint / type / print. __import__ is provided because
    some pure-Python stdlib modules (e.g. datetime) need it at runtime, but the
    AST check blocks the model from naming it directly in the expression.
    """
    # No __import__: whitelisted modules are pre-loaded as proxies instead.
    return {name: getattr(builtins, name) for name in SAFE_BUILTINS
            if hasattr(builtins, name)}


def _scope() -> dict:
    scope: dict = {"__builtins__": _restricted_builtins()}
    scope.update(_safe_modules())
    return scope


def get_time(args: dict) -> str:
    now = datetime.datetime.now()
    return "当前本地时间是 %s（星期%s，%s）" % (
        now.strftime("%Y-%m-%d %H:%M:%S"),
        "一二三四五六日"[now.weekday()], _tz_name())


def _tz_name() -> str:
    try:
        import time as _time
        # time.timezone is seconds west of UTC (negative for UTC+8).
        off = -_time.timezone / 3600 if _time.timezone else 0
        return "UTC%+.0f" % off
    except Exception:
        return "UTC+8"


def calc(args: dict) -> str:
    expr = (args.get("expression") or "").strip()
    if not expr:
        return "缺少 expression 参数"
    if len(expr) > 500:
        return "表达式过长（>500 字符）"
    try:
        tree = _check_expr(expr)
    except ValueError as e:
        return "拒绝计算：%s" % e
    try:
        val = eval(compile(tree, "<calc>", "eval"), _scope(), {})
    except ZeroDivisionError:
        return "计算错误：除数为零"
    except Exception as e:  # noqa: BLE001 - report the model a readable error
        return "计算失败：%s: %s" % (type(e).__name__, e)
    if isinstance(val, float):
        return "结果 = %.10g" % val
    return "结果 = %s" % val


def date_add(args: dict) -> str:
    base = (args.get("base") or "").strip()
    try:
        d = (datetime.date.fromisoformat(base) if base
             else datetime.date.today())
    except ValueError:
        return "base 日期格式应为 YYYY-MM-DD"
    try:
        days = int(args.get("days") or 0)
        months = int(args.get("months") or 0)
        years = int(args.get("years") or 0)
    except (TypeError, ValueError):
        return "日期偏移 days/months/years 必须是整数"
    try:
        y = d.year + years
        m = d.month - 1 + months   # 0-based month offset from January
        nd = d.day
        # Carry month overflow into the year (Dec + 1m -> next Jan, Jan - 1m
        # -> previous Dec). Python // floors, so negative offsets roll back.
        y = y + (m // 12)
        month = (m % 12) + 1       # 1-based target month
        # Set day=1 first: Jan 31 + 1 month would otherwise raise because
        # February has no 31st. Then clamp nd to the target month's length.
        d = d.replace(year=y, month=month, day=1)
        # Last day of the target month = first day of the NEXT month - 1 day.
        # Handle December wrap so datetime.date(year, 13, 1) never occurs.
        nxt_y = d.year + (1 if d.month == 12 else 0)
        nxt_m = (d.month % 12) + 1
        last = datetime.date(nxt_y, nxt_m, 1) - datetime.timedelta(days=1)
        d = d.replace(day=min(nd, last.day))
    except ValueError:
        return "日期换算失败（偏移超出范围）"
    d = d + datetime.timedelta(days=days)
    fmt = (args.get("format") or "").strip() or "%Y-%m-%d"
    try:
        return d.strftime(fmt)
    except Exception:  # noqa: BLE001
        return d.isoformat()


def run_python(args: dict) -> str:
    if not config.TOOLS_RUN_PYTHON:
        return "run_python 已关闭（在 start.bat 设置 LLAMA_KB_TOOLS_RUN_PYTHON=1 开启）"
    code = (args.get("code") or "").strip()
    if not code:
        return "缺少 code 参数（单个 Python 表达式）"
    if len(code) > 2000:
        return "code 过长（>2000 字符）"
    # Reject obvious violations before paying for a subprocess.
    try:
        _check_expr(code)
    except ValueError as e:
        return "拒绝执行：%s" % e
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        r = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _PY_WRAPPER, code],
            capture_output=True, text=True, errors="replace",
            timeout=config.TOOLS_TIMEOUT, creationflags=flags,
        )
    except subprocess.TimeoutExpired:
        return "执行超时（>%ds）" % config.TOOLS_TIMEOUT
    except OSError as e:
        return "无法启动 Python 执行器：%s" % e
    if r.returncode != 0:
        err = (r.stderr or "").strip()[:400]
        return "执行异常：%s" % (err or ("exit %d" % r.returncode))
    out = (r.stdout or "").strip()
    try:
        j = json.loads(out)
        if not j.get("ok"):
            return "执行失败：%s" % j.get("error", "未知错误")
        return _truncate(j.get("result", ""))
    except ValueError:
        return _truncate(out)


_BING_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")


def _parse_bing(page: str, limit: int) -> list[tuple[str, str, str]]:
    """Extract (title, url, snippet) triples from Bing China result HTML."""
    out: list[tuple[str, str, str]] = []
    for block in re.findall(r'<li class="b_algo".*?</li>', page, re.S):
        if len(out) >= limit:
            break
        h = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                      block, re.S)
        if not h:
            continue
        link = h.group(1)
        title = html.unescape(re.sub(r"<[^>]+>", "", h.group(2))).strip()
        p = (re.search(r'<p class="b_lineclamp[^"]*"[^>]*>(.*?)</p>', block, re.S)
             or re.search(r'<p[^>]*>(.*?)</p>', block, re.S))
        snippet = html.unescape(re.sub(r"<[^>]+>", "", p.group(1))).strip() if p else ""
        if title:
            out.append((title, link, snippet))
    return out


def web_search(args: dict) -> str:
    """Search the web via Bing China (no API key). Returns the top results."""
    q = (args.get("query") or "").strip()
    if not q:
        return "缺少 query 参数"
    try:
        limit = max(1, min(int(args.get("limit") or 5), 8))
    except (TypeError, ValueError):
        limit = 5
    try:
        url = "https://cn.bing.com/search?q=%s&setlang=zh-hans&count=%d" % (
            urllib.parse.quote(q), limit)
        req = urllib.request.Request(url, headers={
            "User-Agent": _BING_UA,
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        })
        with urllib.request.urlopen(req, timeout=8) as resp:
            page = resp.read().decode("utf-8", "replace")
    except Exception as e:
        return "搜索失败：%s: %s" % (type(e).__name__, e)
    results = _parse_bing(page, limit)
    if not results:
        return "未找到相关结果（Bing 未返回可解析条目，可能被反爬拦截）。"
    lines = []
    for i, (title, link, snippet) in enumerate(results, 1):
        lines.append("%d. %s\n   %s\n   %s" % (i, title, link, snippet))
    return "\n".join(lines)[:MAX_OUTPUT]


def execute(name: str, args: dict) -> str:
    try:
        if name == "get_time":
            return get_time(args or {})
        if name == "calc":
            return calc(args or {})
        if name == "date_add":
            return date_add(args or {})
        if name == "run_python":
            return run_python(args or {})
        if name == "web_search":
            return web_search(args or {})
        if name in kbtools.REGISTRY:
            # v2.5.35: KB management tools (kb_status / kb_list_* /
            # kb_load / kb_rebuild) share executors with the regex
            # action fast path; admin gating lives in kbtools._ctx().
            return kbtools.REGISTRY[name]["run"](args or {})
        if config.TOOLS_FILES:
            from . import filetools
            if name in filetools.REGISTRY:
                return filetools.REGISTRY[name](args or {})
        return "未知工具：%s" % name
    except Exception as e:  # noqa: BLE001 - never crash the agent loop
        return "工具执行失败：%s: %s" % (type(e).__name__, e)


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_time",
        "description": "获取当前本地日期和时间（24 小时制，含星期）。"
                       "回答现在几点/今天几号时调用。",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "calc",
        "description": "计算一个数学表达式，例如 (3+4)*5/2、math.sqrt(9)、"
                       "2**10。仅支持数字、+ - * / // % **、括号及 math 函数。",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string",
                           "description": "要计算的数学表达式"}},
            "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "date_add",
        "description": "对日期做加减（天/月/年）或格式化。"
                       "例如：3 天后的日期、下个月 1 号、去年同日。",
        "parameters": {"type": "object", "properties": {
            "base": {"type": "string", "description": "基准日期 YYYY-MM-DD，默认今天"},
            "days": {"type": "integer", "description": "天数偏移，可为负"},
            "months": {"type": "integer", "description": "月数偏移，可为负"},
            "years": {"type": "integer", "description": "年数偏移，可为负"},
            "format": {"type": "string",
                       "description": "输出格式（strftime），默认 YYYY-MM-DD"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "run_python",
        "description": "在受限 Python 环境中执行单个表达式（白名单：仅纯计算/"
                       "日期/文本库，无文件、网络、系统访问）。例如："
                       "'今天是 ' + str(datetime.date.today())，或 "
                       "sum(range(1,101))。",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string",
                     "description": "一个 Python 表达式"}},
            "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "联网搜索（Bing 国内版，无需 key）。当问题涉及实时"
                       "信息——天气、新闻、股价、汇率、体育比分、限行、"
                       "航班、最新事件等本地模型无法知道的内容时调用，"
                       "返回标题/链接/摘要。",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string",
                      "description": "搜索关键词，如 '北京 天气'"}},
            "required": ["query"]}}},
]


def active_schemas() -> list[dict]:
    """Tool schemas for the agent loop, honouring the run_python switch.

    v2.5.35: KB management tools (kbtools) are appended when the serving
    generation model is capable enough (see kbtools.kb_tools_active).
    """
    out = [s for s in TOOL_SCHEMAS
           if config.TOOLS_RUN_PYTHON or s["function"]["name"] != "run_python"]
    if kbtools.kb_tools_active():
        out += kbtools.schemas()
    if config.TOOLS_FILES:
        from . import filetools
        out += filetools.SCHEMAS
    return out
