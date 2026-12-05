"""Print the CURRENT phone access URL and refresh 手机访问.txt.

The LAN IP changes whenever this PC joins another Wi-Fi. A bookmark such as
http://192.168.10.32:7860 then becomes dead even though the service is fine
(bound to 0.0.0.0). Run this after a network change, or simply use
start.bat / restart_lan.bat which call it automatically.

No third-party dependencies.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import gen_cert  # noqa: E402

OUT = ROOT / "手机访问.txt"


def main() -> int:
    port = int(os.environ.get("LLAMA_KB_WEB_PORT", "7860"))
    https_port = int(os.environ.get("LLAMA_KB_HTTPS_PORT", "7861"))
    host = os.environ.get("LLAMA_KB_HOST", "").strip()
    auth = os.environ.get("LLAMA_KB_AUTH", "").strip()
    https_wanted = os.environ.get("LLAMA_KB_HTTPS", "1").strip().lower() not in (
        "0", "false", "no", "off")
    user, _, pwd = auth.partition(":")

    st = gen_cert.status()
    ips = st["current_ips"]
    main_ip = ips[0] if ips else ""
    lines: list[str] = [
        "=" * 56,
        "  Llama KB 手机访问地址（当前网络）",
        "=" * 56,
    ]
    if not main_ip:
        lines += ["  [警告] 未检测到局域网 IP，请检查网线 / Wi-Fi 是否已连接。"]
    else:
        # Phones MUST open the HTTPS origin: getUserMedia (and therefore the
        # live voice call) is unavailable on a plain-HTTP LAN address. Putting
        # the HTTP URL first used to make users open the wrong page and report
        # "the voice call has no sound".
        if https_wanted:
            lines += [
                "  手机入口 https://%s:%d  ← 语音通话请直接用这个"
                % (main_ip, https_port),
                "  备用页面 http://%s:%d  （仅浏览/装 CA 根；语音会提示切换）"
                % (main_ip, port),
                "  CA 根   http://%s:%d/cert  （首次用语音时装一次，"
                "换 Wi-Fi 无需重装）" % (main_ip, port),
            ]
        else:
            lines += ["  页面    http://%s:%d  （未开 HTTPS，手机语音不可用）"
                      % (main_ip, port)]
        if user:
            lines += ["  账号    %s / %s" % (user, pwd or "(空)")]
        if len(ips) > 1:
            lines += ["  其它本机地址：" + ", ".join(ips[1:])]
    lines += [
        "-" * 56,
        "  打不开时依次检查：",
        "  1) 手机与电脑必须连【同一个 Wi-Fi】；不同网段互相不通。",
        "  2) 换过 Wi-Fi 后 IP 会变，旧地址/旧书签（如 192.168.10.32）",
        "     已失效，请用上面的新地址；本文件每次启动会刷新。",
        "  3) 服务须以局域网模式启动：运行 restart_lan.bat（不要裸跑",
        "     python launcher.py start，那样只监听 127.0.0.1）。",
        "  4) Windows 防火墙需放行 7860 / 7861 入站。",
        "-" * 56,
        "  语音通话没声音时依次检查：",
        "  1) 地址必须是 https:// 且端口 7861；用 7860 的 HTTP 页面点",
        "     「语音通话」只会弹出底部黄色提示，通话根本不会开始。",
        "  2) 首次需装 CA 根（上面的 /cert 链接），并在系统里设为信任；",
        "     换 Wi-Fi 只换 IP，CA 根不用重装。",
        "  3) 切换端口后浏览器会再问一次访问密码，输入上面的账号。",
        "  4) 通话面板点「试听」：能听到说明服务和音频链路正常；",
        "     仍无声请调高「媒体音量」并关闭手机静音键。",
        "=" * 56,
    ]
    if host in ("127.0.0.1", "localhost", "::1"):
        lines += ["  [注意] 当前 LLAMA_KB_HOST=%s，服务可能只监听本机；"
                  "请用 start.bat / restart_lan.bat 启动。" % host]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    OUT.write_text(text, encoding="utf-8-sig")
    print("  已写入：%s" % OUT.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
