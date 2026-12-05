# 小智 · LlamaKB 离线知识库

一个**全离线、无外部 API Key** 的本地 RAG 知识库 + 语音对话助手。中文优先，跑在 Windows 单机上，手机可通过局域网 HTTPS 访问。

核心能力：
- **离线 RAG**：llama.cpp 驱动生成引擎（8080）+ embedding 引擎（8081），SQLite + FTS5 混合检索。
- **文档解析**：PDF 文本层（PyMuPDF）+ 扫描件 OCR（RapidOCR），支持批量导入与断点续跑。
- **对话即管理**：小智可在对话中执行知识库加载/重建/状态查询（`kb_*` 工具 + 正则意图快路径）。
- **检索质量**：法律俗称→法条原文映射、语言一致性加权、检索退化诚实标记。
- **局域网 + 语音**：自签 CA + leaf 证书自适应 IP 变化，手机一次性信任 CA，语音通话走 HTTPS 安全上下文。
- **记忆系统**：向量召回 + Jaccard 冲突消解 + owner 隔离。

## 快速开始

前置：Python 3.13 x64（加入 PATH）、Windows。首次使用需运行 `fetch_engine.py` / `fetch_voice_models.py` 下载模型与语音资源（不随仓库分发）。

```bat
:: 一键启动（含证书自适应 + 局域网 URL 提示）
start.bat

:: 仅前台启动引擎与 Web（不自动开浏览器）
python launcher.py start --no-browser

:: 查看服务状态 / 停止
python launcher.py status
stop.bat
```

Web 界面默认 `http://127.0.0.1:7860`；局域网与手机 HTTPS 访问见 `手机访问.txt`。

## 依赖

```bat
pip install -r requirements.txt
```

## 目录结构

| 路径 | 说明 |
|------|------|
| `kb/` | 核心库：检索(`rag.py`)、存储(`store.py`)、导入(`ingest.py`)、服务(`server.py`)、工具、记忆、安全护栏 |
| `web/index.html` | 单文件前端 |
| `launcher.py` | 三引擎（生成/embedding/Web）启动与状态管理 |
| `gen_cert.py` / `lan_url.py` | 局域网证书自适应与访问地址生成 |
| `tests/` | 端到端与检索质量测试脚本（`e2e_full.py`、`qa_spotcheck.py` 等） |
| `docs/` | 审计与对标报告 |

## 配置

运行期参数集中在 `kb/config.py`，均可用 `LLAMA_KB_*` 环境变量覆盖（如 `LLAMA_KB_FTS_WEIGHT`、`LLAMA_KB_LANG_BOOST`、`LLAMA_KB_TOOLS_KB`）。

## 安全

- 局域网模式默认开启 Basic 认证，密码在 `lan_config.bat` 中配置。
- TLS 证书私钥（`certs/`）不随仓库分发，首次启动由 `gen_cert.py` 本地生成。
- 证书签发双后端：优先 openssl，失败时自动切换纯 Python（`cryptography` 库）在进程内签发——沙箱/Job 限制导致 openssl 子进程不可用时局域网 HTTPS 自适应依然可用；CA 指纹在两种后端间保持稳定。
- 入库路径白名单、SSRF 防护、危险属性拦截见 `kb/server.py` / `kb/tools.py`。

## 测试

```bat
python tests/e2e_full.py --group fast
python tests/qa_spotcheck.py
python tests/audit_aliases.py
```

检索类脚本启动前会强制 preflight，服务或 embedding 引擎未就绪时 fail-fast，避免静默退化产生假数据。

## 许可

仅供个人与本地学习使用。
