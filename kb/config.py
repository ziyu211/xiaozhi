"""Central configuration. Every path and port can be overridden by env vars."""
import os
from pathlib import Path

# Keep in sync with Handler.server_version and the Web UI footer.
APP_VERSION = "2.5.62"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
BIN_DIR = ROOT / "bin"
WEB_DIR = ROOT / "web"
DOC_DIR = ROOT / "docs"

DB_PATH = Path(os.environ.get("LLAMA_KB_DB", str(DATA_DIR / "kb.sqlite3")))

GEN_URL = os.environ.get("LLAMA_KB_GEN", "http://127.0.0.1:8080")
EMB_URL = os.environ.get("LLAMA_KB_EMB", "http://127.0.0.1:8081")

LLAMA_SERVER = BIN_DIR / "llama-server.exe"
GEN_MODEL_LARGE = MODEL_DIR / "Qwen3-4B-Q4_K_M.gguf"
GEN_MODEL_SMALL = MODEL_DIR / "Qwen3-0.6B-Q4_K_M.gguf"
# Prefer the 4B model; fall back to the small one while the big download runs.
# start.bat pins the same choice via LLAMA_KB_GEN_FILE so config stays in sync
# with the process that is actually serving. Override to force a specific file.
_GEN_OVERRIDE = os.environ.get("LLAMA_KB_GEN_FILE", "").strip()
GEN_MODEL = (MODEL_DIR / _GEN_OVERRIDE if _GEN_OVERRIDE else
             (GEN_MODEL_LARGE if GEN_MODEL_LARGE.exists() else GEN_MODEL_SMALL))
EMB_MODEL = MODEL_DIR / "embeddinggemma-300M-Q8_0.gguf"

GEN_PORT = int(os.environ.get("LLAMA_KB_GEN_PORT", "8080"))
EMB_PORT = int(os.environ.get("LLAMA_KB_EMB_PORT", "8081"))
WEB_PORT = int(os.environ.get("LLAMA_KB_WEB_PORT", "7860"))

# Web UI / API bind address. Loopback-only by default: the knowledge base never
# leaves this PC. Set LLAMA_KB_HOST=0.0.0.0 explicitly to let phones on the
# same LAN in; the launcher then prints a warning and the LAN URL.
WEB_HOST = os.environ.get("LLAMA_KB_HOST", "127.0.0.1").strip() or "127.0.0.1"
LAN_MODE = WEB_HOST not in ("127.0.0.1", "localhost", "::1")
# Optional HTTP Basic auth (strongly recommended in LAN mode): user:password.
# Empty means no auth. Browsers cache the credential for all same-origin calls.
WEB_AUTH = os.environ.get("LLAMA_KB_AUTH", "").strip()

# Optional HTTPS so a phone on the LAN gets a *secure context* (needed before a
# browser will grant microphone access to /api/asr). Served on a separate port
# (default 7861) alongside plain HTTP (7860) so the launcher health check and the
# PC browser keep working. Auto-enabled when cert+key files exist; set
# LLAMA_KB_HTTPS=0 to disable. The self-signed cert must be installed/trusted on
# the phone for Chrome to treat the origin as secure (otherwise mic is denied).
CERT_FILE = Path(os.environ.get("LLAMA_KB_CERT", str(ROOT / "certs" / "llama_kb.crt")))
KEY_FILE = Path(os.environ.get("LLAMA_KB_KEY", str(ROOT / "certs" / "llama_kb.key")))
# The phone must trust the CA root, not the leaf: /cert serves this file.
# Fall back to the leaf for installations created before gen_cert.py existed.
CA_CERT_FILE = Path(os.environ.get("LLAMA_KB_CA_CERT",
                                  str(ROOT / "certs" / "llama_kb_ca.crt")))
HTTPS_PORT = int(os.environ.get("LLAMA_KB_HTTPS_PORT", "7861"))
_HTTPS_FLAG = os.environ.get("LLAMA_KB_HTTPS", "1").strip().lower()
# Wanted vs. actually usable are separate: server.main() refreshes the LAN
# certificate first (it may not exist yet), then flips HTTPS_ENABLED on.
HTTPS_WANTED = _HTTPS_FLAG not in ("0", "false", "no", "off")
HTTPS_ENABLED = (HTTPS_WANTED and CERT_FILE.is_file() and KEY_FILE.is_file())

GEN_CTX = int(os.environ.get("LLAMA_KB_GEN_CTX", "4096"))
# Chunk size must stay under the embedding server's physical batch limit
# (n_ubatch=512 tokens, ~858 CJK chars measured). 500 chars is safe even at
# ~1 token/char; 700 was too close and overflowed for dense (numbers / mixed
# CJK) content, which silently fell back to local-hash and forced "需重建".
CHUNK_SIZE = int(os.environ.get("LLAMA_KB_CHUNK", "500"))
CHUNK_OVERLAP = int(os.environ.get("LLAMA_KB_OVERLAP", "100"))
EMB_DIM = int(os.environ.get("LLAMA_KB_EMB_DIM", "768"))
FALLBACK_DIM = 256
# Offline hash vectors are useful for *search* when the embedding engine is
# down, but must never be written into the KB: they are 256-d while real
# vectors are 768-d, so such documents can never be retrieved by the live
# engine and silently pollute the corpus. Ingest therefore fails fast unless
# this is explicitly enabled (e.g. a deliberate offline-only corpus).
ALLOW_LOCAL_HASH_INGEST = os.environ.get(
    "LLAMA_KB_ALLOW_LOCAL_HASH_INGEST", "").strip().lower() in ("1", "true", "yes")
TOP_K = int(os.environ.get("LLAMA_KB_TOPK", "5"))

# Cosine score below which a hit is considered unrelated to the knowledge base.
# Measured on embeddinggemma-300M: real questions score 0.31-0.44, greetings
# and out-of-domain queries score 0.08-0.16. Feeding unrelated passages to a
# small local model makes it echo the prompt's source headers instead of
# answering, so weak hits never reach the generator.
RELEVANCE_GATE = float(os.environ.get("LLAMA_KB_GATE", "0.28"))

# Measured separation on the current corpus: real hits >= 0.666, off-topic
# (false) hits <= 0.573 (e.g. "你不需要定位吗" -> 展馆「有无蓝牙定位」0.573).
# Below this cut the snippets must never be shown to the generator — even a
# 4B model will quote them before correcting itself. 0.60 leaves a safety
# margin on both sides; 0.50 was too low and let literal-word false hits
# through as "real" matches.
WEAK_MATCH_CUTOFF = float(os.environ.get("LLAMA_KB_WEAK_CUT", "0.60"))

# --- Location for weather / "local" questions ----------------------------
# When the user asks 天气 without naming a city, the assistant must NOT serve
# a report for an unknown place. Set this to the machine's city (e.g. 长春),
# or use the engine-status panel; otherwise the public IP is geolocated and
# the answer says explicitly that the location is only an estimate.
# Empty = auto-detect from the public IP and tell the user about it.
WEATHER_CITY = os.environ.get("LLAMA_KB_CITY", "").strip()
LOCATE_TIMEOUT = int(os.environ.get("LLAMA_KB_LOCATE_TIMEOUT", "6"))

# A tab-separated Q&A row whose question matches the query verbatim is a
# finished answer; serve it directly above this score (no model rewrite).
EXACT_QA_GATE = float(os.environ.get("LLAMA_KB_EXACT_GATE", "0.70"))

# --- Hybrid retrieval (FTS5 trigram bm25 + vector) ------------------------
# Aligned with 智枢: bm25 0.4 + vector 0.6 on a candidate union, with either
# channel taking 1.0 when the other is unavailable. The fused value only
# decides ranking; the exposed `score` stays the raw cosine so RELEVANCE_GATE
# and the UI percentage keep their original meaning. Set LLAMA_KB_HYBRID=0 to
# fall back to pure vector search.
HYBRID_ENABLED = (os.environ.get("LLAMA_KB_HYBRID", "1").strip().lower()
                  not in ("0", "false", "no", "off"))
FTS_WEIGHT = float(os.environ.get("LLAMA_KB_FTS_WEIGHT", "0.4"))
VEC_WEIGHT = float(os.environ.get("LLAMA_KB_VEC_WEIGHT", "0.6"))
FTS_CANDIDATES = int(os.environ.get("LLAMA_KB_FTS_CANDIDATES", "40"))
# Language-consistency ranking bonus (NOT a score change). Applied only when a
# Chinese legal colloquialism triggers query expansion, so English questions
# are unaffected. 0.18 beats the ~0.02 cosine gap between an English chunk and
# the correct Chinese statute chunk without promoting unrelated Chinese text.
LANG_BOOST = float(os.environ.get("LLAMA_KB_LANG_BOOST", "0.18"))

# --- LLM query rewrite (P3, borrowed from hermes-agent) -------------------
# The generation model rewrites long/convoluted questions into a compact
# search string. The rewrite is an ADDITIONAL vector channel only (the FTS
# channel keeps the original query), is skipped for short queries, and fails
# silent on timeout/garbage — so it can raise recall but never remove hits.
# Set LLAMA_KB_QUERY_REWRITE=0 to disable (e.g. to shave latency on the 4B
# CPU model).
QUERY_REWRITE_ENABLED = (os.environ.get("LLAMA_KB_QUERY_REWRITE", "1")
                         .strip().lower() not in ("0", "false", "no", "off"))
# Dedicated, much shorter than GEN_TIMEOUT: a stalled rewrite must not slow
# a search. 10 s covers the 0.6B model easily (~1-2 s) and bounds the 4B.
QUERY_REWRITE_TIMEOUT = int(os.environ.get("LLAMA_KB_REWRITE_TIMEOUT", "10"))

# --- Long-term memory -----------------------------------------------------
# Turned on by default so the assistant gets smarter with use. Extraction is
# rule-based (no extra LLM call on a small CPU model); recall reuses the same
# embeddinggemma vectors as RAG. Set LLAMA_KB_MEMORY=0 to disable wholesale.
MEMORY_ENABLED = os.environ.get("LLAMA_KB_MEMORY", "1").strip() not in ("0", "false", "False")
# Recent dialogue turns fed back as context (short-term memory recall).
HISTORY_TURNS = int(os.environ.get("LLAMA_KB_HISTORY", "4"))
# Cross-session memories recalled and injected at the start of a new turn.
MEMORY_TOP_K = int(os.environ.get("LLAMA_KB_MEMORY_TOPK", "3"))
MEMORY_MIN_WEIGHT = float(os.environ.get("LLAMA_KB_MEMORY_MINW", "0.3"))
# Cosine floor for memory recall: below this a memory is unrelated to the
# query and is dropped instead of being force-recalled. Calibrated on
# embeddinggemma-300M short-pair cosines: real matches score 0.72-0.80,
# unrelated short queries 0.31-0.48, so 0.55 separates cleanly.
MEMORY_RECALL_GATE = float(os.environ.get("LLAMA_KB_MEMORY_GATE", "0.55"))
# Long-term forgetting: weight *= factor after >days of non-use.
MEMORY_DECAY_DAYS = int(os.environ.get("LLAMA_KB_MEMORY_DECAY_DAYS", "30"))
MEMORY_DECAY_FACTOR = float(os.environ.get("LLAMA_KB_MEMORY_DECAY", "0.9"))
# Contradiction detection: Jaccard similarity above which a new memory is
# treated as conflicting with an existing one (and the older one is retired).
MEMORY_JACCARD = float(os.environ.get("LLAMA_KB_MEMORY_JACCARD", "0.45"))

HTTP_TIMEOUT = int(os.environ.get("LLAMA_KB_TIMEOUT", "120"))
# Generation hard timeout. A 4B Q4 model on CPU evals ~20-44 tok/s and
# generates ~6.7 tok/s, so a 200-token answer plus a RAG prompt can take well
# over a minute (the old 45 s limit tripped urllib's TimeoutError on nearly
# every retrieval-heavy question). 120 s leaves room for both the prompt eval
# and the answer while still bounding a runaway slot.
GEN_TIMEOUT = int(os.environ.get("LLAMA_KB_GEN_TIMEOUT", "120"))
CHAT_TIMEOUT = int(os.environ.get("LLAMA_KB_CHAT_TIMEOUT", "20"))

# RAG context budget fed to the generator. Long retrieved fragments plus a slow
# local model are the top cause of "生成模型调用失败：timed out": five ~500-char
# passages already push the prompt past 1800 tokens (≈90 s of prompt eval on
# the 4B CPU model). Cap how many fragments enter the prompt and how long each
# may be; the full passages are still shown to the user in the references.
RAG_MAX_FRAGMENTS = int(os.environ.get("LLAMA_KB_RAG_FRAGMENTS", "3"))
RAG_FRAGMENT_CHARS = int(os.environ.get("LLAMA_KB_RAG_FRAG_CHARS", "240"))

# Agent tool loop (function calling). TOOLS_ENABLED gates the whole loop;
# TOOLS_RUN_PYTHON gates only the run_python tool (kept on by default but can
# be switched off in start.bat). The loop is capped to keep a runaway model
# from burning CPU forever.
TOOLS_ENABLED = (os.environ.get("LLAMA_KB_TOOLS", "1").strip().lower()
                 not in ("0", "false", "no", "off"))
TOOLS_RUN_PYTHON = (os.environ.get("LLAMA_KB_TOOLS_RUN_PYTHON", "1").strip().lower()
                    not in ("0", "false", "no", "off"))
# Per-owner workspace file tools (file_read / file_write / file_list): on by
# default for 4B+ models; LLAMA_KB_TOOLS_FILES=0 disables them.
TOOLS_FILES = (os.environ.get("LLAMA_KB_TOOLS_FILES", "1").strip().lower()
               not in ("0", "false", "no", "off"))
TOOLS_MAX_ITERS = int(os.environ.get("LLAMA_KB_TOOLS_MAX_ITERS", "4"))
TOOLS_TIMEOUT = int(os.environ.get("LLAMA_KB_TOOLS_TIMEOUT", "8"))

TEXT_EXT = {".md", ".markdown", ".txt", ".rst", ".log", ".csv", ".json",
            ".py", ".cpp", ".c", ".h", ".hpp", ".cc", ".cs", ".java", ".js",
            ".ts", ".tsx", ".jsx", ".go", ".rs", ".sh", ".bat", ".ps1",
            ".yaml", ".yml", ".toml", ".ini", ".sql", ".html", ".htm", ".xml"}
PDF_EXT = {".pdf"}
# Scanned images (OCR via RapidOCR, no text layer needed).
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
# Mixed PDFs: pages with less than this many text characters are OCR'd too.
OCR_MAX_PAGES = int(os.environ.get("LLAMA_KB_OCR_MAX_PAGES", "10"))
OCR_PAGE_MIN_CHARS = int(os.environ.get("LLAMA_KB_OCR_PAGE_MIN_CHARS", "12"))
# Scan-quality tuning: render DPI for PDF pages sent to RapidOCR. 200 is a
# good speed/quality balance; raise to 300 for small-print scans, lower to
# 150 for large-print pages on slow machines.
OCR_DPI = int(os.environ.get("LLAMA_KB_OCR_DPI", "200"))
# RapidOCR's detector loses small text: any image (or rendered page) whose
# SHORTER side is below this many pixels is upscaled to it before OCR.
# 640 measured best on a low-res probe (beats both no-prep and 960/1280);
# the detector internally caps its input side, so bigger targets only cost
# memory without gaining accuracy.
OCR_MIN_SIDE = int(os.environ.get("LLAMA_KB_OCR_MIN_SIDE", "640"))
DOCX_EXT = {".docx"}
# OOXML office documents (zip + XML, parsed with stdlib only).
PPTX_EXT = {".pptx", ".ppsx"}
XLSX_EXT = {".xlsx", ".xlsm", ".xltx", ".xltm"}
# Zip-based e-books / OpenDocument (LibreOffice) formats.
EPUB_EXT = {".epub"}
ODF_EXT = {".odt", ".ods", ".odp", ".ott", ".ots", ".otp"}
# Rich text (control-word based, parsed with stdlib regex).
RTF_EXT = {".rtf"}
# Legacy binary OLE formats - best-effort text extraction (many .doc/.xls/.ppt
# are actually RTF / HTML / XML in disguise, which we sniff and parse properly).
OLE_EXT = {".doc", ".xls", ".ppt"}

ALL_EXT = (TEXT_EXT | PDF_EXT | IMAGE_EXT | DOCX_EXT | PPTX_EXT | XLSX_EXT
           | EPUB_EXT | ODF_EXT | RTF_EXT | OLE_EXT)

MAX_FILE_BYTES = 40 * 1024 * 1024

# MeloTTS int8 emits peaks around 0.18 full scale (~-15 dBFS), which is easy
# to miss on a phone speaker at low media volume. Lift quiet clips to this
# peak before WAV encoding. Set to 0 to disable normalisation.
try:
    TTS_TARGET_PEAK = max(0.0, min(1.0, float(
        os.environ.get("LLAMA_KB_TTS_PEAK", "0.85"))))
except ValueError:
    TTS_TARGET_PEAK = 0.85
