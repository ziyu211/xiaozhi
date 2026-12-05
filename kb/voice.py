"""Fully local ASR / TTS built on sherpa-onnx (CPU, no network at runtime).

Two ONNX models live in ``models/voice``:

* SenseVoice (int8) - multilingual speech recognition (zh / en / ja / ko / yue)
* MeloTTS zh_en (int8) - natural Chinese / English speech synthesis
  (single female speaker; G2P is derived from lexicon.txt on sherpa >= 1.12.15)

The engines are loaded lazily on the first request, so starting the web app
does not pay for ~270 MB of model loading. All inference is in-process; no
audio ever leaves 127.0.0.1.
"""
from __future__ import annotations

import base64
import io
from collections import OrderedDict
import json
import os
import re
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

from . import config

# The runtime is vendored so the project stays portable / offline-installable.
_VENDOR = config.ROOT / "vendor"
if _VENDOR.is_dir() and str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(_VENDOR / "sherpa_onnx" / "lib"))
        except OSError:
            pass

VOICE_DIR = Path(os.environ.get("LLAMA_KB_VOICE_DIR",
                                str(config.MODEL_DIR / "voice")))
ASR_MODEL = VOICE_DIR / "asr-model.int8.onnx"
ASR_TOKENS = VOICE_DIR / "asr-tokens.txt"
TTS_MODEL = VOICE_DIR / "tts-model.int8.onnx"
TTS_LEXICON = VOICE_DIR / "lexicon.txt"
TTS_TOKENS = VOICE_DIR / "tts-tokens.txt"
TTS_DICT = VOICE_DIR / "dict"

ASR_SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = int(os.environ.get("LLAMA_KB_VOICE_MAX_SEC", "60"))
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_TTS_CHARS = int(os.environ.get("LLAMA_KB_TTS_CHARS", "120"))
ASR_THREADS = int(os.environ.get("LLAMA_KB_ASR_THREADS", "4"))
# Conversational TTS is CPU-bound and this box is slow (3-5x real-time on the
# int8 MeloTTS model). More ONNX threads does NOT help - it only adds thread
# pool overhead (measured: 2 threads = 7.1s, 4 = 7.7s, 8 = 8.4s for a 6-char
# clip). 2 threads is the sweet spot for the short first segment that
# determines time-to-first-sound.
TTS_THREADS = int(os.environ.get("LLAMA_KB_TTS_THREADS", "2"))

ASR_NAME = "SenseVoice 多语种识别 (int8)"
TTS_NAME = "MeloTTS 中文/英文合成 (int8)"

_LOCK = threading.RLock()          # guards lazy model construction
_ASR_LOCK = threading.Lock()      # serialises recognizer inference
_TTS_LOCK = threading.Lock()      # serialises synthesis + cache access
_CACHE: OrderedDict = OrderedDict()
_CACHE_MAX = 20
_ASR = None
_TTS = None
_META: dict[str, dict] = {
    "asr": {"loaded": False, "error": "", "load_seconds": 0.0, "calls": 0},
    "tts": {"loaded": False, "error": "", "load_seconds": 0.0,
            "calls": 0, "cache_hits": 0},
}


class VoiceError(RuntimeError):
    """User-facing voice engine failure (missing model, bad audio, etc.)."""


# ---------------------------------------------------------------------------
# Runtime / status
# ---------------------------------------------------------------------------

def _runtime() -> tuple[object, str]:
    try:
        import sherpa_onnx  # type: ignore
        return sherpa_onnx, getattr(sherpa_onnx, "__version__", "unknown")
    except Exception as exc:  # pragma: no cover - depends on local install
        raise VoiceError("本地语音运行库不可用：%s（请检查 vendor/sherpa_onnx）" % exc)


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _files_ready(kind: str) -> bool:
    if kind == "asr":
        return ASR_MODEL.is_file() and ASR_TOKENS.is_file() and _size(ASR_MODEL) > 1024
    return all(p.is_file() for p in
               (TTS_MODEL, TTS_LEXICON, TTS_TOKENS,
                TTS_DICT / "phone.fst")) and _size(TTS_MODEL) > 1024


def _describe(kind: str) -> dict:
    m = _META[kind]
    if kind == "asr":
        files = [ASR_MODEL, ASR_TOKENS]
        info = {
            "name": ASR_NAME, "task": "语音识别 ASR",
            "model_file": ASR_MODEL.name,
            "languages": "中文 / 英文 / 日文 / 韩文 / 粤语",
            "sample_rate": ASR_SAMPLE_RATE,
            "detail": "非流式整段转写，use_itn 自动加标点与数字规整",
        }
    else:
        files = [TTS_MODEL, TTS_LEXICON, TTS_TOKENS,
                 TTS_DICT / "phone.fst", TTS_DICT / "date.fst",
                 TTS_DICT / "number.fst", TTS_DICT / "new_heteronym.fst"]
        info = {
            "name": TTS_NAME, "task": "语音合成 TTS",
            "model_file": TTS_MODEL.name,
            "languages": "中文 / 英文（单一女声）",
            "sample_rate": (_TTS.sample_rate if _TTS is not None else 44100),
            "num_speakers": (_TTS.num_speakers if _TTS is not None else 0),
            "detail": "MeloTTS 声学模型 + 中文词典/数字日期规则，CPU 合成，"
                      "音色比 VITS aishell3 更自然",
        }
    info.update({
        "ready": _files_ready(kind),
        "loaded": bool(m["loaded"]),
        "error": m["error"],
        "load_seconds": m["load_seconds"],
        "calls": m["calls"],
        "size": sum(_size(p) for p in files),
        "path": str(VOICE_DIR),
        "files": [{"name": p.name, "exists": p.is_file(), "size": _size(p)}
                  for p in files],
        "missing": [p.name for p in files if not p.is_file()],
    })
    return info


def status() -> dict:
    """Lightweight status; never triggers a model load."""
    try:
        _, version = _runtime()
        runtime = {"ok": True, "sherpa_onnx": version, "device": "CPU",
                   "vendor": str(_VENDOR), "local_only": True, "error": ""}
    except VoiceError as exc:
        runtime = {"ok": False, "sherpa_onnx": "", "device": "CPU",
                   "vendor": str(_VENDOR), "local_only": True, "error": str(exc)}
    asr, tts = _describe("asr"), _describe("tts")
    return {
        "ok": True,
        "runtime": runtime,
        "asr": asr,
        "tts": tts,
        "ready": bool(runtime["ok"] and asr["ready"] and tts["ready"]),
        "limits": {"max_audio_seconds": MAX_AUDIO_SECONDS,
                   "max_audio_bytes": MAX_AUDIO_BYTES,
                   "max_tts_chars": MAX_TTS_CHARS,
                   "asr_sample_rate": ASR_SAMPLE_RATE},
        "note": "语音模型在进程内推理，不监听额外端口，不调用任何云端接口；"
                "CPU 合成约为 1.2-1.5 倍实时，长文本自动截取前 %d 字。" % MAX_TTS_CHARS,
    }


def summary() -> dict:
    """Compact status for /api/status (no heavy work)."""
    return {
        "available": _VENDOR.is_dir(),
        "asr_ready": _files_ready("asr"),
        "tts_ready": _files_ready("tts"),
        "asr_loaded": _META["asr"]["loaded"],
        "tts_loaded": _META["tts"]["loaded"],
        "asr_name": ASR_NAME if _files_ready("asr") else "",
        "tts_name": TTS_NAME if _files_ready("tts") else "",
    }


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_asr():
    global _ASR
    if _ASR is not None:
        return _ASR
    with _LOCK:
        if _ASR is not None:
            return _ASR
        if not _files_ready("asr"):
            raise VoiceError("ASR 模型未就绪，请先运行 python fetch_voice_models.py 下载模型")
        sherpa, _ = _runtime()
        t0 = time.time()
        try:
            _ASR = sherpa.OfflineRecognizer.from_sense_voice(
                model=str(ASR_MODEL), tokens=str(ASR_TOKENS),
                num_threads=ASR_THREADS, sample_rate=ASR_SAMPLE_RATE,
                use_itn=True, language="auto", debug=False, provider="cpu")
        except Exception as exc:
            _META["asr"]["error"] = str(exc)
            raise VoiceError("ASR 模型加载失败：%s" % exc)
        _META["asr"].update(loaded=True, error="", load_seconds=round(time.time() - t0, 2))
        return _ASR


def _load_tts():
    global _TTS
    if _TTS is not None:
        return _TTS
    with _LOCK:
        if _TTS is not None:
            return _TTS
        if not _files_ready("tts"):
            raise VoiceError("TTS 模型未就绪，请先运行 python fetch_voice_models.py 下载模型")
        sherpa, _ = _runtime()
        t0 = time.time()
        try:
            # From sherpa-onnx 1.12.15 the Chinese G2P rules are derived from
            # lexicon.txt itself, so no dict_dir / jieba is needed here.
            model_cfg = sherpa.OfflineTtsModelConfig(
                vits=sherpa.OfflineTtsVitsModelConfig(
                    model=str(TTS_MODEL), lexicon=str(TTS_LEXICON),
                    tokens=str(TTS_TOKENS)),
                num_threads=TTS_THREADS, debug=False, provider="cpu")
            rules = ",".join(str(TTS_DICT / f) for f in
                             ("date.fst", "number.fst", "new_heteronym.fst")
                             if (TTS_DICT / f).is_file())
            cfg = sherpa.OfflineTtsConfig(model=model_cfg, rule_fsts=rules,
                                          max_num_sentences=2, silence_scale=0.2)
            if not cfg.validate():
                raise RuntimeError("TTS 配置校验失败（检查 lexicon / dict_dir / tokens）")
            _TTS = sherpa.OfflineTts(cfg)
        except Exception as exc:
            _META["tts"]["error"] = str(exc)
            raise VoiceError("TTS 模型加载失败：%s" % exc)
        _META["tts"].update(loaded=True, error="", load_seconds=round(time.time() - t0, 2))
        return _TTS


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def decode_wav(raw: bytes) -> np.ndarray:
    """Decode mono PCM WAV into float32 samples at 16 kHz."""
    if not raw:
        raise VoiceError("没有收到音频数据")
    if len(raw) > MAX_AUDIO_BYTES:
        raise VoiceError("音频超过 %d MB 限制" % (MAX_AUDIO_BYTES // 1048576))
    try:
        with wave.open(io.BytesIO(raw), "rb") as w:
            channels, width, rate, frames = (w.getnchannels(), w.getsampwidth(),
                                             w.getframerate(), w.getnframes())
            data = w.readframes(frames)
    except Exception as exc:
        raise VoiceError("无法解析 WAV 音频：%s（请使用 16 位 PCM、16 kHz 单声道）" % exc)
    if rate <= 0 or not data:
        raise VoiceError("音频为空或采样率无效")
    if width == 2:
        a = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        a = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    elif width == 4:
        a = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise VoiceError("不支持 %d 位采样，请使用 16 位 PCM WAV" % (width * 8))
    if channels > 1:
        usable = (len(a) // channels) * channels
        a = a[:usable].reshape(-1, channels).mean(axis=1)
    seconds = len(a) / rate
    if seconds > MAX_AUDIO_SECONDS:
        raise VoiceError("录音 %.1f 秒，超过 %d 秒上限" % (seconds, MAX_AUDIO_SECONDS))
    if seconds < 0.12:
        raise VoiceError("录音太短（%.2f 秒），请说一句完整的话" % seconds)
    if rate != ASR_SAMPLE_RATE:
        target = max(1, int(round(len(a) * ASR_SAMPLE_RATE / rate)))
        a = np.interp(np.linspace(0, len(a) - 1, target),
                      np.arange(len(a)), a).astype(np.float32)
    return np.ascontiguousarray(a, dtype=np.float32)


def encode_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def normalize_gain(samples: np.ndarray, target: float = 0.85,
                   min_peak: float = 0.005,
                   max_gain: float = 64.0) -> tuple[np.ndarray, float]:
    """Lift quiet TTS output so a phone speaker can actually be heard.

    The int8 MeloTTS model peaks anywhere from ~0.05 FS (two-character reply)
    to ~0.19 FS (long sentence), i.e. -26 to -14 dBFS. Normalising *every*
    non-silent clip to ``target`` full scale gives consistent loudness with no
    clipping (peak * gain <= target). A fixed gain cap would leave short
    replies quiet, so only genuinely broken / near-silent clips are skipped;
    ``max_gain`` is a defensive bound, not the working limit.
    """
    a = np.asarray(samples, dtype=np.float32)
    if not len(a) or target <= 0:
        return a, 1.0
    peak = float(np.max(np.abs(a)))
    if peak < min_peak:          # essentially silence: amplifying adds only hiss
        return a, 1.0
    gain = min(max_gain, target / peak)
    if gain <= 1.05:
        return a, 1.0
    return np.clip(a * gain, -1.0, 1.0).astype(np.float32), round(gain, 2)


_TAG = re.compile(r"<\|[^|]*\|>")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\ufe0f]")
_WS = re.compile(r"\s+")


def _clean_asr(text: str) -> str:
    text = _TAG.sub("", text or "")
    text = _EMOJI.sub("", text)
    return _WS.sub(" ", text).strip()


# Strip formatting that would be read aloud as noise.
_TTS_RULES = [
    (re.compile(r"```[\s\S]*?```"), " "),
    (re.compile(r"^\s*【片段[^】]*】.*$", re.M), " "),
    (re.compile(r"^\s*(来源|参考资料|参考片段|引用)[:：].*$", re.M), " "),
    (re.compile(r"\[\d+(?:\s*[,，]\s*\d+)*\]"), " "),
    (re.compile(r"https?://\S+"), " "),
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), " "),
    (re.compile(r"[*_`>|#~]"), " "),
    (re.compile(r"\s+"), " "),
]


def clean_for_tts(text: str, limit: int = MAX_TTS_CHARS) -> str:
    out = text or ""
    for pattern, repl in _TTS_RULES:
        out = pattern.sub(repl, out)
    out = out.strip(" \t\r\n-—·")
    if len(out) > limit:
        cut = out[:limit]
        stop = max(cut.rfind(c) for c in "。！？；\n.!?;")
        out = cut[:stop + 1] if stop > limit // 2 else cut
    return out.strip()


# ---------------------------------------------------------------------------
# Telephone normalisation
# ---------------------------------------------------------------------------
# MeloTTS drives numbers through number.fst (Chinese *numeric* reading), so a
# phone like 0431-81885556 is read as one huge number ("四百三十一亿...") and
# the leading 0 is swallowed. Windows SAPI instead has phone-aware heuristics
# and reads it digit-by-digit in segments. To match that (and stay offline),
# we rewrite obvious phone patterns into a digit-by-digit Chinese string that
# MeloTTS pronounces clearly. The pattern is deliberately conservative so
# ordinary numbers (amounts, years, counts, decimals, dates) are untouched.

_PHONE_DIGIT = "零一二三四五六七八九"
_PHONE_RE = re.compile(
    r"(?<!\d)(?:"
    r"0\d{2,3}[- ]?\d{7,8}"      # 座机: 0区号(-)号码
    r"|1[3-9]\d{9}"              # 手机: 1[3-9] + 9 位
    r"|400[- ]?\d{3}[- ]?\d{4}"  # 400 服务号
    r"|800[- ]?\d{3}[- ]?\d{4}"  # 800 服务号
    r")(?!\d)")


def _phone_to_readable(m: re.Match) -> str:
    s = m.group(0)
    out = []
    for ch in s:
        if ch.isdigit():
            out.append(_PHONE_DIGIT[int(ch)])
        elif ch in "- ":
            out.append("，")  # keep the segment boundary as a short pause
    return "".join(out)


def normalize_phones(text: str) -> str:
    """Rewrite phone-like digit runs into digit-by-digit Chinese for TTS.

    Non-phone numbers (amounts, years, counts, decimals, dates) are left
    untouched, so number.fst / date.fst still read them naturally.
    """
    return _PHONE_RE.sub(_phone_to_readable, text or "")


# ---------------------------------------------------------------------------
# Public inference API
# ---------------------------------------------------------------------------

def warm() -> dict:
    """Pre-load ASR + TTS engines so the first turn does not pay model load.

    Called as soon as a voice call starts; the ~3 s model load then overlaps
    with the user getting the mic / starting to speak instead of sitting in
    the critical path of the first answer. Safe to call repeatedly.
    """
    out = {"asr": False, "tts": False, "errors": []}
    try:
        _load_asr(); out["asr"] = True
    except VoiceError as exc:
        out["errors"].append("asr: %s" % exc)
    try:
        _load_tts(); out["tts"] = True
    except VoiceError as exc:
        out["errors"].append("tts: %s" % exc)
    return out


def transcribe(raw: bytes) -> dict:
    """Transcribe a WAV payload (or a JSON base64 payload) to text."""
    if raw[:1] in (b"{", b"["):
        try:
            obj = json.loads(raw.decode("utf-8"))
            raw = base64.b64decode(obj.get("audio", ""), validate=True)
        except Exception as exc:
            raise VoiceError("JSON 音频解析失败：%s" % exc)
    samples = decode_wav(raw)
    recognizer = _load_asr()
    t0 = time.time()
    try:
        with _ASR_LOCK:
            stream = recognizer.create_stream()
            stream.accept_waveform(ASR_SAMPLE_RATE, samples)
            recognizer.decode_stream(stream)
            text = _clean_asr(stream.result.text)
    except Exception as exc:
        _META["asr"]["error"] = str(exc)
        raise VoiceError("语音识别失败：%s" % exc)
    _META["asr"]["calls"] += 1
    return {"ok": bool(text), "text": text,
            "duration": round(len(samples) / ASR_SAMPLE_RATE, 2),
            "sample_rate": ASR_SAMPLE_RATE, "model": ASR_NAME,
            "elapsed": round(time.time() - t0, 2)}


def synthesize(text: str, speaker: int = 0, speed: float = 1.0) -> dict:
    """Synthesize Chinese text; returns WAV bytes plus metadata."""
    cleaned = normalize_phones(clean_for_tts(text))
    if not cleaned:
        raise VoiceError("没有可朗读的文字内容")
    tts = _load_tts()
    sid = max(0, int(speaker))
    if getattr(tts, "num_speakers", 1) > 1:
        sid %= tts.num_speakers
    rate = min(2.0, max(0.5, float(speed)))
    key = (cleaned, sid, rate)
    t0 = time.time()
    with _TTS_LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            _CACHE.move_to_end(key)
            _META["tts"]["cache_hits"] += 1
            return {**cached, "cached": True, "elapsed": 0.0}
        try:
            audio = tts.generate(cleaned, sid=sid, speed=rate)
            samples = np.asarray(audio.samples, dtype=np.float32)
            sample_rate = int(audio.sample_rate)
        except Exception as exc:
            _META["tts"]["error"] = str(exc)
            raise VoiceError("语音合成失败：%s" % exc)
    if not len(samples):
        raise VoiceError("合成结果为空，请换一段文字重试")
    samples, gain = normalize_gain(samples, config.TTS_TARGET_PEAK)
    result = {"ok": True, "wav": encode_wav(samples, sample_rate),
              "sample_rate": sample_rate, "text": cleaned,
              "duration": round(len(samples) / sample_rate, 2),
              "speaker": sid, "speed": rate, "model": TTS_NAME,
              "gain": gain,
              "elapsed": round(time.time() - t0, 2), "cached": False}
    _META["tts"]["calls"] += 1
    _CACHE[key] = {k: v for k, v in result.items() if k not in ("elapsed", "cached")}
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return result
