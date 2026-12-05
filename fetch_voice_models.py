"""Download the local ASR / TTS models used by kb/voice.py.

All files come from hf-mirror.com and are stored under models/voice/.
The downloader uses parallel HTTP Range requests, keeps per-part files so an
interrupted run can resume, and verifies the final size against the mirror's
own file listing. Nothing is executed from the downloaded data.

Usage:
    python fetch_voice_models.py            # download missing files
    python fetch_voice_models.py --check    # only report what is missing
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "models" / "voice"
MIRROR = "https://hf-mirror.com/{repo}/resolve/main/{path}"

ASR_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
TTS_REPO = "csukuangfj/vits-melo-tts-zh_en"

# (repo, remote path, local relative path, exact byte size, #range parts)
# MeloTTS zh_en is a single female speaker, noticeably more natural than the
# old VITS aishell3 voice. From sherpa-onnx 1.12.15 the Chinese G2P rules are
# derived from lexicon.txt itself, so no jieba dict_dir is required.
FILES = [
    (ASR_REPO, "model.int8.onnx", "asr-model.int8.onnx", 239233841, 8),
    (ASR_REPO, "tokens.txt", "asr-tokens.txt", 315894, 1),
    (TTS_REPO, "model.int8.onnx", "tts-model.int8.onnx", 53517430, 4),
    (TTS_REPO, "lexicon.txt", "lexicon.txt", 6837671, 1),
    (TTS_REPO, "tokens.txt", "tts-tokens.txt", 655, 1),
    (TTS_REPO, "phone.fst", "dict/phone.fst", 88630, 1),
    (TTS_REPO, "date.fst", "dict/date.fst", 59154, 1),
    (TTS_REPO, "number.fst", "dict/number.fst", 64482, 1),
    (TTS_REPO, "new_heteronym.fst", "dict/new_heteronym.fst", 21974, 1),
]

PART_SIZE = 8 * 1024 * 1024  # 8 MiB per range request for large files


def url_for(repo: str, path: str) -> str:
    return MIRROR.format(repo=repo, path=path)


def ranges(size: int, parts: int) -> list[tuple[int, int]]:
    """Return inclusive [start, end] byte ranges."""
    if parts <= 1 or size < PART_SIZE * 2:
        return [(0, size - 1)]
    n = max(1, min(parts, (size + PART_SIZE - 1) // PART_SIZE))
    step = (size + n - 1) // n
    return [(i * step, min(size - 1, (i + 1) * step - 1))
            for i in range(n) if i * step < size]


def fetch_part(url: str, part_path: Path, start: int, end: int,
               total: int, session: requests.Session) -> None:
    want = end - start + 1
    have = part_path.stat().st_size if part_path.exists() else 0
    if have == want:
        return
    if have > want:
        part_path.unlink()
        have = 0
    last = None
    for attempt in range(4):
        # Every part, including the first one of a big file, MUST send Range.
        # Otherwise the mirror answers 200 with the whole file and we would
        # write a full copy into every shard.
        headers = {"Range": "bytes=%d-%d" % (start + have, end)}
        try:
            r = session.get(url, headers=headers, stream=True,
                            timeout=(20, 90), allow_redirects=True)
            if r.status_code not in (200, 206):
                raise RuntimeError("HTTP %d" % r.status_code)
            if r.status_code == 200 and want != total:
                raise RuntimeError("mirror ignored Range (HTTP 200); "
                                   "cannot download this shard safely")
            mode = "ab"
            if r.status_code == 200 and have:
                # Full file returned; restart this single-shard file.
                have = 0
                mode = "wb"
            with part_path.open(mode) as f:
                for chunk in r.iter_content(256 * 1024):
                    if chunk:
                        f.write(chunk)
                        have += len(chunk)
            if part_path.stat().st_size != want:
                raise RuntimeError("part size %d != %d" %
                                   (part_path.stat().st_size, want))
            return
        except Exception as exc:  # noqa: BLE001 - network retries
            last = exc
            have = part_path.stat().st_size if part_path.exists() else 0
            if have > want:
                part_path.unlink()
                have = 0
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("part %s failed: %s" % (part_path.name, last))


def download(repo: str, remote: str, local: str, size: int,
             parts: int, workers: int) -> str:
    dest = OUT / local
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        return "OK      %-30s %8.1f MB (已存在)" % (local, size / 1048576)
    url = url_for(repo, remote)
    spans = ranges(size, parts)
    session = requests.Session()
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=min(workers, len(spans))) as pool:
        futures = {}
        for i, (start, end) in enumerate(spans):
            part = dest.with_name(dest.name + ".part%d" % i)
            futures[pool.submit(fetch_part, url, part, start, end, size,
                               session)] = i
        done = 0
        for fut in as_completed(futures):
            fut.result()  # propagate failures
            done += 1
            print("  [%d/%d] %s" % (done, len(spans), local), flush=True)
    # Assemble in order.
    with dest.open("wb") as out:
        for i in range(len(spans)):
            part = dest.with_name(dest.name + ".part%d" % i)
            with part.open("rb") as f:
                while True:
                    buf = f.read(1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
            part.unlink()
    if dest.stat().st_size != size:
        raise RuntimeError("size mismatch for %s: %d != %d" %
                           (local, dest.stat().st_size, size))
    speed = size / 1048576 / max(0.1, time.time() - t0)
    return "DONE    %-30s %8.1f MB  (%.0f KB/s)" % (local, size / 1048576, speed * 1024)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only report missing files")
    ap.add_argument("--workers", type=int, default=4, help="parallel range requests")
    args = ap.parse_args()

    todo = []
    for repo, remote, local, size, parts in FILES:
        dest = OUT / local
        good = dest.exists() and dest.stat().st_size == size
        print(("OK      " if good else "MISSING ") + "%-30s %8.1f MB" %
              (local, size / 1048576), flush=True)
        if not good:
            todo.append((repo, remote, local, size, parts))
    if args.check:
        print("\n缺失 %d 个文件，共 %.1f MB" %
              (len(todo), sum(x[3] for x in todo) / 1048576))
        return 0
    if not todo:
        print("\n全部语音模型已就绪：%s" % OUT)
        return 0
    print("\n开始下载 %d 个文件，共 %.1f MB ..." %
          (len(todo), sum(x[3] for x in todo) / 1048576), flush=True)
    for item in todo:
        print(download(*item, workers=args.workers), flush=True)
    print("\n全部完成：%s" % OUT, flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n已中断；下次运行会自动续传。", flush=True)
        sys.exit(130)
    except Exception as exc:
        print("下载失败：%s" % exc, flush=True)
        sys.exit(1)
