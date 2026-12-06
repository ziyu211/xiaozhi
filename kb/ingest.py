"""Document extraction and chunking. Stdlib only (zipfile / XML / HTML), plus
optional PDF libraries (PyMuPDF / pypdf / pdfminer) and offline OCR (RapidOCR)
for scanned PDFs / images. Supports plain text + code, PDF, images, and the
common office / ebook formats: docx, pptx, xlsx, epub, odt/ods/odp, rtf, and
best-effort legacy binary doc/xls/ppt (many of which are actually RTF / HTML /
XML)."""
from __future__ import annotations

import hashlib
import html.parser
import io
import logging
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Callable
from xml.etree import ElementTree as ET

from . import config, store
from .util import norm_path

TEXT_EXT = config.TEXT_EXT
PDF_EXT = config.PDF_EXT
IMAGE_EXT = config.IMAGE_EXT
DOCX_EXT = config.DOCX_EXT
# Loaded once per process: starting RapidOCR costs ~1 s (model + ONNX session).
_OCR_ENGINE = None
_LOG = logging.getLogger(__name__)

# Leading YAML front-matter of Markdown corpora (---\nid: ...\n---\n).
_FM_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n?", re.DOTALL)
PPTX_EXT = config.PPTX_EXT
XLSX_EXT = config.XLSX_EXT
EPUB_EXT = config.EPUB_EXT
ODF_EXT = config.ODF_EXT
RTF_EXT = config.RTF_EXT
OLE_EXT = config.OLE_EXT
ALL_EXT = config.ALL_EXT


class _HTMLText(html.parser.HTMLParser):
    SKIP = {"script", "style", "noscript"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        if tag in ("p", "div", "br", "li", "h1", "h2", "h3", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag in ("p", "div", "li", "tr"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def _looks_text(text: str) -> bool:
    if not text:
        return False
    good = sum(1 for ch in text[:2048]
               if ch.isprintable() or ch in "\r\n\t")
    return good / min(len(text), 2048) > 0.90


def _decode_text(raw: bytes) -> str:
    """Decode a *text* file; reject binary instead of inventing latin-1 noise.

    The old latin-1 fallback could decode any byte sequence, so a .exe / .zip
    was silently indexed as mojibake. UTF-8 also accepts UTF-16LE ASCII (NUL
    is a valid byte), so detect UTF-16 before the single-byte codecs.
    """
    if not raw:
        return ""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "replace")
    sample = raw[:4096]
    nul = sample.count(0)
    if nul:
        if sample[1::2].count(0) > len(sample) // 4:
            return raw.decode("utf-16-le", "replace")
        raise ValueError("疑似二进制文件，已跳过（含 NUL 字节）")
    control = sum(1 for b in sample if b < 9 or 13 < b < 32)
    if control / len(sample) > 0.05:
        raise ValueError("疑似二进制文件，已跳过（控制字符过多）")
    for enc in ("utf-8-sig", "utf-8"):
        try:
            text = raw.decode(enc)
            if _looks_text(text):
                return text
        except UnicodeDecodeError:
            continue
    for enc in ("gb18030",):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("gb18030", "replace")

def _read_text(path: Path) -> str:
    return _decode_text(path.read_bytes())


def _ocr_engine():
    """Return a cached offline RapidOCR engine (1.x or 2.x API compatible)."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # 1.x
        except ImportError:
            from rapidocr import RapidOCR  # 2.x
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _prep_for_ocr(img):
    """Upscale images whose SHORTER side is below config.OCR_MIN_SIDE.

    RapidOCR's text detector reliably finds characters only above a minimum
    pixel size; low-resolution scans (phone photos, small screenshots) gain
    a lot from a clean cubic upscale. Uses cv2 when available, falls back to
    PIL so the path still works if OpenCV is missing.
    """
    h, w = img.shape[:2]
    target = max(1, config.OCR_MIN_SIDE)
    short = min(h, w)
    if short <= 0 or short >= target:
        return img
    scale = target / short
    try:
        import cv2
        resized = cv2.resize(img, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_CUBIC)
        if resized is not None and resized.size:
            return resized
    except Exception:
        pass
    try:
        import numpy as np
        from PIL import Image
        im = Image.fromarray(img[:, :, ::-1])  # BGR -> RGB
        im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        return np.array(im)[:, :, ::-1].copy()  # back to BGR
    except Exception:
        return img


def _ocr_call(engine, image) -> str:
    """Normalise RapidOCR output to plain text, one line per detected box."""
    out = engine(image)
    if hasattr(out, "txts"):  # RapidOCR 2.x: RapidOCROutput
        return "\n".join(str(t).strip() for t in (out.txts or ()) if str(t).strip())
    result = out[0] if isinstance(out, (list, tuple)) and out else out
    lines: list[str] = []
    for item in (result or []):
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            text = str(item[1]).strip()
        elif isinstance(item, dict):
            text = str(item.get("text", "")).strip()
        elif isinstance(item, str):
            text = item.strip()
        else:
            continue
        if text:
            lines.append(text)
    return "\n".join(lines)


def _ocr_pdf_pages(path: Path, indices: list[int] | None = None,
                   dpi: int | None = None) -> dict[int, str]:
    """OCR selected (or all) PDF pages locally; returns {page_index: text}."""
    try:
        import pymupdf as fitz  # PyMuPDF >= 2
    except ImportError:
        import fitz  # PyMuPDF 1.x
    import numpy as np
    if dpi is None:
        dpi = config.OCR_DPI
    engine = _ocr_engine()
    wanted = set(indices) if indices is not None else None
    out: dict[int, str] = {}
    with fitz.open(str(path)) as doc:
        for i, page in enumerate(doc):
            if wanted is not None and i not in wanted:
                continue
            pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n)
            if img.shape[2] == 4:
                img = img[:, :, :3]
            # OpenCV expects BGR; PyMuPDF gives RGB. Low-DPI renders of
            # small-print pages are upscaled to the detector's comfort zone.
            out[i] = _ocr_call(engine, _prep_for_ocr(img[:, :, ::-1]))
    return out


def _ocr_pdf(path: Path, dpi: int | None = None) -> str:
    """Render every PDF page to an image and OCR it locally (offline)."""
    pages = _ocr_pdf_pages(path, None, dpi)
    return "\n\n".join(pages[i] for i in sorted(pages) if pages[i].strip())


def _read_image(path: Path) -> str:
    """OCR a standalone scanned image (png / jpg / tiff / ...)."""
    import numpy as np
    data = path.read_bytes()
    img = None
    try:
        import cv2
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                           cv2.IMREAD_COLOR)
    except Exception:
        pass
    if img is None:
        try:
            from PIL import Image
            with Image.open(path) as im:
                img = np.array(im.convert("RGB"))[:, :, ::-1].copy()
        except Exception:
            return ""
    return _ocr_call(_ocr_engine(), _prep_for_ocr(img))


def _read_pdf(path: Path) -> str:
    """Extract text with fallbacks: PyMuPDF -> pypdf -> pdfminer -> OCR.

    PyMuPDF 2.x renamed ``fitz`` to ``pymupdf`` (the old alias still works but
    emits a deprecation warning), so prefer the new module name and fall back
    to 1.x. Empty-password encrypted PDFs are decrypted before extraction; a
    scanned PDF without a text layer is rendered and passed through offline
    RapidOCR (degrades to "" when OCR is not installed).
    """
    first_error = None
    try:
        try:
            import pymupdf as fitz  # type: ignore  (PyMuPDF >= 2)
        except ImportError:
            import fitz  # type: ignore  (PyMuPDF 1.x alias)
        with fitz.open(str(path)) as doc:
            page_texts = [p.get_text("text") or "" for p in doc]
        text = "\n\n".join(page_texts)
        if text.strip():
            # Mixed PDF: a scanned attachment/chart page has no text layer.
            # OCR only the blank/low-text pages, keeping their original text.
            blanks = [i for i, t in enumerate(page_texts)
                      if len((t or "").strip()) < config.OCR_PAGE_MIN_CHARS]
            if blanks:
                try:
                    picked = blanks[:config.OCR_MAX_PAGES]
                    ocred = _ocr_pdf_pages(path, picked)
                    for i in picked:
                        extra = (ocred.get(i) or "").strip()
                        if extra:
                            page_texts[i] = (
                                (page_texts[i] or "").strip()
                                + "\n【第 %d 页(OCR)】\n" % (i + 1) + extra
                            ).strip()
                    if len(blanks) > len(picked):
                        page_texts.append(
                            "【OCR 页数超限：共 %d 页需 OCR，仅处理前 %d 页】"
                            % (len(blanks), len(picked)))
                    text = "\n\n".join(page_texts)
                except Exception:
                    pass
            return text
    except Exception:
        pass
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        try:
            reader.decrypt("")
        except Exception:
            pass
        text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        if text.strip():
            return text
    except ImportError:
        pass
    except Exception as e:
        first_error = e
    else:
        first_error = None
    try:
        from pdfminer.high_level import extract_text as pdfminer_text  # type: ignore
        text = pdfminer_text(str(path))
        if text.strip():
            return text
    except Exception:
        pass
    # No text layer at all: this is likely a scan. Render and OCR locally.
    # A missing OCR engine degrades quietly to the old empty-text behaviour.
    try:
        ocr_text = _ocr_pdf(path)
        if ocr_text.strip():
            return ocr_text
    except Exception:
        _LOG.warning("OCR failed for %s (scanned pages will be empty)",
                     path, exc_info=True)
    if first_error:
        raise RuntimeError("PDF 解析失败（pypdf/fitz/pdfminer/OCR 均无有效文本）：%s"
                           % first_error)
    return ""


def _docx_text(el: ET.Element, ns: str) -> str:
    """Text of a paragraph/cell, including tabs and line breaks."""
    parts: list[str] = []
    for node in el.iter():
        tag = node.tag.rsplit("}", 1)[-1]
        if tag == "t":
            parts.append(node.text or "")
        elif tag == "tab":
            parts.append("\t")
        elif tag in ("br", "cr"):
            parts.append("\n")
    return "".join(parts).strip()


def _read_docx(path: Path) -> str:
    """Paragraphs + tables + headers/footers, in document order."""
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        targets = [n for n in names
                   if (n == "word/document.xml"
                       or n.startswith("word/header")
                       or n.startswith("word/footer"))
                   and n.endswith(".xml")]
        blocks: list[str] = []
        for name in sorted(targets, key=lambda n: (n != "word/document.xml", n)):
            try:
                root = ET.fromstring(z.read(name))
            except ET.ParseError:
                continue
            body = next((el for el in root.iter() if el.tag == ns + "body"), root)
            for child in body:
                tag = child.tag
                if tag == ns + "p":
                    line = _docx_text(child, ns)
                    if line:
                        blocks.append(line)
                elif tag == ns + "tbl":
                    rows: list[str] = []
                    for tr in child.iter(ns + "tr"):
                        cells = [_docx_text(tc, ns) for tc in tr.findall(ns + "tc")]
                        if any(cells):
                            rows.append(" | ".join(cells))
                    if rows:
                        blocks.append("\n".join(rows))
        return "\n".join(blocks)


def _html_to_text(html_text: str) -> str:
    p = _HTMLText()
    p.feed(html_text)
    return "".join(p.parts)


def _num_key(name: str) -> int:
    m = re.search(r"(\d+)", name.rsplit("/", 1)[-1])
    return int(m.group(1)) if m else 0


def _read_pptx(path: Path) -> str:
    ns = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    parts: list[str] = []
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        for pat, label in (("ppt/slides/slide", ""),
                           ("ppt/notesSlides/notesSlide", "[备注] ")):
            files = sorted((n for n in names
                            if re.match(re.escape(pat) + r"\d+\.xml$", n)),
                           key=_num_key)
            for fn in files:
                root = ET.fromstring(z.read(fn))
                text = "".join(t.text or "" for t in root.iter(ns + "t")).strip()
                if text:
                    parts.append(label + text)
    return "\n\n".join(parts)


def _col_index(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch.upper()) - 64)
    return n


def _xlsx_sheet_order(z: zipfile.ZipFile, names: list[str]) -> list[tuple[str, str]]:
    """(visible sheet name, part path) in workbook order; fallback to file order."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    if "xl/workbook.xml" in names:
        try:
            rels: dict[str, str] = {}
            if "xl/_rels/workbook.xml.rels" in names:
                rroot = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
                for rel in rroot:
                    rels[rel.get("Id") or ""] = rel.get("Target") or ""
            wb = ET.fromstring(z.read("xl/workbook.xml"))
            order: list[tuple[str, str]] = []
            for sh in wb.iter(ns + "sheet"):
                target = rels.get(sh.get(rel_ns + "id") or "", "").lstrip("/")
                if not target.startswith("xl/"):
                    target = "xl/" + target
                if target in names:
                    order.append((sh.get("name") or "Sheet", target))
            if order:
                return order
        except ET.ParseError:
            pass
    return [(n, n) for n in sorted(
        (n for n in names if re.match(r"xl/worksheets/sheet\d+\.xml$", n)),
        key=_num_key)]


def _read_xlsx(path: Path) -> str:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.iter(ns + "si"):
                shared.append("".join(t.text or "" for t in si.iter(ns + "t")))
        parts: list[str] = []
        for sheet_name, fn in _xlsx_sheet_order(z, names):
            root = ET.fromstring(z.read(fn))
            cells: list[tuple[int, int, str]] = []
            for c in root.iter(ns + "c"):
                ref = c.get("r") or ""
                m = re.match(r"([A-Z]+)(\d+)", ref)
                if not m:
                    continue
                col = _col_index(m.group(1))
                row = int(m.group(2))
                t = c.get("t")
                v = c.find(ns + "v")
                isel = c.find(ns + "is")
                val = ""
                if v is not None and v.text:
                    if t == "s":
                        try:
                            val = shared[int(v.text)]
                        except (ValueError, IndexError):
                            val = v.text
                    elif t == "b":
                        val = "TRUE" if v.text == "1" else "FALSE"
                    else:
                        val = v.text
                elif isel is not None:
                    val = "".join(x.text or "" for x in isel.iter(ns + "t"))
                if val:
                    cells.append((row, col, val))
            rows: dict[int, dict[int, str]] = {}
            for row, col, val in cells:
                rows.setdefault(row, {})[col] = val
            lines = []
            for row in sorted(rows):
                line = "\t".join(rows[row][c] for c in sorted(rows[row]))
                if line.strip():
                    lines.append(line)
            if lines:
                parts.append("### " + sheet_name)
                parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _epub_opf_path(z: zipfile.ZipFile, names: list[str]) -> str | None:
    if "META-INF/container.xml" not in names:
        return None
    try:
        root = ET.fromstring(z.read("META-INF/container.xml"))
    except ET.ParseError:
        return None
    for el in root.iter():
        if el.tag.rsplit("}", 1)[-1] == "rootfile":
            p = el.get("full-path")
            if p and p in names:
                return p
    return None


def _epub_resolve(base: str, href: str) -> str:
    href = href.split("#")[0]
    if href.startswith("/"):
        return href.lstrip("/")
    parts = ((base + "/" + href) if base else href).split("/")
    out: list[str] = []
    for p in parts:
        if p == "..":
            if out:
                out.pop()
        elif p and p != ".":
            out.append(p)
    return "/".join(out)


def _read_epub(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        opf = _epub_opf_path(z, names)
        docs: list[str] = []
        if opf:
            base = opf.rsplit("/", 1)[0] if "/" in opf else ""
            try:
                root = ET.fromstring(z.read(opf))
            except ET.ParseError:
                root = None
            if root is not None:
                manifest: dict[str, str] = {}
                spine: list[str] = []
                for el in root.iter():
                    tag = el.tag.rsplit("}", 1)[-1]
                    if tag == "item":
                        manifest[el.get("id")] = el.get("href")
                    elif tag == "itemref":
                        spine.append(el.get("idref"))
                for ref in spine:
                    href = manifest.get(ref)
                    if href:
                        full = _epub_resolve(base, href)
                        if full in names:
                            docs.append(full)
        if not docs:
            def _chapter_key(name: str):
                return [int(x) if x.isdigit() else x.lower()
                        for x in re.split(r"(\d+)", name)]
            docs = sorted((n for n in names
                           if n.lower().endswith((".xhtml", ".html", ".htm"))),
                          key=_chapter_key)
        parts: list[str] = []
        for fn in docs:
            text = _html_to_text(_decode_text(z.read(fn)))
            if text.strip():
                parts.append(text)
    return "\n\n".join(parts)


_ODF_NS = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"


def _odf_text(el: ET.Element) -> str:
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        tag = node.tag.rsplit("}", 1)[-1]
        if tag == "s":
            parts.append(" " * (int(node.get(_ODF_NS + "c") or "1")))
        elif tag == "tab":
            parts.append("\t")
        elif tag == "line-break":
            parts.append("\n")
        else:
            if node.text:
                parts.append(node.text)
            for child in node:
                walk(child)
        # Tail text between elements (e.g. the text after a <text:tab/>).
        if node.tail:
            parts.append(node.tail)

    walk(el)
    return "".join(parts)


def _read_odf(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        if "content.xml" not in z.namelist():
            raise ValueError("ODF 文档缺少 content.xml")
        xml = z.read("content.xml")
    root = ET.fromstring(xml)
    out: list[str] = []
    # Headings (text:h) are as valuable as body paragraphs (text:p).
    for el in root.iter():
        if el.tag not in (_ODF_NS + "p", _ODF_NS + "h"):
            continue
        buf = _odf_text(el)
        if buf.strip():
            out.append(buf)
    if not out:
        raise ValueError("ODF 文档未提取到正文")
    return "\n".join(out)


def _rtf_to_text(raw: bytes) -> str:
    try:
        s = raw.decode("ascii")
    except UnicodeDecodeError:
        s = raw.decode("latin-1")
    # RTF \'hh escapes are bytes in the document codepage (\ansicpg).
    m = re.search(r"\\ansicpg(\d+)", s)
    cpg = int(m.group(1)) if m else 1252

    def _unhex_run(mm: re.Match) -> str:
        b = bytes(int(x, 16) for x in re.findall(r"[0-9a-fA-F]{2}", mm.group(1)))
        enc = ("utf-8" if cpg == 65001 else
               "utf-16-le" if cpg == 1200 else "cp%d" % cpg)
        for e in (enc, "cp1252", "gb18030"):
            try:
                return b.decode(e)
            except (UnicodeDecodeError, LookupError):
                continue
        return "".join(chr(x) for x in b)

    s = re.sub(r"((?:\\'[0-9a-fA-F]{2})+)", _unhex_run, s)
    s = re.sub(r"\\u(-?\d+)\??",
               lambda m: chr(int(m.group(1)) & 0xFFFF), s)
    s = re.sub(r"\\(?:par|line|sect)\b", "\n", s)
    s = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", s)
    s = re.sub(r"[{}]", "", s)
    s = re.sub(r"\\[\\]", lambda m: "\\", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _read_rtf(path: Path) -> str:
    return _rtf_to_text(path.read_bytes())


def _ole_best_effort(raw: bytes) -> str:
    """Best-effort UTF-16LE printable-run extraction for legacy OLE binaries."""
    best = ""
    for off in (0, 1):
        cur: list[str] = []
        runs: list[str] = []
        for i in range(off, len(raw) - 1, 2):
            lo, hi = raw[i], raw[i + 1]
            ch = lo | (hi << 8)
            if (0x20 <= ch < 0x7F or ch in (0x09, 0x0A, 0x0D)
                    or 0x4E00 <= ch <= 0x9FFF
                    or 0xFF00 <= ch <= 0xFFEF):
                cur.append(chr(ch))
            else:
                if len(cur) >= 4:
                    runs.append("".join(cur))
                cur = []
        if len(cur) >= 4:
            runs.append("".join(cur))
        text = "\n".join(runs)
        if len(text) > len(best):
            best = text
    return best.strip()


def _read_ole(path: Path) -> str:
    """Legacy .doc/.xls/.ppt: sniff the real container (many are RTF / HTML /
    XML in disguise) and parse it properly, else best-effort binary scan."""
    raw = path.read_bytes()
    head = raw[:4096]
    if b"\\rtf" in head:
        return _rtf_to_text(raw)
    low = head.lstrip().lower()
    if low.startswith(b"<") or low.startswith(b"<!doctype") \
            or low.startswith(b"<?xml"):
        return _html_to_text(_decode_text(raw))
    return _ole_best_effort(raw)


def extract_text(path: Path) -> tuple[str, str]:
    ext = path.suffix.lower()
    # Defence in depth: /api/ingest accepts arbitrary paths, so never let an
    # unknown / binary suffix fall through to the plain-text reader.
    if ext not in ALL_EXT:
        raise ValueError("不支持的文件类型：%s" % (ext or "(无扩展名)"))
    if ext in PDF_EXT:
        return _read_pdf(path), "pdf"
    if ext in IMAGE_EXT:
        return _read_image(path), "image"
    if ext in DOCX_EXT:
        return _read_docx(path), "docx"
    if ext in PPTX_EXT:
        return _read_pptx(path), "pptx"
    if ext in XLSX_EXT:
        return _read_xlsx(path), "xlsx"
    if ext in EPUB_EXT:
        return _read_epub(path), "epub"
    if ext in ODF_EXT:
        return _read_odf(path), "odf"
    if ext in RTF_EXT:
        return _read_rtf(path), "rtf"
    if ext in OLE_EXT:
        return _read_ole(path), ext.lstrip(".")
    text = _read_text(path)
    if ext in (".html", ".htm", ".xml"):
        return _html_to_text(text), "html"
    # Markdown corpora (e.g. laws/content/*.md) often carry YAML front-matter
    # (id/title/file/author/date). Without stripping, the first chunk is pure
    # machine metadata and can be quoted verbatim as a user-facing excerpt.
    if ext in (".md", ".markdown", ".txt"):
        text = _FM_RE.sub("", text.lstrip(), count=1).strip() or text.strip()
    return text, ext.lstrip(".") or "text"


def _chunk_qa(text: str, size: int | None = None) -> list[str]:
    """Split a 问题\\t答案 table into one chunk per row.

    A Q&A workbook's rows are tab-separated question/answer pairs. Keeping each
    pair as its own chunk preserves a tight vector for the exact question, so a
    query like "展馆靠近哪个公园" retrieves "…→友谊公园和梨花园" directly
    instead of being diluted inside a 500-char block of unrelated pairs.
    """
    size = size or config.CHUNK_SIZE
    out: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if len(line) <= size:
            out.append(line)
            continue
        parts = line.split("\t", 1)
        q = parts[0]
        ans = parts[1] if len(parts) > 1 else ""
        keep = max(1, size - len(q) - 1)
        out.append((q + "\t" + ans[:keep]).strip())
    return [c for c in out if len(c.strip()) >= 8]


def chunk_text(text: str, size: int | None = None,
               overlap: int | None = None) -> list[str]:
    size = size or config.CHUNK_SIZE
    overlap = min(overlap if overlap is not None else config.CHUNK_OVERLAP, size // 2)
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    # Q&A workbook: most non-empty lines are short 问题\t答案 pairs separated by
    # single newlines -> chunk per row so each pair keeps a tight, high-similarity
    # vector (a 500-char block of many pairs would dilute the exact match).
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 2:
        tab = [ln for ln in lines if "\t" in ln]
        if (len(tab) >= 0.6 * len(lines)
                and max((len(ln) for ln in tab), default=0) <= 400):
            return _chunk_qa(text, size)
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paras:
        pieces = [para] if len(para) <= size else [
            para[i:i + size] for i in range(0, len(para), size - overlap)
        ]
        for piece in pieces:
            if len(buf) + len(piece) + 2 <= size:
                buf = (buf + "\n\n" + piece).strip()
            else:
                if buf:
                    chunks.append(buf)
                tail = buf[-overlap:] if overlap else ""
                cand = (tail + "\n\n" + piece).strip() if tail else piece
                buf = cand if len(cand) <= size else piece
    if buf:
        chunks.append(buf)
    return [c for c in chunks if len(c.strip()) >= 20]


def _eligible(f: Path) -> bool:
    """One predicate for BOTH single-file and directory ingestion."""
    try:
        return (f.is_file() and f.suffix.lower() in ALL_EXT
                and f.stat().st_size <= config.MAX_FILE_BYTES
                and not any(part.startswith(".") for part in f.parts))
    except OSError:
        return False


def scan_paths(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = norm_path(raw)
        if p.is_file():
            # Previously this branch skipped ALL_EXT / MAX_FILE_BYTES entirely,
            # so /api/ingest could index any local file as text.
            if _eligible(p):
                out.append(p)
        elif p.is_dir():
            for f in p.rglob("*"):
                if _eligible(f):
                    out.append(f)
    return list(dict.fromkeys(out))


def _raw_copy(f: Path) -> str | None:
    """Snapshot an uploaded file into data/raw so reindex survives source loss."""
    try:
        raw_dir = config.DATA_DIR / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(str(f.resolve()).encode("utf-8")).hexdigest()[:16]
        dst = raw_dir / (key + f.suffix.lower())
        shutil.copy2(f, dst)
        return str(dst.resolve())
    except OSError:
        return None


def _source_for(doc: dict) -> Path:
    """Prefer the stored raw snapshot when the original path is gone."""
    raw = doc.get("raw_path")
    if raw and Path(raw).is_file():
        return Path(raw)
    return Path(doc["path"])


def _index_file(f: Path, collection_id: int, embed,
                say: Callable[[str], None], doc_id: int | None = None) -> dict:
    """Extract -> chunk -> embed -> persist one file.

    doc_id is supplied for re-indexing: chunks are replaced in place so the
    document id (and therefore existing citations) stays stable.
    """
    text, kind = extract_text(f)
    parts = chunk_text(text)
    if not parts:
        return {"skipped": f.name, "chunks": 0, "vectors": 0, "mode": ""}
    say(f"向量化 {f.name} ({len(parts)} 片段)")
    vecs, dim, mode = embed(parts)
    # Hard guard: never persist degraded 256-d hash vectors as if they were
    # real embeddings. Such rows are invisible to the live 768-d engine and
    # survived as silent pollution (the f00-f09 e2e incident). Search may
    # degrade gracefully; ingestion must fail loudly unless explicitly opted in.
    if mode == "local-hash" and not config.ALLOW_LOCAL_HASH_INGEST:
        raise RuntimeError(
            "embedding 引擎不可用，拒绝写入降级向量（local-hash）：%s。"
            "请确认 embedding 引擎(8081)已启动后重试；"
            "如确需离线哈希库可设 LLAMA_KB_ALLOW_LOCAL_HASH_INGEST=1" % f.name)
    st = f.stat()
    out_id = doc_id
    if doc_id is not None:
        store.replace_chunks(doc_id, parts, vecs, dim, mode, st.st_size, st.st_mtime)
    else:
        # Browser uploads live in data/uploads; keep a stable raw snapshot so
        # "rebuild index" still works after the upload dir is cleaned.
        raw_path = _raw_copy(f) if f.is_relative_to(config.DATA_DIR) else None
        out_id = store.save_document(
            str(f.resolve()), f.name, kind, st.st_size,
            st.st_mtime, parts, vecs, dim, mode, collection_id, raw_path)
    return {"chunks": len(parts), "vectors": sum(1 for v in vecs if v is not None),
            "mode": mode, "doc_id": out_id}


def _result(collection_id: int) -> dict:
    return {"files": 0, "chunks": 0, "vectors": 0, "skipped": [], "errors": [],
            "doc_ids": [], "unchanged": 0, "collection_id": collection_id,
            "mode": "", "kind": "ingest"}


def _unchanged_docs(cid: int) -> dict:
    """(resolved path, size, mtime) -> True for docs already indexed in cid."""
    out: dict[tuple[str, int, float], bool] = {}
    for d in store.list_documents(cid):
        try:
            key = (str(Path(d["path"]).resolve()), int(d["size"] or 0),
                   float(d["mtime"] or 0))
        except (OSError, ValueError, TypeError):
            continue
        out[key] = True
    return out


def ingest(paths: list[str], embed: Callable[[list[str]], tuple[list[bytes | None], int, str]],
           progress: Callable[[str], None] | None = None,
           collection_id: int | None = None,
           batch: tuple[int, int] | None = None) -> dict:
    """Ingest files under paths into a collection.

    batch=(i, n) processes only slice i of n over the SORTED file list, so a
    large corpus can be imported in several deterministic chunks. Files whose
    (path, size, mtime) already match an indexed document are skipped without
    re-embedding, which makes re-runs and interrupted jobs cheap.
    """
    cid = collection_id or store.default_collection_id()
    files = scan_paths(paths)
    files.sort(key=lambda f: str(f).lower())
    if batch is not None:
        bi, n = batch
        if not (1 <= bi <= n and n >= 1):
            raise ValueError("batch 必须满足 1 <= i <= n")
        k = len(files)
        files = files[(bi - 1) * k // n: bi * k // n]
    result = _result(cid)
    say = progress or (lambda _msg: None)
    say(f"目标知识库 #{cid}，本批 {len(files)} 个文件"
        + ("（第 %d/%d 批）" % batch if batch else ""))
    if paths and not files:
        say("没有可导入的文件：请检查后缀是否在支持列表内、文件是否超过 "
            "%d MB、或是否位于隐藏目录。" % (config.MAX_FILE_BYTES // 1048576))
    known = _unchanged_docs(cid)
    # A virus scanner (e.g. 360) briefly locking the DB makes Windows opens
    # fall back to read-only; a transient "readonly database" / "database is
    # locked" error must not fail an entire multi-hour batch.
    _TRANSIENT_DB = ("readonly database", "database is locked")

    def _try_file(f):
        """Index one file with backoff retries on transient DB locks."""
        for attempt in range(4):
            try:
                return _index_file(f, cid, embed, say)
            except Exception as e:
                if attempt < 3 and any(t in str(e) for t in _TRANSIENT_DB):
                    wait = (5, 15, 30)[attempt]
                    say(f"数据库暂时不可写，{wait} 秒后重试 {f.name}（{e}）")
                    time.sleep(wait)
                    continue
                raise

    def _record(f, r):
        if "skipped" in r:
            result["skipped"].append(r["skipped"])
            return False
        result["files"] += 1
        result["chunks"] += r["chunks"]
        result["vectors"] += r["vectors"]
        result["mode"] = r["mode"]
        if r.get("doc_id"):
            result["doc_ids"].append(r["doc_id"])
        say(f"完成 {f.name}")
        return True

    failed: list = []
    for f in files:
        try:
            st = f.stat()
            if known.get((str(f.resolve()), int(st.st_size), float(st.st_mtime))):
                result["unchanged"] += 1
                say(f"跳过 {f.name}（内容未变化，已在库中）")
                continue
            _record(f, _try_file(f))
        except Exception as e:  # keep going on a single bad file
            result["errors"].append({"file": str(f), "error": str(e)})
            failed.append(f)
            say(f"失败 {f.name}: {e}")
    # Second pass once the scanner's lock window has likely passed; a
    # transient blip must not taint a batch that is otherwise complete.
    if failed:
        say(f"对 {len(failed)} 个失败文件补试一轮")
        for f in failed:
            try:
                if _record(f, _try_file(f)):
                    result["errors"] = [x for x in result["errors"]
                                        if x["file"] != str(f)]
            except Exception as e:
                for x in result["errors"]:
                    if x["file"] == str(f):
                        x["error"] = str(e)
                        break
    return result


def reindex_document(doc_id: int, embed, progress=None) -> dict:
    doc = store.get_document(doc_id)
    if not doc:
        raise ValueError("文档不存在：%s" % doc_id)
    p = _source_for(doc)
    if not p.is_file():
        raise ValueError("源文件已不存在：%s" % p)
    cid = int(doc["collection_id"] or store.default_collection_id())
    result = _result(cid)
    result["kind"] = "reindex-document"
    say = progress or (lambda _msg: None)
    say(f"重建文档 {doc['name']}")
    r = _index_file(p, cid, embed, say, doc_id=doc_id)
    if "skipped" in r:
        result["skipped"].append(r["skipped"])
    else:
        result["files"] = 1
        result["chunks"] = r["chunks"]
        result["vectors"] = r["vectors"]
        result["mode"] = r["mode"]
        say(f"完成，{r['chunks']} 个片段")
    return result


def reindex_collection(collection_id: int, embed, progress=None) -> dict:
    cid = collection_id or store.default_collection_id()
    docs = store.list_documents(cid)
    result = _result(cid)
    result["kind"] = "reindex-collection"
    say = progress or (lambda _msg: None)
    say(f"重建知识库 #{cid}，共 {len(docs)} 个文档")
    for doc in docs:
        p = _source_for(doc)
        if not p.is_file():
            result["errors"].append({"file": doc["name"], "error": "源文件已不存在"})
            say(f"跳过 {doc['name']}（源文件已不存在）")
            continue
        try:
            r = _index_file(p, cid, embed, say, doc_id=doc["id"])
            if "skipped" in r:
                result["skipped"].append(r["skipped"])
                continue
            result["files"] += 1
            result["chunks"] += r["chunks"]
            result["vectors"] += r["vectors"]
            result["mode"] = r["mode"]
        except Exception as e:
            result["errors"].append({"file": doc["name"], "error": str(e)})
            say(f"失败 {doc['name']}: {e}")
    return result
