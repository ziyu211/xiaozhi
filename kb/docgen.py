"""Answer-to-Word exporter. Stdlib only (zipfile + XML string building).

Agent frameworks like hermes/zhishu can hand the user files because they own a
tool runtime with filesystem access. This service only has a text channel, so
the server side turns a finished answer into a downloadable .docx itself: the
model writes the document TEXT, docgen writes the FILE.

The package is the smallest valid OOXML docx (3 parts, no styles/fonts parts),
which Word and WPS both open fine.
"""
import re
import zipfile
from datetime import date
from xml.sax.saxutils import escape

_DOC_NAME_RE = re.compile(
    r"(律师函|起诉状|答辩状|仲裁申请书|申请书|通知书|告知书|协议书|合同书|"
    r"授权委托书|催告函|催款函|解约函|证明|函)")

# Refusal openers: an answer that starts like this must not become a file.
_REFUSAL_RE = re.compile(
    r"^\s*(我)?无法|建议.{0,10}咨询|请.{0,6}咨询(专业)?(律师|法律|人士)")

_MIN_ANSWER_CHARS = 300


def _p(text: str, bold: bool = False, center: bool = False,
       size_halfpt: int = 24) -> str:
    """One <w:p> paragraph. text must already be XML-escaped by caller."""
    props = []
    if center:
        props.append('<w:jc w:val="center"/>')
    rpr = ""
    if bold or size_halfpt != 24:
        bits = []
        if bold:
            bits.append("<w:b/>")
        if size_halfpt != 24:
            bits.append('<w:sz w:val="%d"/>' % size_halfpt)
        rpr = "<w:rPr>%s</w:rPr>" % "".join(bits)
    return ('<w:p>%s<w:r>%s<w:t xml:space="preserve">%s</w:t></w:r></w:p>'
            % (("<w:pPr>%s</w:pPr>" % "".join(props)) if props else "",
               rpr, text))


def build_docx(title: str, body: str) -> bytes:
    """Build the smallest valid .docx from a title and a plain-text body."""
    paragraphs = [_p(escape(title.strip() or "文档"), bold=True, center=True,
                     size_halfpt=32)]
    for line in body.splitlines():
        line = line.rstrip()
        if not line.strip():
            # Keep blank lines as paragraph separators (visual spacing).
            paragraphs.append("<w:p/>")
            continue
        paragraphs.append(_p(escape(line)))
    sect = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
            'w:left="1440"/></w:sectPr>')
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main"><w:body>%s%s</w:body></w:document>'
        % ("".join(paragraphs), sect))
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/'
        'content-types">'
        '<Default Extension="rels" ContentType="application/vnd.'
        'openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/'
        'vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '</Types>')
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/'
        '2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>')
    buf = __import__("io").BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)
    return buf.getvalue()


def doc_filename(query: str, answer: str) -> str:
    """Display name for the generated file, e.g. 律师函_2026-12-06.docx."""
    m = (_DOC_NAME_RE.search(query) or _DOC_NAME_RE.search(answer))
    stem = m.group(1) if m else "回答文档"
    return "%s_%s.docx" % (stem, date.today().isoformat())


def maybe_generate(query: str, answer: str) -> tuple[str, bytes] | None:
    """(filename, docx bytes) when the answer deserves a Word export.

    Triggered when the answer is a substantive long-form document (contract
    review, drafted letter / lawsuit text). Refusals and short chit-chat must
    never produce files.
    """
    answer = (answer or "").strip()
    if len(answer) < _MIN_ANSWER_CHARS:
        return None
    if _REFUSAL_RE.match(answer):
        return None
    key = query + "\n" + answer[:600]
    if not _DOC_NAME_RE.search(key) and not re.search(
            r"(word|Word|docx|文档|文书)", query):
        return None
    return doc_filename(query, answer), build_docx(
        doc_filename(query, answer).rsplit("_", 1)[0], answer)
