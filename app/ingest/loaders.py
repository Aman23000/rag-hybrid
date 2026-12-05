"""Turn files into (title, list[Section]) where Section = (heading_path, text).

Keeping section structure matters: chunks that never straddle headings retrieve
better and give citations a meaningful 'section' label.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Section:
    heading: str
    text: str


@dataclass
class LoadedDoc:
    title: str
    sections: list[Section]


SUPPORTED = {".md", ".markdown", ".txt", ".pdf", ".docx", ".html", ".htm"}


def load_bytes(name: str, data: bytes) -> LoadedDoc:
    ext = Path(name).suffix.lower()
    stem = Path(name).stem
    if ext in (".md", ".markdown"):
        return _markdown(stem, data.decode("utf-8", errors="replace"))
    if ext == ".txt":
        return LoadedDoc(stem, [Section("", data.decode("utf-8", errors="replace"))])
    if ext == ".pdf":
        return _pdf(stem, data)
    if ext == ".docx":
        return _docx(stem, data)
    if ext in (".html", ".htm"):
        return _html(stem, data)
    raise ValueError(f"Unsupported file type: {ext}")


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def _markdown(stem: str, text: str) -> LoadedDoc:
    title, sections = stem, []
    path: list[str] = []
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(" > ".join(path), body))
        buf.clear()

    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _MD_HEADING.match(line)
        if m:
            flush()
            level, heading = len(m.group(1)), m.group(2).strip()
            if level == 1 and title == stem:
                title = heading
            path = path[: level - 1] + [heading]
        else:
            buf.append(line)
    flush()
    return LoadedDoc(title, sections)


def _pdf(stem: str, data: bytes) -> LoadedDoc:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    title = (reader.metadata.title if reader.metadata else None) or stem
    # Page number as section label -> citations point to a page.
    sections = [
        Section(f"p. {i + 1}", (page.extract_text() or "").strip())
        for i, page in enumerate(reader.pages)
    ]
    return LoadedDoc(title, [s for s in sections if s.text])


def _docx(stem: str, data: bytes) -> LoadedDoc:
    import docx

    d = docx.Document(io.BytesIO(data))
    title = d.core_properties.title or stem
    sections: list[Section] = []
    heading, buf = "", []
    for p in d.paragraphs:
        if p.style is not None and p.style.name.lower().startswith("heading"):
            if buf:
                sections.append(Section(heading, "\n".join(buf)))
                buf = []
            heading = p.text.strip()
        elif p.text.strip():
            buf.append(p.text.strip())
    if buf:
        sections.append(Section(heading, "\n".join(buf)))
    return LoadedDoc(title, sections)


def _html(stem: str, data: bytes) -> LoadedDoc:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else stem
    sections: list[Section] = []
    heading, buf = "", []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "td"]):
        txt = el.get_text(" ", strip=True)
        if not txt:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            if buf:
                sections.append(Section(heading, "\n".join(buf)))
                buf = []
            heading = txt
        else:
            buf.append(txt)
    if buf:
        sections.append(Section(heading, "\n".join(buf)))
    return LoadedDoc(title, sections)
