"""File intake for chat (his order 2026-12-20: «build file intakes in chat with the proper architecture to
read any document but block images if the model doesnt support it. audio allowed aswell but under the same
circumstances»).

One door for every file. Three steps, each its own piece:

  1. sort(name, data)   what the file IS, read from its first bytes (the name's ending only breaks a tie):
                        "image", "audio", "video" or "document".
  2. the gate           an image is taken only when the running model takes pictures, audio only when it takes
                        audio. That is asked of the model server itself (/props "modalities"), never guessed
                        from a file name. A blocked file is refused in plain words and nothing is sent.
  3. a reader per kind  document -> its text; image -> a picture part the model server can open (converted to
                        PNG when it is a kind the server cannot open); audio -> a 16 kHz mono WAV part.

Document readers, tried in this order (first that fits):
  - PDF                              pdftotext (poppler)
  - docx / pptx / xlsx / odt / ods / odp / epub      read straight from the zip, no outside program
  - html / xml                       tags stripped
  - anything that is text            decoded as it is (code, csv, json, md, logs, ...)
  - every other office file          LibreOffice, headless, with its own throwaway profile (doc, xls, ppt, rtf,
                                     wpd, pages it knows, ...)
A file no reader can turn into text is refused by name with the reason. Nothing is installed by this file:
it uses pdftotext, LibreOffice and ffmpeg when they are on the machine and says which one is missing when not.
"""
from __future__ import annotations

import base64
import html
import io
import re
import shutil
import subprocess
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET

MAX_BYTES = 200 * 1024 * 1024          # one file; a bound so a wrong drop cannot fill the memory
RUN_SECONDS = 180                      # an outside reader that has not answered by then is stopped


class IntakeError(Exception):
    """A file that is not taken. The text is what the person is shown."""


# ------------------------------------------------------------------ step 1: what the file is
_IMAGE_EXT = {"jpg", "jpeg", "png", "gif", "bmp", "webp", "tif", "tiff", "avif", "heic", "heif", "ico", "svg",
              "tga", "psd", "ppm", "pgm", "pbm", "jxl"}
_AUDIO_EXT = {"wav", "mp3", "flac", "ogg", "oga", "opus", "m4a", "aac", "wma", "aiff", "aif", "amr", "weba",
              "mka", "caf"}
_VIDEO_EXT = {"mp4", "mkv", "mov", "avi", "webm", "m4v", "wmv", "flv", "mpg", "mpeg", "3gp", "ts"}
_SERVER_OPENS = {"jpeg", "png", "bmp", "gif"}          # pictures the model server opens as they are


def _ext(name: str) -> str:
    return Path(str(name or "")).suffix.lower().lstrip(".")


def _image_kind(d: bytes) -> str | None:
    if d[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if d[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if d[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if d[:2] == b"BM" and len(d) > 26:
        return "bmp"
    if d[:4] == b"RIFF" and d[8:12] == b"WEBP":
        return "webp"
    if d[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if d[4:8] == b"ftyp" and d[8:12] in (b"avif", b"avis", b"heic", b"heix", b"hevc", b"mif1", b"msf1"):
        return "heif"
    if d[:4] == b"\x00\x00\x01\x00":
        return "ico"
    if d[:4] == b"8BPS":
        return "psd"
    if d[:2] == b"\xff\x0a" or d[:12] == b"\x00\x00\x00\x0cJXL \r\n\x87\n":
        return "jxl"
    return None


def _audio_kind(d: bytes) -> str | None:
    if d[:4] == b"RIFF" and d[8:12] == b"WAVE":
        return "wav"
    if d[:3] == b"ID3" or (len(d) > 2 and d[0] == 0xFF and d[1] in (0xFB, 0xFA, 0xF3, 0xF2, 0xE3, 0xE2)):
        return "mp3"                                  # (FF FE is the mark of 16-bit text, not sound)
    if len(d) > 2 and d[0] == 0xFF and d[1] in (0xF1, 0xF9):
        return "aac"
    if d[:4] == b"fLaC":
        return "flac"
    if d[:4] == b"OggS":
        return "ogg"
    if d[:4] == b"FORM" and d[8:12] in (b"AIFF", b"AIFC"):
        return "aiff"
    if d[:6] == b"#!AMR\n":
        return "amr"
    if d[:4] == b"caff":
        return "caf"
    return None


def sort(name: str, data: bytes) -> str:
    """"image", "audio", "video" or "document": from the bytes first, the name's ending second."""
    head, ext = data[:64], _ext(name)
    if _image_kind(head):
        return "image"
    if _audio_kind(head):
        # an Ogg, or an MP4-family file, can be sound or film: the ending decides
        return "video" if ext in _VIDEO_EXT and ext not in _AUDIO_EXT else "audio"
    if head[4:8] == b"ftyp":                                     # mp4 / m4a / mov family
        return "audio" if (ext in _AUDIO_EXT or head[8:11] == b"M4A") else "video"
    if head[:4] == b"\x1a\x45\xdf\xa3":                          # matroska / webm
        return "audio" if ext in _AUDIO_EXT else "video"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "video"
    if head[:4] == b"\x30\x26\xb2\x75":                          # asf: wma / wmv
        return "audio" if ext == "wma" else "video"
    looks_text = _decode(data[:4096]) is not None
    if ext == "svg" or (looks_text and b"<svg" in data[:2048].lower()):
        return "image"
    if not looks_text:                                            # bytes say nothing: the ending decides
        if ext in _IMAGE_EXT:
            return "image"
        if ext in _AUDIO_EXT:
            return "audio"
        if ext in _VIDEO_EXT:
            return "video"
    return "document"


# ------------------------------------------------------------------ outside programs
def _have(prog: str) -> str | None:
    return shutil.which(prog)


def _run(argv: list[str], data: bytes | None = None, seconds: int = RUN_SECONDS) -> bytes:
    try:
        p = subprocess.run(argv, input=data, capture_output=True, timeout=seconds, check=False)
    except subprocess.TimeoutExpired:
        raise IntakeError(f"{Path(argv[0]).name} did not finish in {seconds} seconds") from None
    if p.returncode != 0:
        why = (p.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-1:] or ["no reason given"]
        raise IntakeError(f"{Path(argv[0]).name} could not read it: {why[0][:300]}")
    return p.stdout


# ------------------------------------------------------------------ documents
def _decode(data: bytes) -> str | None:
    """The bytes as text, or None when they are not text."""
    if data[:3] == b"\xef\xbb\xbf":
        data = data[3:]
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            return None
    if b"\x00" in data[:8192]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as e:
        if e.start >= len(data) - 4:                  # a character cut in two by a slice: text all the same
            return data[:e.start].decode("utf-8", "replace")
    sample = data[:8192]
    odd = sum(1 for b in sample if b < 9 or 13 < b < 32 or b == 127)
    if sample and odd / len(sample) > 0.02:
        return None
    return data.decode("cp1252", "replace")


class _Strip(HTMLParser):
    _SKIP = {"script", "style", "head", "noscript", "template"}
    _BREAK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "table",
              "blockquote", "pre", "title"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self.skip += 1
        elif tag in self._BREAK:
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append("\t")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self.skip:
            self.skip -= 1
        elif tag in self._BREAK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def _html_text(text: str) -> str:
    p = _Strip()
    p.feed(text)
    return "".join(p.out)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_text(raw: bytes, para: set, tab: set = frozenset(), br: set = frozenset(), text: set | None = None) -> str:
    """Text of an office XML part: `para` tags end a line, `tab` tags put a tab, `text` tags carry the words
    (None = every tag's own text)."""
    out: list[str] = []
    for ev, el in ET.iterparse(io.BytesIO(raw), events=("start", "end")):
        t = _local(el.tag)
        if ev == "start":
            if t in tab:
                out.append("\t")
            elif t in br:
                out.append("\n")
            if (text is None or t in text) and el.text:
                out.append(el.text)
        else:
            if t in para:
                out.append("\n")
            if text is None and el.tail:
                out.append(el.tail)
    return "".join(out)


def _num_key(name: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)]


def _word_text(raw: bytes) -> str:
    """Text of a Word part. A table row is one line, its cells tab-separated."""
    out: list[str] = []
    cell = 0
    for ev, el in ET.iterparse(io.BytesIO(raw), events=("start", "end")):
        t = _local(el.tag)
        if ev == "start":
            if t == "tc":
                cell += 1
            elif t == "tab":
                out.append("\t")
            elif t in ("br", "cr"):
                out.append(" " if cell else "\n")
            elif t == "t" and el.text:
                out.append(el.text)
        elif t == "tc":
            cell -= 1
            while out and out[-1] == " ":
                out.pop()
            out.append("\t")
        elif t == "tr":
            while out and out[-1] == "\t":
                out.pop()
            out.append("\n")
        elif t == "p":
            out.append(" " if cell else "\n")
    return "".join(out)


def _docx(z: zipfile.ZipFile) -> str:
    parts = ["word/document.xml"] + sorted(n for n in z.namelist()
                                           if re.fullmatch(r"word/(footnotes|endnotes|comments)\.xml", n))
    return "\n".join(_word_text(z.read(n)) for n in parts if n in z.namelist())


def _pptx(z: zipfile.ZipFile) -> str:
    out = []
    slides = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)), key=_num_key)
    for i, n in enumerate(slides, 1):
        body = _xml_text(z.read(n), para={"p"}, br={"br"}, text={"t"}).strip()
        note = f"ppt/notesSlides/notesSlide{i}.xml"
        notes = _xml_text(z.read(note), para={"p"}, br={"br"}, text={"t"}).strip() if note in z.namelist() else ""
        out.append(f"--- Slide {i} ---\n{body}" + (f"\n[Notes]\n{notes}" if notes else ""))
    return "\n\n".join(out)


def _xlsx(z: zipfile.ZipFile) -> str:
    shared: list[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")):
            shared.append("".join(t.text or "" for t in si.iter() if _local(t.tag) == "t"))
    names: dict[str, str] = {}
    try:
        rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        for s in ET.fromstring(z.read("xl/workbook.xml")).iter():
            if _local(s.tag) == "sheet":
                rid = next((v for k, v in s.attrib.items() if _local(k) == "id"), None)
                target = (rels.get(rid) or "").lstrip("/")
                names[target if target.startswith("xl/") else "xl/" + target] = s.get("name") or ""
    except (KeyError, ET.ParseError):
        pass
    out = []
    sheets = sorted((n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)), key=_num_key)
    for n in sheets:
        rows = []
        for row in ET.fromstring(z.read(n)).iter():
            if _local(row.tag) != "row":
                continue
            cells = []
            for c in row:
                if _local(c.tag) != "c":
                    continue
                col = _col(c.get("r") or "")
                while col is not None and len(cells) < col:
                    cells.append("")
                kind = c.get("t")
                v = next((x for x in c if _local(x.tag) == "v"), None)
                if kind == "inlineStr":
                    val = "".join(t.text or "" for t in c.iter() if _local(t.tag) == "t")
                elif v is None or v.text is None:
                    val = ""
                elif kind == "s":
                    val = shared[int(v.text)] if v.text.isdigit() and int(v.text) < len(shared) else ""
                else:
                    val = v.text
                cells.append(val.replace("\t", " ").replace("\n", " "))
            if any(cells):
                rows.append("\t".join(cells).rstrip("\t"))
        out.append(f"--- Sheet: {names.get(n) or Path(n).stem} ---\n" + "\n".join(rows))
    return "\n\n".join(out)


def _col(ref: str) -> int | None:
    letters = "".join(ch for ch in ref if ch.isalpha())
    if not letters:
        return None
    n = 0
    for ch in letters.upper():
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _odf(z: zipfile.ZipFile) -> str:
    """Text of an OpenDocument file. A table row is one line, its cells tab-separated; a sheet is named."""
    out: list[str] = []
    cell = 0                                           # how deep inside a table cell
    for ev, el in ET.iterparse(io.BytesIO(z.read("content.xml")), events=("start", "end")):
        t = _local(el.tag)
        if ev == "start":
            if t == "table":
                name = next((v for k, v in el.attrib.items() if _local(k) == "name"), "")
                out.append(f"\n--- Sheet: {name} ---\n" if name else "\n")
            elif t in ("table-cell", "covered-table-cell"):
                cell += 1
            elif t == "tab":
                out.append("\t")
            elif t == "line-break":
                out.append(" " if cell else "\n")
            elif t == "s":
                out.append(" ")
            if el.text and t not in ("table", "table-row"):
                out.append(el.text)
        else:
            if t in ("table-cell", "covered-table-cell"):
                cell -= 1
                out.append("\t")
            elif t == "table-row":
                while out and out[-1] == "\t":
                    out.pop()
                out.append("\n")
            elif t in ("p", "h"):
                out.append(" " if cell else "\n")
            if el.tail:
                out.append(el.tail)
    return "".join(out)


def _epub(z: zipfile.ZipFile) -> str:
    order = [n for n in z.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))]
    try:
        opf = next(n for n in z.namelist() if n.lower().endswith(".opf"))
        root = ET.fromstring(z.read(opf))
        items = {i.get("id"): i.get("href") for i in root.iter() if _local(i.tag) == "item"}
        base = str(Path(opf).parent)
        spine = [items.get(i.get("idref")) for i in root.iter() if _local(i.tag) == "itemref"]
        spine = [(f"{base}/{h}" if base != "." else h) for h in spine if h]
        spine = [s for s in spine if s in z.namelist()]
        order = spine or order
    except (StopIteration, ET.ParseError):
        pass
    return "\n\n".join(_html_text(_decode(z.read(n)) or "") for n in order)


def _zip_document(data: bytes) -> str | None:
    """Text of an office file that is a zip, or None when it is not one of those."""
    if data[:4] != b"PK\x03\x04":
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = set(z.namelist())
            if "word/document.xml" in names:
                return _docx(z)
            if any(n.startswith("ppt/slides/") for n in names):
                return _pptx(z)
            if "xl/workbook.xml" in names:
                return _xlsx(z)
            if "content.xml" in names and "mimetype" in names:
                return _odf(z)
            if "META-INF/container.xml" in names:
                return _epub(z)
    except (zipfile.BadZipFile, ET.ParseError, KeyError) as e:
        raise IntakeError(f"the file is damaged ({e})") from None
    return None


def _pdf(data: bytes) -> str:
    if not _have("pdftotext"):
        raise IntakeError("pdftotext (poppler) is not on this machine, so a PDF cannot be read")
    text = _run(["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"], data).decode("utf-8", "replace")
    text = text.strip("\f \n")
    if not text:
        raise IntakeError("this PDF holds no text, only pictures of pages (a scan). Scans are not read")
    return text.replace("\f", "\n\n--- Page break ---\n\n").rstrip()


def _office(name: str, data: bytes) -> str:
    prog = _have("soffice") or _have("libreoffice")
    if not prog:
        raise IntakeError("LibreOffice is not on this machine, so this kind of file cannot be read")
    with tempfile.TemporaryDirectory(prefix="adonis-intake-") as tmp:
        src = Path(tmp) / ("in." + (re.sub(r"[^a-z0-9]", "", _ext(name)) or "bin"))
        src.write_bytes(data)
        out = Path(tmp) / "out"
        out.mkdir()
        # its own throwaway profile: never the one of a LibreOffice he has open
        _run([prog, f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--norestore",
              "--convert-to", "txt:Text (encoded):UTF8", "--outdir", str(out), str(src)])
        made = list(out.glob("*.txt"))
        if made:
            return made[0].read_bytes().decode("utf-8", "replace").lstrip("﻿")
        prof = f"-env:UserInstallation=file://{tmp}/profile"
        # a spreadsheet has no text filter: every sheet as comma-separated rows (the last -1 = all sheets)
        _run([prog, prof, "--headless", "--norestore", "--convert-to",
              "csv:Text - txt - csv (StarCalc):44,34,76,1,,0,false,true,false,false,false,-1",
              "--outdir", str(out), str(src)])
        sheets = sorted(out.glob("*.csv"), key=lambda f: _num_key(f.name))
        if sheets:
            return "\n\n".join(f"--- Sheet: {f.stem[3:] if f.stem.startswith('in-') else f.stem} ---\n"
                               + f.read_bytes().decode("utf-8", "replace").lstrip("﻿") for f in sheets)
        # a deck or a drawing: go through PDF
        _run([prog, prof, "--headless", "--norestore", "--convert-to", "pdf", "--outdir", str(out), str(src)])
        pdfs = list(out.glob("*.pdf"))
        if not pdfs:
            raise IntakeError("no reader here can turn this file into text: it is not a document, a picture "
                              "or audio that is known")
        return _pdf(pdfs[0].read_bytes())


def _tidy(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{4,}", "\n\n\n", text).strip()


def read_document(name: str, data: bytes) -> dict:
    """The file's text and which reader read it."""
    ext = _ext(name)
    if data[:5] == b"%PDF-":
        text, how = _pdf(data), "pdf"
    else:
        text = _zip_document(data)
        how = "office file"
        if text is None:
            plain = None if data[:4] == b"PK\x03\x04" or data[:5] == b"{\\rtf" else _decode(data)
            if plain is not None:
                looks_html = ext in ("html", "htm", "xhtml") or re.match(r"\s*(<!doctype html|<html)", plain[:400], re.I)
                text, how = (html.unescape(_html_text(plain)), "html") if looks_html else (plain, "text")
            else:
                text, how = _office(name, data), "LibreOffice"
    text = _tidy(text)
    if not text:
        raise IntakeError("the file was read and holds no text")
    return {"text": text, "reader": how}


# ------------------------------------------------------------------ pictures and audio
def read_image(name: str, data: bytes) -> dict:
    kind = _image_kind(data[:64])
    if kind in _SERVER_OPENS:
        return {"mime": f"image/{kind}", "b64": base64.b64encode(data).decode(), "converted": False}
    if not _have("ffmpeg"):
        raise IntakeError(f"this picture is a {kind or _ext(name) or 'kind'} the model cannot open, and ffmpeg is "
                          f"not on this machine to convert it")
    with tempfile.TemporaryDirectory(prefix="adonis-intake-") as tmp:
        src = Path(tmp) / ("in." + (re.sub(r"[^a-z0-9]", "", _ext(name)) or kind or "img"))
        src.write_bytes(data)
        dst = Path(tmp) / "out.png"
        _run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-frames:v", "1", str(dst)])
        return {"mime": "image/png", "b64": base64.b64encode(dst.read_bytes()).decode(), "converted": True}


def read_audio(name: str, data: bytes) -> dict:
    if not _have("ffmpeg"):
        raise IntakeError("ffmpeg is not on this machine, so audio cannot be prepared for the model")
    with tempfile.TemporaryDirectory(prefix="adonis-intake-") as tmp:
        src = Path(tmp) / ("in." + (re.sub(r"[^a-z0-9]", "", _ext(name)) or "audio"))
        src.write_bytes(data)
        dst = Path(tmp) / "out.wav"
        _run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
              "-c:a", "pcm_s16le", str(dst)])
        wav = dst.read_bytes()
    seconds = max(0.0, (len(wav) - 44) / 32000)
    return {"format": "wav", "b64": base64.b64encode(wav).decode(), "seconds": round(seconds, 1)}


# ------------------------------------------------------------------ the door
def take(name: str, data: bytes, takes: dict, model: str = "this model") -> dict:
    """Sort one file, hold it at the gate, read it. `takes` = {"vision": bool, "audio": bool} for the running
    model. Returns what goes to the model; raises IntakeError with the plain reason when the file is not taken."""
    name = Path(str(name or "file")).name or "file"
    if not data:
        raise IntakeError("the file is empty")
    if len(data) > MAX_BYTES:
        raise IntakeError(f"the file is {len(data) / 1048576:.0f} MB; the most taken is {MAX_BYTES // 1048576} MB")
    kind = sort(name, data)
    if kind == "video":
        raise IntakeError("video is not taken")
    if kind == "image":
        if not takes.get("vision"):
            raise IntakeError(f"blocked: {model} cannot see pictures (it was started without a vision file)")
        return {"kind": "image", "name": name, "bytes": len(data), **read_image(name, data)}
    if kind == "audio":
        if not takes.get("audio"):
            raise IntakeError(f"blocked: {model} cannot take audio")
        return {"kind": "audio", "name": name, "bytes": len(data), **read_audio(name, data)}
    got = read_document(name, data)
    return {"kind": "document", "name": name, "bytes": len(data), "chars": len(got["text"]), **got}
