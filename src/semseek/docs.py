"""Text extraction for documents: PDF, Word (.docx), PowerPoint (.pptx) and Excel (.xlsx).

Each extractor returns a list of units `(text, where)`, where `where` locates the unit inside the document:
    ("page", n)          PDF page
    ("slide", n)         PowerPoint slide
    ("para", n)          Word paragraph or table row, in document order
    ("row", sheet, n)    Excel row
Units are what gets chunked and embedded; `where` is what the user sees instead of line numbers.
"""
from pathlib import Path

DOC_EXT = {".pdf", ".docx", ".pptx", ".xlsx"}
MAX_DOC_BYTES = 50_000_000
MAX_ROWS_PER_SHEET = 5_000
MAX_COLS = 50

Unit = tuple[str, tuple]


def is_document(path: str | Path) -> bool:
    return Path(path).suffix.lower() in DOC_EXT


def extract(path: Path) -> list[Unit] | None:
    """Units of the document, or None if it cannot be read (encrypted, corrupt, too big…)."""
    try:
        if path.stat().st_size > MAX_DOC_BYTES:
            return None
        ext = path.suffix.lower()
        if ext == ".pdf":
            return _pdf(path)
        if ext == ".docx":
            return _docx(path)
        if ext == ".pptx":
            return _pptx(path)
        if ext == ".xlsx":
            return _xlsx(path)
    except Exception:  # third-party parsers raise all kinds of errors on odd files
        return None
    return None


def _clean(s: str) -> str:
    return " ".join(str(s).split())


def _pdf(path: Path) -> list[Unit]:
    import logging

    from pypdf import PdfReader
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        reader.decrypt("")
    units = []
    for n, page in enumerate(reader.pages, 1):
        for line in (page.extract_text() or "").splitlines():
            if line.strip():
                units.append((_clean(line), ("page", n)))
    return units


def _docx(path: Path) -> list[Unit]:
    from docx import Document
    from docx.table import Table
    units, n = [], 0
    for block in Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                cells = []
                for c in row.cells:
                    t = _clean(c.text)
                    if t and (not cells or cells[-1] != t):  # merged cells repeat their text
                        cells.append(t)
                if cells:
                    n += 1
                    units.append((" | ".join(cells), ("para", n)))
            continue
        text = _clean(block.text)
        if not text:
            continue
        n += 1
        style = (block.style.name if block.style is not None else "") or ""
        if style.lower().startswith(("heading", "title", "título", "titulo")):
            text = "# " + text
        units.append((text, ("para", n)))
    return units


def _pptx(path: Path) -> list[Unit]:
    from pptx import Presentation
    units = []
    for n, slide in enumerate(Presentation(str(path)).slides, 1):
        title = slide.shapes.title
        for shape in slide.shapes:
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    t = _clean("".join(r.text for r in p.runs))
                    if t:
                        units.append((("# " + t) if shape == title else t, ("slide", n)))
            elif getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [_clean(c.text) for c in row.cells if _clean(c.text)]
                    if cells:
                        units.append((" | ".join(cells), ("slide", n)))
        if slide.has_notes_slide:
            notes = _clean(slide.notes_slide.notes_text_frame.text)
            if notes:
                units.append(("Notes: " + notes, ("slide", n)))
    return units


def _xlsx(path: Path) -> list[Unit]:
    import warnings

    from openpyxl import load_workbook
    warnings.filterwarnings("ignore", module="openpyxl")
    wb = load_workbook(str(path), read_only=True, data_only=True)
    units = []
    try:
        for ws in wb.worksheets:
            header = None
            for r, row in enumerate(ws.iter_rows(values_only=True, max_col=MAX_COLS), 1):
                if r > MAX_ROWS_PER_SHEET:
                    break
                values = ["" if v is None else _clean(v) for v in row]
                if not any(values):
                    continue
                if header is None:  # first non-empty row names the columns
                    header = values
                    units.append(("Columns: " + " | ".join(v for v in values if v), ("row", ws.title, r)))
                    continue
                cells = [(h, v) for h, v in zip(header + [""] * len(values), values) if v]
                cells.sort(key=lambda hv: -len(hv[1]))  # free text (comments, descriptions) first, ids and dates last
                pairs = [f"{h}: {v}" if h else v for h, v in cells]
                units.append((" | ".join(pairs), ("row", ws.title, r)))
    finally:
        wb.close()
    return units


def describe(first: tuple, last: tuple) -> str:
    """Human location of a chunk, e.g. 'p. 3-4', 'slide 2', 'Sheet1 rows 10-40', '¶ 12-30'."""
    kind = first[0]
    if kind == "row":
        if first[1] == last[1]:
            return f"{first[1]} rows {first[2]}-{last[2]}" if first[2] != last[2] else f"{first[1]} row {first[2]}"
        return f"{first[1]} row {first[2]} – {last[1]} row {last[2]}"
    a, b = first[1], last[1]
    name = {"page": ("p.", "pp."), "slide": ("slide", "slides"), "para": ("¶", "¶")}[kind]
    return f"{name[0]} {a}" if a == b else f"{name[1]} {a}-{b}"


def chunk_units(units: list[Unit], target_chars: int, max_chars: int) -> list[tuple[int, int]]:
    """Group consecutive units into chunks of ~target_chars, never across Excel sheets.
    Returns 1-based inclusive (first, last) unit indices."""
    ranges, start, size = [], None, 0
    for i, (text, where) in enumerate(units):
        new_sheet = where[0] == "row" and start is not None and units[start][1][1] != where[1]
        if start is not None and (new_sheet or size + len(text) > max_chars):
            ranges.append((start + 1, i))
            start, size = None, 0
        if start is None:
            start = i
        size += len(text) + 1
        if size >= target_chars:
            ranges.append((start + 1, i + 1))
            start, size = None, 0
    if start is not None:
        ranges.append((start + 1, len(units)))
    return ranges
