"""Engine-independent PDF output. Page, table, row and column numbers start at 1."""
from dataclasses import dataclass
from typing import BinaryIO, Protocol


@dataclass(frozen=True)
class PDFTable:
    table_number: int
    rows: tuple[tuple[str | None, ...], ...]
    column_names: tuple[str | None, ...] = ()


@dataclass(frozen=True)
class PDFPage:
    page_number: int
    text: str
    tables: tuple[PDFTable, ...] = ()
    warnings: tuple[str, ...] = ()
    # For N tables, N + 1 prose blocks in reading order (including empty gaps).
    text_blocks: tuple[str, ...] = ()


@dataclass(frozen=True)
class PDFExtractionResult:
    engine_name: str
    engine_version: str
    pages: tuple[PDFPage, ...]
    warnings: tuple[str, ...] = ()


class PDFExtractionEngine(Protocol):
    """Read the caller's stream and return page-local content in source order."""

    name: str
    version: str

    def extract(self, stream: BinaryIO) -> PDFExtractionResult: ...


class _PDFLimitError(ValueError):
    """A configured extraction budget ran out."""


def _column_names(rows):
    """Infer a header only with a clear text-to-number transition. Keep row 1."""
    if len(rows) < 2:
        return ()
    first = tuple((cell or "").strip() for cell in rows[0])
    if not all(any(ch.isalpha() for ch in cell) for cell in first):
        return ()
    if len(set(cell.casefold() for cell in first)) != len(first):
        return ()
    for row in rows[1:]:
        if any(cell and cell.strip().replace(".", "", 1).isdigit() for cell in row):
            return first
    return ()


def _page_content(page, extract_text):
    """Assign characters to table cells or text between tables, never both."""
    tables = []
    regions = []
    for table in sorted(page.find_tables(), key=lambda item: (item.bbox[1], item.bbox[0])):
        rows = tuple(tuple(row) for row in table.extract())
        if not any(cell and cell.strip() for row in rows for cell in row):
            continue
        regions.append((table.bbox, table.cells))
        tables.append(PDFTable(len(tables) + 1, rows, _column_names(rows)))

    if not tables:
        return ((page.extract_text() or "").strip(),), ()

    # Match pdfplumber's half-open cell bounds. Text in a gap between cells
    # must survive, even if it lies inside the table's bounding rectangle.
    blocks = [[] for _ in range(len(tables) + 1)]
    for char in page.chars:
        x = (char["x0"] + char["x1"]) / 2
        y = (char["top"] + char["bottom"]) / 2
        block = 0
        for (left, top, right, bottom), cells in regions:
            if top <= y:
                block += 1
            if left <= x < right and top <= y < bottom and any(
                x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in cells
            ):
                break
        else:
            blocks[block].append(char)
    return tuple(extract_text(chars).strip() if chars else "" for chars in blocks), tuple(tables)


class PdfPlumberEngine:
    name = "pdfplumber"

    def __init__(self, *, max_bytes: int, max_records: int):
        import pdfplumber

        self._library = pdfplumber
        self.version = pdfplumber.__version__
        self.max_bytes = max_bytes
        self.max_records = max_records

    def _page(self, page):
        blocks, tables = _page_content(page, self._library.utils.extract_text)
        text = "\n".join(block for block in blocks if block)
        warnings = ()
        if not text and not tables:
            warnings = (
                "Images without extractable text. OCR may be required."
                if page.images else "No extractable text or table data on this page.",
            )
        return PDFPage(page.page_number, text, tables, warnings, blocks)

    def extract(self, stream: BinaryIO) -> PDFExtractionResult:
        pages = []
        size = count = 0
        try:
            with self._library.open(stream) as pdf:
                if len(pdf.pages) > self.max_records:
                    raise _PDFLimitError("Record count exceeds the configured limit.")
                for page in pdf.pages:
                    try:
                        result = self._page(page)
                    finally:
                        page.close()
                    # Bound the engine result before the general parser encodes records.
                    count += sum(bool(block) for block in result.text_blocks)
                    count += sum(len(table.rows) for table in result.tables) + len(result.warnings)
                    if count > self.max_records:
                        raise _PDFLimitError("Record count exceeds the configured limit.")
                    size += len(result.text.encode("utf-8"))
                    size += sum(len(cell.encode("utf-8")) for table in result.tables
                                for row in table.rows for cell in row if cell)
                    if size > self.max_bytes:
                        raise _PDFLimitError("Decoded records exceed the configured byte limit.")
                    pages.append(result)
        except _PDFLimitError:
            raise
        except Exception as exc:
            # Parser errors may include evidence bytes or metadata. Expose only a safe summary.
            raise ValueError("Could not read PDF. Check for a damaged or password-protected file.") from exc
        if not pages:
            raise ValueError("PDF contains no pages.")
        return PDFExtractionResult(self.name, self.version, tuple(pages))


def get_pdf_engine(name: str, *, max_bytes: int, max_records: int) -> PDFExtractionEngine:
    if name != "pdfplumber":
        raise ValueError("Unsupported LH_EVIDENCE_PDF_ENGINE. Choose pdfplumber.")
    return PdfPlumberEngine(max_bytes=max_bytes, max_records=max_records)
