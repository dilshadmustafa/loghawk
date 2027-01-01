"""Read WordprocessingML body blocks without rendering or following relationships."""
from itertools import count
import re
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_STRICT = "{http://purl.oclc.org/ooxml/wordprocessingml/main}"
_DOCUMENT = "word/document.xml"
_STYLES = "word/styles.xml"
_SKIP = {_W + kind for kind in ("del", "moveFrom", "txbxContent")}
_WRAPPERS = {_W + t for t in ("sdt", "sdtContent", "customXml", "ins", "moveTo")}
_BREAKS = {_W + "tab": "\t", _W + "br": "\n", _W + "cr": "\n"}


def _blocks(archive, part, max_depth):
    """Yield outer body blocks only. A table owns all of its cell paragraphs."""
    styles = part == _STYLES
    root_tag = _W + ("styles" if styles else "document")
    targets = {_W + "style"} if styles else {_W + "p", _W + "tbl"}
    active = None
    stack = []
    with archive.open(part) as stream:
        events = ElementTree.iterparse(
            stream, events=("start", "end"), forbid_dtd=True,
            forbid_entities=True, forbid_external=True,
        )
        for event, node in events:
            if event == "start":
                if len(stack) >= max_depth:
                    raise ValueError("DOCX nesting exceeds the supported depth.")
                if node.tag.startswith(_STRICT):
                    node.tag = _W + node.tag[len(_STRICT):]
                    node.attrib = {key.replace(_STRICT, _W): val for key, val in node.attrib.items()}
                if not stack and node.tag != root_tag:
                    raise ValueError("Unexpected DOCX document structure.")
                if (active is None and node.tag in targets
                        and (styles or _W + "body" in stack)
                        and not _SKIP.intersection(stack)):
                    active = node
                stack.append(node.tag)
            else:
                stack.pop()
                if node is active:
                    yield node
                    active = None
                if active is None:
                    node.clear()


def _value(element, path):
    item = element.find(path)
    return item.get(_W + "val", "") if item is not None else ""


def _heading_level(element, style):
    outline = _value(element, _W + "pPr/" + _W + "outlineLvl")
    if len(outline) == 1 and outline in "012345678":
        return int(outline) + 1
    match = re.fullmatch(r"heading\s*([1-9])", style, re.IGNORECASE)
    return int(match.group(1)) if match else None


def _text(node):
    if node.tag in _SKIP or node.tag == _W + "tbl":
        return ""
    if node.tag == _W + "t":
        return node.text or ""
    if node.tag in _BREAKS:
        return _BREAKS[node.tag]
    return "".join(_text(child) for child in node)


def _children(node, tags):
    """Follow content controls without descending into a nested table or paragraph."""
    for child in node:
        if child.tag in tags:
            yield child
        elif child.tag in _WRAPPERS:
            yield from _children(child, tags)


def _table_rows(table, numbers, section, parent=None):
    table_number = next(numbers)
    columns = []
    for row_number, row in enumerate(_children(table, {_W + "tr"}), 1):
        location = {"section": section, "table_number": table_number, "row_number": row_number}
        if parent:
            location["parent_cell"] = parent
        cells, spans, nested = [], [], []
        for index, cell in enumerate(_children(row, {_W + "tc"}), 1):
            paragraphs = []
            for block in _children(cell, {_W + "p", _W + "tbl"}):
                if block.tag == _W + "p":
                    paragraphs.append(_text(block))
                else:
                    nested.append((index, block))
            cells.append("\n".join(paragraphs))
            span = _value(cell, _W + "tcPr/" + _W + "gridSpan")
            spans.append(int(span) if re.fullmatch(r"[1-9][0-9]{0,8}", span) else 1)
        marker = row.find(_W + "trPr/" + _W + "tblHeader")
        is_header = marker is not None and marker.get(_W + "val", "1") not in {"0", "false", "off"}
        if is_header and row_number == 1 and all(span == 1 for span in spans):
            columns = cells.copy()
        fields = {"cells": cells, "columns": columns.copy(), "is_header": is_header}
        if any(span > 1 for span in spans):
            fields["column_spans"] = spans
        yield "table_row", fields, location
        for cell_number, child in nested:
            yield from _table_rows(child, numbers, section, {
                "table_number": table_number, "row_number": row_number, "cell_number": cell_number,
            })


def _body_rows(archive, max_depth):
    styles = {}
    if _STYLES in archive.namelist():
        for style in _blocks(archive, _STYLES, max_depth):
            style_id = style.get(_W + "styleId")
            if style_id:
                level = _heading_level(style, _value(style, _W + "name") or style_id)
                if level:
                    styles[style_id] = level
    headings = {}
    table_numbers = count(1)
    paragraph_number = 0
    for node in _blocks(archive, _DOCUMENT, max_depth):
        if node.tag == _W + "tbl":
            yield from _table_rows(node, table_numbers, list(headings.values()))
            continue
        # Blank paragraphs still occupy a position in the source document.
        paragraph_number += 1
        text = _text(node)
        if not text.strip():
            continue
        style = _value(node, _W + "pPr/" + _W + "pStyle")
        level = _heading_level(node, style) or styles.get(style)
        fields = {"text": text}
        if level:
            headings = {i: value for i, value in headings.items() if i < level}
            headings[level] = text
            fields["level"] = level
        yield "heading" if level else "paragraph", fields, {
            "section": list(headings.values()), "paragraph_number": paragraph_number,
        }


def docx_rows(stream, *, max_bytes, max_depth):
    """Read only the document and optional styles, with no filesystem extraction."""
    try:
        with ZipFile(stream) as archive:
            names = archive.namelist()
            if names.count(_DOCUMENT) != 1 or names.count(_STYLES) > 1:
                raise ValueError("DOCX requires one document part and at most one styles part.")
            if sum(entry.file_size for entry in archive.infolist()) > max_bytes:
                raise ValueError("Decompressed DOCX exceeds the configured byte limit.")
            yield from _body_rows(archive, max_depth)
    except (DefusedXmlException, ParseError, LookupError) as exc:
        raise ValueError("Invalid or prohibited XML in DOCX document.") from exc
    except (BadZipFile, RuntimeError, OSError, EOFError, ZlibError) as exc:
        raise ValueError("Could not read DOCX. Check for a damaged or protected file.") from exc
