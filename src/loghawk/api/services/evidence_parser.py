"""Deterministic parsers for staged evidence. These readers never open paths or run code."""
import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import BinaryIO, Iterator
from xml.sax import SAXException
from xml.sax.handler import ContentHandler

import yaml

from loghawk import config
from loghawk.api.services.evidence_type_definition import EvidenceParsingOptions, EvidenceTypeDefinition
from loghawk.api.services.investigation_store import encode


IMPORT_FORMATS = frozenset({"csv", "parquet", "json", "jsonl", "log", "txt"})
MULTI_FORMAT_TYPES = frozenset({"stage-a", "stage-b", "stage-c", "raw-logs", "other"})
SOURCE_EXTENSIONS = (
    "c", "h", "cc", "cpp", "cxx", "c++", "hh", "hpp", "hxx",
    "java", "py", "go", "sql", "js", "mjs", "cjs", "jsx", "ts", "tsx",
    "html", "htm", "css", "scss", "vue", "tf",
)
_CONFIG_FORMATS = {f"config-{fmt}": fmt for fmt in ("json", "yaml", "xml", "ini")}
_DOCUMENT_FORMATS = {"document-pdf": "pdf", "document-docx": "docx"}
_MAX_NESTING = 64


@dataclass(frozen=True)
class EvidenceRecord:
    record_number: int
    record_kind: str
    fields: dict
    location: dict


def max_bytes():
    return config.LH_INVESTIGATION_MAX_IMPORT_MB * 1024 * 1024


def accepted_extensions(type_id, file_format):
    """Share one extension policy between preview, local files and S3."""
    if type_id in MULTI_FORMAT_TYPES:
        return sorted(IMPORT_FORMATS)
    if type_id == "source-code":
        return [*SOURCE_EXTENSIONS, "txt"]
    if file_format == "yaml":
        return ["yaml", "yml"]
    if file_format == "pos":
        return ["pos", "dat", "txt"]
    return [file_format]


def source_format(filename, type_id, file_format):
    suffix = PurePosixPath(filename).suffix[1:].lower()
    allowed = accepted_extensions(type_id, file_format)
    if suffix not in allowed:
        raise ValueError("Choose a file ending in " + ", ".join("." + ext for ext in allowed) + ".")
    return suffix if type_id in MULTI_FORMAT_TYPES else file_format


def _format(file_format, evidence_type, filename):
    fmt = file_format.lower().removeprefix(".")
    if evidence_type == "source-code":
        suffix = PurePosixPath(filename).suffix[1:].lower() if filename else fmt
        if suffix not in SOURCE_EXTENSIONS and suffix != "txt":
            raise ValueError("Unsupported source code extension.")
        if fmt not in {"txt", suffix}:
            raise ValueError("Source code format and filename disagree.")
        return "txt"
    if fmt == "yml":
        fmt = "yaml"
    expected = _CONFIG_FORMATS.get(evidence_type) or _DOCUMENT_FORMATS.get(evidence_type)
    if (expected and fmt != expected) or (evidence_type == "plain-text" and fmt != "txt"):
        raise ValueError("File format does not match the selected evidence type.")
    if fmt not in IMPORT_FORMATS | {"ini", "yaml", "xml", "pos", "pdf", "docx"}:
        raise ValueError("Unsupported evidence format.")
    return fmt


def _json(text):
    def invalid(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")
            result[key] = value
        return result

    return json.loads(text, parse_constant=invalid, object_pairs_hook=object_pairs)


def _json_rows(value, pointer):
    if pointer:
        if not pointer.startswith("/"):
            raise ValueError("Nested JSON record path must be a JSON Pointer, e.g. /incidents.")
        for token in pointer[1:].split("/"):
            key = token.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list) and key.isascii() and key.isdecimal() and (
                key == "0" or not key.startswith("0")
            ) and int(key) < len(value):
                value = value[int(key)]
            elif isinstance(value, dict) and key in value:
                value = value[key]
            else:
                raise ValueError("JSON Pointer does not identify a record collection.")
    if isinstance(value, dict):
        if not pointer and any(isinstance(v, list) and any(isinstance(x, dict) for x in v)
                               for v in value.values()):
            raise ValueError("Nested record collection detected. Specify its JSON Pointer, e.g. /incidents.")
        yield "record", value, {"path": pointer or ""}
    elif isinstance(value, list):
        for index, row in enumerate(value):
            yield "record", row, {"path": f"{pointer or ''}/{index}"}
    else:
        raise ValueError("JSON must contain an object or an array of objects.")


def _pointer_token(key):
    return str(key).replace("~", "~0").replace("/", "~1")


def _ini_rows(text):
    """Read literal, single-line INI settings with one-based source positions."""
    prefix = ""
    seen = set()
    for number, raw in enumerate(text, 1):
        if "\0" in raw:
            raise ValueError(f"Null character in INI at line {number}.")
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("["):
            name, end, tail = line[1:].partition("]")
            name = name.strip()
            tail = tail.lstrip()
            if not end or not name or (tail and not tail.startswith(("#", ";"))):
                raise ValueError(f"Invalid INI section at line {number}.")
            prefix = "/" + _pointer_token(name)
            continue

        # Split at the first separator only. Keep URLs, percent signs and
        # interpolation tokens literal, and never include values in errors.
        separator = min((i for i in (line.find("="), line.find(":")) if i >= 0), default=-1)
        if separator <= 0:
            raise ValueError(f"Expected an INI key and value at line {number}.")
        key = line[:separator].strip()
        path = prefix + "/" + _pointer_token(key)
        if path in seen:
            raise ValueError(f"Duplicate INI key at line {number}.")
        seen.add(path)
        yield "configuration", {"path": path, "value": line[separator + 1:].strip()}, {
            "path": path, "line_number": number,
        }


def _configuration(value, path="", *, document=None, depth=0):
    """Use JSON Pointer escaping so dots, slashes and array indices stay distinguishable."""
    if depth > _MAX_NESTING:
        raise ValueError("Configuration nesting exceeds the supported depth.")
    # YAML nodes carry their own source marks. Decode one level at a time
    # to avoid building a separate index of every path.
    if document is not None:
        line_number = value.start_mark.line + 1
        value = _yaml_value(value, expand=False)
    if value and isinstance(value, (dict, list)):
        children = value.items() if isinstance(value, dict) else enumerate(value)
        for key, child in children:
            token = _pointer_token(key)
            yield from _configuration(child, f"{path}/{token}", document=document, depth=depth + 1)
    else:
        location = {"path": path}
        if document is not None:
            location.update(document_number=document, line_number=line_number)
        yield "configuration", {"path": path, "value": value}, location


class _YamlLoader(yaml.SafeLoader):
    """Limit composition before constructing values. Never expand aliases."""
    depth = 0

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise ValueError("YAML aliases are not supported.")
        if self.depth >= _MAX_NESTING:
            raise ValueError("YAML nesting exceeds the supported depth.")
        self.depth += 1
        try:
            return super().compose_node(parent, index)
        finally:
            self.depth -= 1


_SCALAR_TAGS = frozenset(
    "tag:yaml.org,2002:" + kind for kind in ("str", "int", "float", "bool", "timestamp", "null")
)


def _yaml_value(node, *, expand=True):
    # Walk composed nodes explicitly so scalar keys such as 'on' remain literal.
    if isinstance(node, yaml.MappingNode) and node.tag == "tag:yaml.org,2002:map":
        result = {}
        for key, child in node.value:
            if not isinstance(key, yaml.ScalarNode) or key.tag not in _SCALAR_TAGS:
                raise ValueError("YAML keys must be simple strings without merges.")
            if key.value in result:
                raise ValueError(f"Duplicate YAML key at line {key.start_mark.line + 1}.")
            result[key.value] = _yaml_value(child) if expand else child
        return result
    if isinstance(node, yaml.SequenceNode) and node.tag == "tag:yaml.org,2002:seq":
        return [_yaml_value(child) for child in node.value] if expand else node.value
    if not isinstance(node, yaml.ScalarNode) or node.tag not in _SCALAR_TAGS:
        raise ValueError("Unsupported YAML tag.")
    if node.tag.endswith(":null"):
        return None
    # Preserve non-JSON spellings such as 0012, on/off, timestamps and quoted values.
    if node.tag.endswith((":int", ":float", ":bool")):
        try:
            return _json(node.value)
        except ValueError:
            pass
    return node.value


def _yaml_rows(text, configuration):
    try:
        for number, node in enumerate(yaml.compose_all(text, Loader=_YamlLoader), 1):
            if configuration:
                yield from _configuration(node, document=number)
            else:
                yield "yaml_document", {"value": _yaml_value(node)}, {
                    "document_number": number, "line_number": node.start_mark.line + 1,
                }
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" near line {mark.line + 1}" if mark else ""
        raise ValueError(f"Invalid YAML{where}.") from exc


@dataclass
class _Element:
    path: str
    line: int
    attributes: dict
    children: dict = field(default_factory=dict)
    text: list = field(default_factory=list)


class _XmlHandler(ContentHandler):
    def __init__(self, parser, configuration):
        super().__init__()
        self.parser = parser
        self.configuration = configuration
        self.stack = []
        self.ready = []

    def startElement(self, name, attrs):
        if len(self.stack) >= _MAX_NESTING:
            raise ValueError("XML nesting exceeds the supported depth.")
        path = "/" + name + "[1]"
        if self.stack:
            parent = self.stack[-1]
            index = parent.children.get(name, 0) + 1
            parent.children[name] = index
            path = f"{parent.path}/{name}[{index}]"
        self.stack.append(_Element(path, self.parser.getLineNumber(), dict(attrs.items())))

    def characters(self, content):
        if self.stack:
            self.stack[-1].text.append(content)

    def endElement(self, name):
        element = self.stack.pop()
        value = "".join(element.text)
        location = {"line_number": element.line, "path": element.path}
        if not self.configuration:
            fields = {"name": name, "attributes": element.attributes, "text": value}
            self.ready.append(("xml_element", fields, location))
            return
        for key, attribute in element.attributes.items():
            path = element.path + "/@" + key
            self.ready.append(("configuration", {"path": path, "value": attribute},
                               {**location, "path": path}))
        if not element.children or value.strip():
            self.ready.append(("configuration", {"path": element.path, "value": value}, location))


def _xml_rows(stream, configuration):
    from defusedxml.common import DefusedXmlException
    from defusedxml.sax import make_parser

    parser = make_parser()
    parser.forbid_dtd = parser.forbid_entities = parser.forbid_external = True
    handler = _XmlHandler(parser, configuration)
    parser.setContentHandler(handler)
    try:
        while chunk := stream.read(16384):
            parser.feed(chunk)
            yield from handler.ready
            handler.ready.clear()
        parser.close()
        yield from handler.ready
    except (DefusedXmlException, SAXException, LookupError) as exc:
        raise ValueError(f"Invalid or prohibited XML near line {parser.getLineNumber()}.") from exc


def _line_rows(text, fmt, source_code, positions):
    for number, line in enumerate(text, 1):
        location = {"line_number": number}
        line = line.rstrip("\r\n")
        if fmt == "jsonl":
            if not line.strip():
                continue
            try:
                row = _json(line)
            except ValueError as exc:
                raise ValueError(f"JSONL line {number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL line {number} is not an object.")
            yield "record", row, location
        elif fmt == "pos":
            if len(line) < positions[-1].end:
                raise ValueError(
                    f"POS line {number} has {len(line)} characters. "
                    f"Expected at least {positions[-1].end}."
                )
            # One-based inclusive character positions. Never strip padding or coerce numbers.
            row = {item.name: line[item.start - 1:item.end] for item in positions}
            yield "fixed_width", row, location
        else:
            if source_code and "\0" in line:
                raise ValueError(f"Source code must be text. Null character on line {number}.")
            yield "source_code" if source_code else "line", {"text": line}, location


def _pdf_rows(stream):
    from loghawk.api.services.pdf_extraction import get_pdf_engine

    engine = get_pdf_engine(
        config.LH_EVIDENCE_PDF_ENGINE, max_bytes=max_bytes(),
        max_records=config.LH_INVESTIGATION_MAX_RECORDS_PER_FILE,
    )
    result = engine.extract(stream)
    source = {"engine": result.engine_name, "engine_version": result.engine_version}
    for warning in result.warnings:
        yield "extraction_warning", {"warning": warning}, source
    for page in result.pages:
        location = {**source, "page_number": page.page_number}
        for warning in page.warnings:
            yield "extraction_warning", {"warning": warning}, location
        blocks = page.text_blocks or (page.text,) + ("",) * len(page.tables)
        if len(blocks) != len(page.tables) + 1:
            raise ValueError("PDF engine returned an inconsistent page layout.")
        for i, block in enumerate(blocks):
            if block:
                yield "page_text", {"text": block}, {**location, "text_block_number": i + 1}
            if i == len(page.tables):
                break
            table = page.tables[i]
            for row_number, row in enumerate(table.rows, 1):
                fields = {"columns": list(table.column_names), "cells": list(row)}
                if table.column_names:
                    fields["columns_inferred"] = True
                yield "table_row", fields, {
                    **location, "table_number": table.table_number, "row_number": row_number,
                }


def _read(stream, fmt, record_path, evidence_type, positions):
    configuration = evidence_type in _CONFIG_FORMATS
    if fmt == "pdf":
        yield from _pdf_rows(stream)
        return
    if fmt == "docx":
        from loghawk.api.services.docx_extraction import docx_rows
        yield from docx_rows(stream, max_bytes=max_bytes(), max_depth=_MAX_NESTING)
        return
    if fmt == "parquet":
        import pyarrow.parquet as pq
        parquet = pq.ParquetFile(stream)
        if parquet.metadata.num_rows > config.LH_INVESTIGATION_MAX_RECORDS_PER_FILE:
            raise ValueError("Parquet record count exceeds the configured limit.")
        for batch in parquet.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                yield "record", row, {}
        return
    if fmt == "xml":
        yield from _xml_rows(stream, configuration)
        return

    wrapper = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    try:
        if fmt == "csv":
            reader = csv.DictReader(wrapper, strict=True)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("CSV needs unique header names.")
            for row in reader:
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f"CSV row width mismatch near line {reader.line_num}.")
                yield "record", row, {"line_number": reader.line_num}
        elif fmt == "json":
            value = _json(wrapper.read())
            if configuration:
                yield from _configuration(value)
            else:
                yield from _json_rows(value, record_path)
        elif fmt == "ini":
            yield from _ini_rows(wrapper)
        elif fmt == "yaml":
            yield from _yaml_rows(wrapper, configuration)
        else:
            yield from _line_rows(wrapper, fmt, evidence_type == "source-code", positions)
    finally:
        # The caller owns the staged file, including on parse errors.
        wrapper.detach()


def iter_encoded_evidence(
    stream: BinaryIO,
    file_format: str,
    *,
    definition: EvidenceParsingOptions | None = None,
    record_path: str | None = None,
    evidence_type: str | None = None,
    filename: str | None = None,
    repository: str | None = None,
    commit_id: str | None = None,
) -> Iterator[tuple[EvidenceRecord, str]]:
    """Yield records with the existing database encoding, without double serialization."""
    fmt = _format(file_format, evidence_type, filename)
    if definition is not None:
        # Keep the complete definition contract for existing dictionary callers.
        if not isinstance(definition, EvidenceParsingOptions):
            definition = EvidenceTypeDefinition.model_validate(definition)
        if fmt != definition.file_format:
            raise ValueError("File format does not match the evidence type definition.")
    positions = definition.positions if definition else []
    if fmt == "pos" and not positions:
        raise ValueError("POS requires an evidence type with fixed-width fields.")
    if record_path and fmt in _DOCUMENT_FORMATS.values():
        raise ValueError("Document locations are derived from the full document.")
    if record_path and (evidence_type in _CONFIG_FORMATS or fmt == "ini"):
        raise ValueError("Configuration paths are derived from the full document.")

    limit = max_bytes()
    stream.seek(0, io.SEEK_END)
    if stream.tell() > limit:
        raise ValueError("Source exceeds the configured byte limit.")
    stream.seek(0)
    source = {key: value for key, value in (
        ("filename", filename), ("repository", repository), ("commit_id", commit_id)
    ) if value is not None}
    size = number = 0
    rows = _read(stream, fmt, record_path, evidence_type, positions)
    try:
        for number, (kind, fields, location) in enumerate(rows, 1):
            if number > config.LH_INVESTIGATION_MAX_RECORDS_PER_FILE:
                raise ValueError("Record count exceeds the configured limit.")
            if not isinstance(fields, dict):
                raise ValueError(f"Record {number} is not an object.")
            text = encode(fields)
            size += len(text.encode("utf-8"))
            if kind == "xml_element":
                size += len(location["path"].encode("utf-8"))
            elif fmt in _DOCUMENT_FORMATS.values():
                size += len(encode(location).encode("utf-8"))
            if size > limit:
                raise ValueError("Decoded records exceed the configured byte limit.")
            yield EvidenceRecord(number, kind, fields, {**source, **location}), text
    except RecursionError as exc:
        raise ValueError("Evidence nesting exceeds the supported depth.") from exc
    finally:
        rows.close()
    if not number:
        raise ValueError("Source contains no records.")


def parse_evidence(stream: BinaryIO, file_format: str, **options) -> list[EvidenceRecord]:
    """Return a complete validated parse, or raise without returning partial evidence."""
    return [record for record, _ in iter_encoded_evidence(stream, file_format, **options)]
