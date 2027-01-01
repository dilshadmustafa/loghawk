"""RCA parser contracts, using only in-memory inputs and the built-in catalog."""
from datetime import datetime, timezone
from io import BytesIO
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import TypeAdapter

from loghawk.api.routers.evidence_types import TypeId
from loghawk.api.services import evidence_import_service as importer
from loghawk.api.services import evidence_parser as parser
from loghawk.api.services import evidence_type_store as catalog
from loghawk.api.services.evidence_type_definition import EvidenceTypeDefinition
from loghawk.api.services.pdf_extraction import PDFExtractionResult, PDFPage, PDFTable


def read(text, fmt, **options):
    return parser.parse_evidence(BytesIO(text.encode("utf-8")), fmt, **options)


class LegacyImportTests(unittest.TestCase):
    def test_existing_import_contract(self):
        cases = [
            ("csv", "\ufeffname,id\r\n\"first\nlast\",002\r\n",
             [(1, 3, '{"name": "first\\nlast", "id": "002"}')]),
            ("json", '[{"name":"Å"}, {"id": 2}]',
             [(1, None, '{"name": "Å"}'), (2, None, '{"id": 2}')]),
            ("jsonl", '{"id":1}\n \r\n{"id":2}',
             [(1, 1, '{"id": 1}'), (2, 3, '{"id": 2}')]),
            ("log", "\ufeff before \r\n\r\n", [(1, 1, '{"text": " before "}'), (2, 2, '{"text": ""}')]),
            ("txt", "one\rtwo", [(1, 1, '{"text": "one"}'), (2, 2, '{"text": "two"}')]),
        ]
        for fmt, source, expected in cases:
            with self.subTest(fmt=fmt):
                stream = BytesIO(source.encode("utf-8"))
                self.assertEqual(importer.parse(stream, fmt), expected)
                self.assertFalse(stream.closed)
                self.assertEqual(importer.parse(stream, fmt), expected)

    def test_parquet_timestamp_and_record_compatibility(self):
        stream = BytesIO()
        when = datetime(2026, 11, 3, 9, 7, tzinfo=timezone.utc)
        pq.write_table(pa.table({"at": [when], "count": [12]}), stream)
        self.assertEqual(list(importer.records(stream, "parquet")), [(None, {"at": when, "count": 12})])
        self.assertEqual(importer.parse(stream, "parquet"), [
            (1, None, '{"at": "2026-11-03 09:07:00+00:00", "count": 12}')
        ])
        self.assertFalse(stream.closed)

    def test_nested_json_pointer(self):
        data = '{"a/b":{"~items":[{"rows":[{"id":42}]}]}}'
        pointer = "/a~1b/~0items/0/rows"
        self.assertEqual(importer.parse(BytesIO(data.encode()), "json", pointer),
                         [(1, None, '{"id": 42}')])
        record = read(data, "json", record_path=pointer)[0]
        self.assertEqual(record.location["path"], pointer + "/0")
        with self.assertRaisesRegex(ValueError, "JSON Pointer"):
            read('{"rows":[{"id":42}]}', "json")

    def test_invalid_or_empty_input(self):
        for fmt, content in (
            ("csv", "id,id\n1,2"), ("csv", "id,name\n1"), ("json", '[1]'),
            ("json", '{"a":0, "a":1}'), ("json", '{"x":NaN}'),
            ("jsonl", "{}\n[]"), ("jsonl", "\n \n"), ("log", ""),
        ):
            with self.subTest(fmt=fmt, content=content):
                stream = BytesIO(content.encode())
                with self.assertRaises(ValueError):
                    importer.parse(stream, fmt)
                self.assertFalse(stream.closed)

    def test_legacy_import_formats_and_source_code_selection(self):
        self.assertEqual(importer.FORMATS, {"csv", "json", "jsonl", "txt", "log", "parquet"})
        self.assertEqual(importer.validate_source("file.JSON", "other"), ("file.JSON", "json"))
        self.assertEqual(importer.validate_source("main.cpp", "source-code"), ("main.cpp", "txt"))
        with self.assertRaises(ValueError):
            importer.validate_source("main.cpp", "other")


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.layout = EvidenceTypeDefinition(
            name="Settlement", description="Status records", file_format="pos",
            interpretation="Read columns", rca_instructions="Match orders",
            positions=[{"name": "id", "start": 1, "end": 4},
                       {"name": "status", "start": 6, "end": 8}],
        )

    def test_pos_inclusive_columns_count_characters_and_keep_padding(self):
        records = read("\ufeff00Å  503\r\n0002 200\n", "pos", definition=self.layout)
        self.assertEqual([r.fields for r in records],
                         [{"id": "00Å ", "status": "503"}, {"id": "0002", "status": "200"}])
        self.assertEqual(records[1].location["line_number"], 2)

    def test_pos_rejects_short_lines_and_missing_or_wrong_definition(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            read("1234 503\n1234 20", "pos", definition=self.layout)
        with self.assertRaisesRegex(ValueError, "fixed-width"):
            read("1234 503", "pos")
        with self.assertRaisesRegex(ValueError, "format"):
            read("1234 503", "txt", definition=self.layout)

    def test_source_text_preserves_lines_and_provenance(self):
        for ext in ("C", "h", "cc", "cpp", "cxx", "c++", "hh", "hpp", "hxx", "py", "java",
                    "sql", "go", "js", "mjs", "cjs", "jsx", "ts", "tsx", "vue", "css", "scss", "html", "HTM", "tf", "TF"):
            with self.subTest(extension=ext):
                records = read("  first\r\n\r\n\tlast  ", "txt", evidence_type="source-code",
                               filename="main." + ext, repository="app", commit_id="abc123")
                self.assertEqual([r.fields["text"] for r in records], ["  first", "", "\tlast  "])
                self.assertEqual(records[2].record_kind, "source_code")
                self.assertEqual(records[2].location, {
                    "filename": "main." + ext, "line_number": 3, "repository": "app", "commit_id": "abc123",
                })

    def test_source_catalog_lists_the_accepted_extensions(self):
        source = catalog.detail("source-code", {"userid": "example", "role": "User"})
        for ext in parser.SOURCE_EXTENSIONS:
            self.assertIn("." + ext, source["description"])

    def test_html_and_code_are_inert_text(self):
        for fmt, text in (("html", '<script>throw "example"</script>'), ("py", 'raise RuntimeError()'),
                          ("cpp", '#include "local.h"'), ("c", "int main(void) { return 0; }")):
            with self.subTest(fmt=fmt):
                result = read(text, fmt, evidence_type="source-code")
                self.assertEqual(result[0].fields, {"text": text})
        with self.assertRaises(ValueError):
            read("x", "txt", filename="binary.exe", evidence_type="source-code")
        with self.assertRaises(ValueError):
            read("x\0", "c", evidence_type="source-code")

    def test_ini_paths_strings_and_source_lines(self):
        text = ("\ufeff; heading\r\nmode=off\r\n[db/primary] # local\r\n"
                "    Timeout = 0030\r\ntimeout: 0\r\n# skip\r\nempty=\r\n"
                "url = https://example.test/?v=%(key)s#one;two\r\n[other]\r\n~path=$HOME\r\n")
        rows = read(text, "ini", evidence_type="config-ini", filename="app.ini")
        self.assertEqual([(r.fields["path"], r.fields["value"], r.location["line_number"]) for r in rows], [
            ("/mode", "off", 2), ("/db~1primary/Timeout", "0030", 4),
            ("/db~1primary/timeout", "0", 5), ("/db~1primary/empty", "", 7),
            ("/db~1primary/url", "https://example.test/?v=%(key)s#one;two", 8),
            ("/other/~0path", "$HOME", 10),
        ])
        for row in rows:
            self.assertEqual(row.record_kind, "configuration")
            self.assertEqual(row.location["filename"], "app.ini")
            self.assertEqual(row.location["path"], row.fields["path"])
        self.assertEqual(importer.validate_source("app.INI", "config-ini"), ("app.INI", "ini"))

    def test_ini_rejects_invalid_input_without_disclosing_values(self):
        for line in ("[db", "[]", "[db] extra", "=secret", "missing separator", "x=secret", "b=\0"):
            with self.subTest(line=line):
                with self.assertRaisesRegex(ValueError, "line 3") as error:
                    read("[db]\nx=1\n" + line, "ini", evidence_type="config-ini")
                self.assertNotIn("secret", str(error.exception))
        with self.assertRaisesRegex(ValueError, "no records"):
            read("# comment\n[empty]", "ini")
        with self.assertRaisesRegex(ValueError, "Configuration paths"):
            read("k=v", "ini", record_path="/k")
        with self.assertRaisesRegex(ValueError, "format"):
            read("{}", "json", evidence_type="config-ini")
        with self.assertRaises(ValueError):
            importer.validate_source("app.ini", "other")

    def test_source_code_revision_before_terraform_remains_pinned(self):
        user = {"userid": "example", "role": "User"}
        before = "builtin-1fbef811db5ca7a7ab4abbcdcfd182ab023af91c79ff6efd9e42e275d2c719f2"
        source = catalog.detail("source-code", user)
        self.assertIn("tf", source["extensions"])
        self.assertEqual(source["revision"]["base_revision_id"], before)
        self.assertEqual(importer.validate_source("main.tf", "source-code"), ("main.tf", "txt"))
        saved = catalog.snapshot_revision(None, "source-code", before)
        self.assertEqual(saved["status"], "pinned")
        self.assertNotIn(".tf", saved["definition"]["description"])
        rev, original = catalog.resolve_for_import(None, "source-code", user, before, historical=True)
        self.assertEqual((rev, original.model_dump()), (before, saved["definition"]))
        with self.assertRaises(catalog.Conflict):
            catalog.resolve_for_import(None, "source-code", user, before)
        self.assertEqual(catalog.snapshot_revision(None, "source-code", "builtin-" + "0" * 64)["status"],
                         "unavailable")

    def test_json_configuration_paths_and_values(self):
        records = read('{"x/y":{"~key":[0,false,null,"001",[],{}]}}', "json",
                       evidence_type="config-json", repository="app", commit_id="rev")
        self.assertEqual([r.fields["path"] for r in records],
                         [f"/x~1y/~0key/{i}" for i in range(6)])
        self.assertEqual([r.fields["value"] for r in records], [0, False, None, "001", [], {}])
        self.assertEqual(records[0].location["commit_id"], "rev")
        with self.assertRaises(ValueError):
            read("{}", "json", evidence_type="config-xml")

    def test_yaml_documents_and_locations(self):
        data = 'pool:\n  max: 10\n  tag: "001"\n---\non: [true, off]\n'
        docs = read(data, "yaml")
        self.assertEqual(docs[0].fields["value"], {"pool": {"max": 10, "tag": "001"}})
        self.assertEqual(docs[1].location["document_number"], 2)
        records = read(data, "yml", evidence_type="config-yaml")
        self.assertEqual([r.fields["value"] for r in records], [10, "001", True, "off"])
        self.assertEqual(records[0].location, {"line_number": 2, "document_number": 1, "path": "/pool/max"})
        self.assertEqual(records[3].location["path"], "/on/1")

    def test_yaml_rejects_duplicate_keys_aliases_and_unsupported_tags(self):
        for data in ("key: x\nkey: y", "a: &obj abc\nb: *obj", "key: !custom value", "[" * 70 + "]" * 70):
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    read(data, "yaml")

    def test_nested_yaml_configuration_keeps_source_locations(self):
        data = 'list:\n  - name: first\n  - name: next\nempty: {}'
        items = read(data, "yaml", evidence_type="config-yaml")
        self.assertEqual([item.fields["path"] for item in items], ["/list/0/name", "/list/1/name", "/empty"])
        self.assertEqual([item.location["line_number"] for item in items], [2, 3, 4])

    def test_xml_attributes_siblings_and_lines(self):
        data = '<app>\n  <pool size="010">first</pool>\n  <pool>second</pool>\n</app>'
        docs = read(data, "xml")
        self.assertEqual(docs[0].fields["attributes"], {"size": "010"})
        config = read(data, "xml", evidence_type="config-xml")
        self.assertEqual([r.fields["path"] for r in config],
                         ["/app[1]/pool[1]/@size", "/app[1]/pool[1]", "/app[1]/pool[2]"])
        self.assertEqual([r.fields["value"] for r in config], ["010", "first", "second"])
        self.assertEqual(config[-1].location["line_number"], 3)

    def test_xml_rejects_doctypes_malformed_and_deep_content(self):
        for text in ("<!DOCTYPE root><root/>", "<root>", "<r>" * 70 + "</r>" * 70):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    read(text, "xml")

    def test_limits_and_stream_ownership(self):
        with patch.object(parser.config, "LH_INVESTIGATION_MAX_RECORDS_PER_FILE", 1):
            for fmt, source in (("log", "a\nb"), ("yaml", "a\n---\nb"), ("xml", "<a><b/></a>"),
                                ("ini", "x=1\ny=2")):
                with self.subTest(fmt=fmt):
                    stream = BytesIO(source.encode())
                    with self.assertRaisesRegex(ValueError, "Record count"):
                        parser.parse_evidence(stream, fmt)
                    self.assertFalse(stream.closed)
        with patch.object(parser, "max_bytes", return_value=5):
            with self.assertRaisesRegex(ValueError, "Source exceeds"):
                read("123456", "txt")
            with self.assertRaisesRegex(ValueError, "Decoded records"):
                read("x", "txt")

    def test_pdf_contract_and_invalid_documents(self):
        table = PDFTable(1, (("A", "12"),), ("Item", "Count"))
        result = PDFExtractionResult("test", "1", (PDFPage(1, "example", (table,)),))
        self.assertEqual(result.pages[0].tables[0].rows[0], ("A", "12"))
        for fmt in ("pdf", "docx"):
            with self.assertRaisesRegex(ValueError, fmt.upper()):
                read("example", fmt)

    def test_builtin_types_are_addressable_read_only_and_cloneable(self):
        adapter = TypeAdapter(TypeId)
        for role in catalog.ROLES:
            user = {"userid": "example", "role": role}
            for type_id in ("source-code", "config-json", "config-yaml", "config-xml", "config-ini",
                            "plain-text", "document-pdf", "document-docx"):
                with self.subTest(role=role, type_id=type_id):
                    result = catalog.detail(adapter.validate_python(type_id), user)
                    self.assertEqual(result["permissions"],
                                     {"can_edit": False, "can_delete": False, "can_clone": True})
                    self.assertTrue(result["builtin"])


if __name__ == "__main__":
    unittest.main()
