"""Preview requests exercise the real parsers with temporary uploads and no database."""
from io import BytesIO
import json
import os
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pyarrow as pa
import pyarrow.parquet as pq

from loghawk.api.routers import evidence_types as router
from loghawk.api.services import evidence_parser as parser
from loghawk.api.services.pdf_extraction import PDFExtractionResult, PDFPage, PDFTable

BASE = "/api/v1/evidence-types"
PREVIEW = BASE + "/preview"


class EvidencePreviewTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(router.router, prefix=BASE)
        self.role = "User"
        self.app.dependency_overrides[router.require_authenticated_user] = (
            lambda: {"userid": "tester", "role": self.role}
        )
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.settings(LH_EVIDENCE_PREVIEW_MAX_RECORDS="20", LH_EVIDENCE_PREVIEW_MAX_RESPONSE_KB="128")
        db = patch.object(router.store, "connect", side_effect=AssertionError("Unexpected DB access"))
        db.start()
        self.addCleanup(db.stop)

    def settings(self, **values):
        change = patch.dict(os.environ, values)
        change.start()
        self.addCleanup(change.stop)

    def send(self, name, content, **options):
        options.setdefault("file_format", name.split(".")[-1].lower())
        return self.client.post(PREVIEW, files={"file": (name, content)}, data={"options": json.dumps(options)})

    def test_authentication_and_roles(self):
        for self.role in ("User", "Power User", "Administrator"):
            with self.subTest(role=self.role):
                response = self.send("case.JSON", '[{"id": 1}]', builtin_id="other")
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertEqual(response.json()["records"][0]["fields"], {"id": 1})
        self.role = "invalid"
        self.assertEqual(self.send("x.txt", "hello").status_code, 403)
        self.app.dependency_overrides.clear()
        self.assertEqual(self.send("x.txt", "hello").status_code, 401)

    def test_draft_positions_and_full_definition_validation_are_independent(self):
        options = {"file_format": "pos", "positions": [
            {"name": "ID", "start": 1, "end": 4}, {"name": "Status", "start": 6, "end": 8},
        ]}
        response = self.send("test.dat", "001  503\n002  200", **options)
        self.assertEqual(response.status_code, 200, response.text)
        row = response.json()["records"][0]
        self.assertEqual(row["fields"], {"ID": "001 ", "Status": "503"})
        self.assertEqual(row["location"]["line_number"], 1)
        self.assertEqual(self.client.post(BASE + "/validate", json=options).status_code, 422)
        self.assertEqual(self.client.post(BASE + "/validate", json={
            **options, "name": "Case", "description": "Test", "interpretation": "Read", "rca_instructions": "Check",
        }).status_code, 200)
        options["positions"][1]["start"] = 4
        self.assertIn("column order", self.send("test.pos", "001  503", **options).json()["detail"])

    def test_legacy_types_and_configuration_have_different_json_semantics(self):
        data = '{"logs":[{"name":"service"}]}'
        for key in ("stage-a", "stage-b", "stage-c", "raw-logs", "other"):
            with self.subTest(key=key):
                response = self.send("logs.json", data, builtin_id=key, record_path="/logs")
                self.assertEqual(response.json()["records"][0]["location"]["path"], "/logs/0")
        config = self.send("config.json", data, builtin_id="config-json")
        self.assertEqual(config.json()["records"][0]["fields"], {"path": "/logs/0/name", "value": "service"})
        self.assertEqual(self.send("config.json", data, builtin_id="config-json", record_path="/logs").status_code, 422)
        self.assertIn("JSON Pointer", self.send("logs.json", data).json()["detail"])

    def test_source_config_text_and_csv(self):
        for filename, text, options, expected in (
            ("main.tf", "  name = var.name", {"builtin_id": "source-code", "file_format": "txt"},
             {"text": "  name = var.name"}),
            ("app.ini", "[db]\nport=0050", {"builtin_id": "config-ini"}, {"path": "/db/port", "value": "0050"}),
            ("custom.ini", "x=on", {}, {"path": "/x", "value": "on"}),
            ("app.cpp", "  return 0;", {"builtin_id": "source-code", "file_format": "txt"}, {"text": "  return 0;"}),
            ("app.yml", "port: 9000", {"builtin_id": "config-yaml", "file_format": "yaml"}, {"path": "/port", "value": 9000}),
            ("app.xml", "<port>90</port>", {"builtin_id": "config-xml"}, {"path": "/port[1]", "value": "90"}),
            ("app.csv", "id,code\n012,200", {}, {"id": "012", "code": "200"}),
            ("app.log", "note", {}, {"text": "note"}),
            ("note.txt", " note ", {"builtin_id": "plain-text"}, {"text": " note "}),
        ):
            with self.subTest(filename=filename):
                response = self.send(filename, text, **options)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["records"][0]["fields"], expected)

    def test_parquet_and_word_tables(self):
        table = BytesIO()
        pq.write_table(pa.table({"id": [3, 4]}), table)
        response = self.send("a.parquet", table.getvalue(), builtin_id="stage-a")
        self.assertEqual(response.json()["records"][1]["fields"], {"id": 4})
        word = BytesIO()
        with ZipFile(word, "w") as package:
            package.writestr("word/document.xml",
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body><w:tbl><w:tr><w:tc><w:p><w:r><w:t>value</w:t></w:r></w:p></w:tc></w:tr>'
                '</w:tbl></w:body></w:document>')
        data = self.send("a.docx", word.getvalue(), builtin_id="document-docx").json()
        self.assertEqual(data["table_count"], 1)
        self.assertEqual(data["records"][0]["fields"]["cells"], ["value"])

    def test_pdf_counts_include_pages_outside_the_preview(self):
        pages = (
            PDFPage(1, "", warnings=("OCR may be required.",)),
            PDFPage(2, "Intro", (PDFTable(1, (("value",),)),)),
            PDFPage(3, "", (PDFTable(1, (("last",),)),)),
        )
        with patch("loghawk.api.services.pdf_extraction.get_pdf_engine") as factory:
            factory.return_value.extract.return_value = PDFExtractionResult("test", "1", pages)
            self.settings(LH_EVIDENCE_PREVIEW_MAX_RECORDS="2")
            data = self.send("a.pdf", b"sample", builtin_id="document-pdf").json()
        self.assertEqual((data["page_count"], data["table_count"], data["total_records"]), (3, 2, 3))
        self.assertEqual(data["warning_count"], 1)
        self.assertEqual(data["warnings"][0]["location"]["page_number"], 1)
        self.assertEqual(len(data["records"]), 1)
        self.assertEqual(data["records"][0]["record_number"], 2)

    def test_record_display_limit_does_not_hide_late_errors(self):
        self.settings(LH_EVIDENCE_PREVIEW_MAX_RECORDS="1")
        data = self.send("test.jsonl", '{"a":1}\n{"b":2}').json()
        self.assertEqual((data["total_records"], len(data["records"])), (2, 1))
        response = self.send("test.jsonl", '{"a":1}\n{"b":2}\nmalformed')
        self.assertEqual(response.status_code, 422)
        self.assertIn("line 3", response.json()["detail"])
        self.assertNotIn("records", response.json())

    def test_response_limit_measures_serialized_bytes_and_preserves_total(self):
        self.settings(LH_EVIDENCE_PREVIEW_MAX_RESPONSE_KB="1")
        text = ('"\u20ac' * 70 + "\n") * 10
        response = self.send("test.txt", text)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertLessEqual(len(response.content), 1024)
        self.assertEqual(response.json()["total_records"], 10)
        self.assertTrue(response.json()["response_limited"])
        big = self.send("large.txt", "x" * 4096)
        self.assertLessEqual(len(big.content), 1024)
        self.assertIn("excerpt", big.json()["records"][0])
        bad = self.send("bad.csv", "a,b\n" + "x" * 300 + ",ok\n" + "x" * 300 + ",ok\nincomplete")
        self.assertIn("row width", bad.json()["detail"])

    def test_import_limits_still_apply(self):
        self.settings(LH_EVIDENCE_PREVIEW_MAX_RECORDS="1")
        with patch.object(parser.config, "LH_INVESTIGATION_MAX_RECORDS_PER_FILE", 2):
            self.assertIn("Record count", self.send("test.txt", "a\nb\nc").json()["detail"])
        with patch.object(parser, "max_bytes", return_value=3):
            self.assertIn("Source exceeds", self.send("test.log", "1234").json()["detail"])
            self.assertIn("Decoded records", self.send("test.log", "1").json()["detail"])

    def test_reject_invalid_settings_files_and_inputs(self):
        for filename, data, options in (
            ("case.txt", "x", {"file_format": "csv"}),
            ("case.txt", "x", {"builtin_id": "document-docx"}),
            ("case.txt", "x", {"builtin_id": "unknown"}),
            ("case.yaml", "a: 1", {"builtin_id": "raw-logs"}),
            ("case.txt", "x", {"extra": "unsupported"}),
            ("case.json", "{", {}),
            ("case.csv", 'id\n"unfinished', {}),
            ("case.xml", "<!DOCTYPE test><test/>", {}),
            ("case.txt", b"\xff", {}),
            ("case.parquet", b"invalid", {}),
            ("case.txt", b"", {}),
        ):
            with self.subTest(filename=filename, options=options):
                self.assertEqual(self.send(filename, data, **options).status_code, 422)
        self.assertEqual(self.client.post(PREVIEW, data={"options": "{}"}).status_code, 422)
        many = self.client.post(PREVIEW, files=[("file", ("a.txt", "a")), ("file", ("b.txt", "b"))],
                                data={"options": '{"file_format":"txt"}'})
        self.assertEqual(many.status_code, 400)


if __name__ == "__main__":
    unittest.main()
