"""Isolated tests for the investigation snapshot tools."""
from copy import deepcopy
import json
import unittest

from loghawk.api.services import investigation_assessment as assessment
from loghawk.api.services import investigation_evidence_tools as tools
from loghawk.builtin_tasks.contracts import validate_schema


def record(number, fields, **location):
    return {"record_number": number, "location": location, "original_record": fields}


class EvidenceToolsTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = {
            "evidence_tools": {"version": 1, "max_reads": 6, "max_result_chars": 2000},
            "evidence": [
                {"source_id": "private-a", "evidence_id": "S1", "name": "report.pdf",
                 "evidence_type": "document-pdf", "snapshot_uri": "s3://do-not-open",
                 "provenance": {"format": "pdf", "extraction_warnings": [{"warning": "OCR needed"}]},
                 "records": [
                     record(1, {"text": "Payment timeout"}, page_number=3),
                     record(3, {"status": 503}, page_number=4, table_number=1, row_number=2),
                     record(4, {"status": 200}, page_number=5, table_number=1, row_number=2)]},
                {"source_id": "private-b", "evidence_id": "S2", "name": "response.yaml",
                 "evidence_type": "config-yaml", "records": [
                     record(12, {"status": 503, "value": "[REDACTED]"}, line_number=18, path="/http/status"),
                     record(17, {"value": "Timeout"}, line_number=24, path="/http/message")]},
                {"source_id": "private-c", "evidence_id": "S3", "name": "summary.docx",
                 "evidence_type": "document-docx", "records": [record(8, {"text": "Note"}, paragraph_number=4)]},
                {"source_id": "collector", "collector_evidence": {"data": "not imported records"}},
            ],
        }
        self.aliases = assessment.assign_aliases(assessment.context_references(self.snapshot))

    def call(self, name, **args):
        text = tools.result(name, self.snapshot, tools.arguments(name, args), self.aliases,
                            set(self.aliases.values()))
        self.assertLessEqual(len(text), self.snapshot["evidence_tools"]["max_result_chars"])
        return json.loads(text)

    def test_schemas_and_inventory(self):
        self.assertEqual({tool["function"]["name"] for tool in tools.tools()}, tools.TOOL_NAMES)
        for tool in tools.tools():
            validate_schema(tool["function"]["parameters"])
        original = deepcopy(self.snapshot)
        info = self.call("list_evidence", limit=1)
        self.assertEqual((info["total_items"], info["next_offset"], info["omitted_items"]), (3, 1, 2))
        source = info["sources"][0]
        self.assertEqual(source["selected_records"], 3)
        self.assertEqual(source["extraction_warnings"], 1)
        self.assertIn("page", source["locations"])
        self.assertNotIn("private", str(info))
        self.assertNotIn("s3://", str(info))
        self.assertEqual(self.call("list_evidence", offset=1)["sources"][0]["evidence_id"], "S2")
        self.assertEqual(self.snapshot, original)

    def test_inclusive_locations_and_selection_gaps(self):
        for kind, source, selector, expected in [
            ("page", "S1", {"start": 4, "end": 5}, ["E2", "E3"]),
            ("record", "S1", {"start": 2}, []),
            ("table", "S1", {"start": 1, "page": 5}, ["E3"]),
            ("row", "S1", {"page": 4, "table": 1, "start": 2}, ["E2"]),
            ("path", "S2", {"path": "/http/message"}, ["E5"]),
            ("path", "S2", {"path": "/http"}, []),
            ("line", "S2", {"start": 17, "end": 19}, ["E4"]),
            ("paragraph", "S3", {"start": 4}, ["E6"]),
        ]:
            with self.subTest(kind=kind):
                page = self.call("read_evidence", evidence_id=source, location={"kind": kind, **selector})
                self.assertEqual([r["evidence_ref"] for r in page["records"]], expected)
                self.assertNotIn("private", str(page))

    def test_legacy_imported_line_numbers_and_nested_literal_text(self):
        saved = self.snapshot["evidence"][0]["records"][0]
        saved.pop("location")
        saved["source_line_number"] = 23
        saved["original_record"] = {"data": [{"key": "Straße"}]}
        result = self.call("read_evidence", evidence_id="S1", location={"kind": "line", "start": 23})
        self.assertEqual(result["records"][0]["location"], {"line_number": 23})
        self.assertEqual(self.call("search_evidence", query="STRASSE")["total_items"], 1)
        self.assertEqual(self.call("search_evidence", query="{")["total_items"], 0)

    def test_literal_search_across_sources_and_pagination(self):
        page = self.call("search_evidence", query="TIMEOUT", limit=1)
        self.assertEqual(page["total_items"], 2)
        self.assertEqual(page["records"][0]["evidence_ref"], "E1")
        other = self.call("search_evidence", query="timeout", offset=page["next_offset"])
        self.assertEqual(other["records"][0]["evidence_ref"], "E5")
        self.assertIsNone(other["next_offset"])
        self.assertEqual(self.call("search_evidence", query="time.*")["total_items"], 0)
        self.assertEqual(self.call("search_evidence", query="timeout", evidence_id="S3")["total_items"], 0)
        self.assertEqual(self.call("search_evidence", query="OCR needed")["total_items"], 0)
        self.assertEqual(self.call("search_evidence", query="not imported")["total_items"], 0)

    def test_lookup_rejects_invalid_coordinates_and_unselected_sources(self):
        for selector in ({"kind": "page", "start": 4, "end": 3}, {"kind": "line", "start": False},
                         {"kind": "path"}, {"kind": "row", "start": 1},
                         {"kind": "line", "start": 1, "page": 1}, {"kind": "record", "start": 0}):
            with self.assertRaises(ValueError):
                self.call("read_evidence", evidence_id="S1", location=selector)
        for source in ("private-a", "S4", "s3://bucket/key", "../secret", "E1"):
            with self.assertRaises(ValueError):
                self.call("read_evidence", evidence_id=source)
        for args in ({"query": "  "}, {"query": "text", "request_id": "another"},
                     {"query": "a", "offset": -1}, {"query": "x", "limit": 10000}):
            with self.assertRaises(ValueError):
                self.call("search_evidence", **args)

    def test_comparisons_are_exact_and_require_visible_labels(self):
        self.assertTrue(self.call("compare_evidence", left="E2", right="E4", field="status")["equal"])
        self.assertFalse(self.call("compare_evidence", left="E2", right="E3", field="status")["equal"])
        for left, right, field in (("E1", "E2", "status"), ("E4", "E5", "value"),
                                   ("E3", "E3", "status"), ("E2", "E7", "status")):
            with self.assertRaises(ValueError):
                self.call("compare_evidence", left=left, right=right, field=field)
        args = tools.arguments("compare_evidence", {"left": "E2", "right": "E3", "field": "status"})
        with self.assertRaises(ValueError):
            tools.result("compare_evidence", self.snapshot, args, self.aliases, {"E2"})
        for row, value in zip(self.snapshot["evidence"][0]["records"], [None, False, 0]):
            row["original_record"]["test"] = value
        self.assertFalse(self.call("compare_evidence", left="E2", right="E3", field="test")["equal"])

    def test_large_record_can_be_read_in_bounded_parts(self):
        self.snapshot["evidence_tools"]["max_result_chars"] = 560
        large = {"text": "abc\"\\\n" * 1000 + "needle" + "x" * 400}
        self.snapshot["evidence"][0]["records"][0]["original_record"] = large
        hit = self.call("search_evidence", query="needle")["records"][0]
        self.assertIn("needle", hit["excerpt"])
        self.assertTrue(hit["truncated"])
        offset, pieces = 0, []
        while offset is not None:
            page = self.call("read_evidence", evidence_id="S1", char_offset=offset)
            self.assertEqual(page["next_offset"], 1)
            excerpt = page["records"][0]
            self.assertEqual(excerpt["evidence_ref"], "E1")
            self.assertEqual(excerpt["char_offset"], offset)
            pieces.append(excerpt["excerpt"])
            offset = excerpt["next_char_offset"]
        self.assertEqual(json.loads("".join(pieces)), large)

    def test_compaction_drops_whole_comparisons_and_tracks_remaining_rows(self):
        full = self.call("compare_evidence", left="E2", right="E4", field="status")
        self.assertTrue(json.loads(tools.model_view(json.dumps(full), 80))["evidence_omitted"])
        page = self.call("read_evidence", evidence_id="S1")
        reduced = json.loads(tools.model_view(json.dumps(page), 320))
        self.assertEqual(reduced["included_items"], 1)
        self.assertEqual(reduced["omitted_items"], 2)
        self.assertEqual(reduced["next_offset"], 1)
