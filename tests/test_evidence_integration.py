"""Exercise the authenticated import endpoints without using a real bucket or database."""
from io import BytesIO
import json
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from loghawk.api.routers import incidents, investigations
from loghawk.api.services import collector_tool_store, remediation_context
from loghawk.api.services import evidence_import_service as imports
from loghawk.api.services import evidence_type_store as catalog
from loghawk.api.services import incident_store, investigation_context, investigation_store
from loghawk.database import database_layer
from loghawk.database.models import SERVER_METADATA
if __package__:
    from .test_document_evidence import _TABLE_PAGE, docx, paragraph, pdf
else:
    from test_document_evidence import _TABLE_PAGE, docx, paragraph, pdf


class Storage:
    def __init__(self):
        self.objects = {}
        self.reads = []

    def upload_fileobj(self, stream, bucket, key):
        self.objects[bucket, key] = stream.read()

    def get_object(self, Bucket, Key, IfMatch=None):
        self.reads.append((Bucket, Key, IfMatch))
        return {"Body": BytesIO(self.objects[Bucket, Key])}

    def head_object(self, Bucket, Key):
        return {"ContentLength": len(self.objects[Bucket, Key]), "ETag": "etag"}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None, **options):
        rows = [{"Key": key, "Size": len(data), "ETag": "etag"}
                for (bucket, key), data in sorted(self.objects.items())
                if bucket == Bucket and key.startswith(Prefix)]
        offset = int(ContinuationToken or 0)
        return {"Contents": rows[offset:offset+1],
                "NextContinuationToken": str(offset+1) if len(rows) > offset+1 else None}


def definition(name, fmt, **extra):
    return {"name": name, "file_format": fmt, "description": "Test evidence",
            "interpretation": "Read the columns.", "rca_instructions": "Cite records.", **extra}


def selection(item):
    return {"evidence_type": item["id"], "evidence_type_revision_id": item["revision"]["id"]}


class EvidenceIntegrationTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://", poolclass=StaticPool,
                               connect_args={"check_same_thread": False})
        self.addCleanup(engine.dispose)
        SERVER_METADATA.create_all(engine)
        self.storage = Storage()
        self.enterContext(patch.object(database_layer, "initialize_database", return_value=None))
        self.enterContext(patch.object(database_layer, "get_engine", return_value=engine))
        self.enterContext(patch.object(imports, "_s3_client", return_value=self.storage))
        self.enterContext(patch.object(imports.config, "LH_S3_BUCKET", "saved"))
        self.enterContext(patch.object(imports.config, "LH_RCA_SOURCE_S3_PREFIX", "snapshots"))
        self.enterContext(patch.object(imports.config, "LH_EVIDENCE_PDF_ENGINE", "pdfplumber"))
        self.user = {"userid": "alice", "role": "User"}
        self.bob = {"userid": "bob", "role": "User"}
        app = FastAPI()
        app.include_router(investigations.router, prefix="/investigations")
        app.include_router(incidents.router, prefix="/incidents")
        app.dependency_overrides[investigations.require_authenticated_user] = lambda: self.user
        self.client = self.enterContext(TestClient(app))
        self.key = investigation_store.create(self.user, "Test imports", {})["id"]
        self.inv = "/investigations/" + self.key
        incident = incident_store.create(self.user, "INC1", "Test", "2026-01-01T01:00:00Z",
                                         "2026-01-01T01:05:00Z", "HIGH", "api", ["api"], {})
        self.inc = "/incidents/" + incident["id"]

    def ok(self, response):
        self.assertEqual(response.status_code, 200, response.text[:600])
        return response.json()

    def upload(self, parent, name, data, choice, expected=200, **options):
        fields = selection(choice) if isinstance(choice, dict) else {"evidence_type": choice}
        response = self.client.post(parent + "/sources/upload", data={**fields, **options},
                                    files={"files": (name, data, "application/octet-stream")})
        self.assertEqual(response.status_code, expected, response.text[:600])
        if expected == 200:
            return response.json()["sources"][0]

    def preview(self, parent, source):
        return self.ok(self.client.get(parent + "/sources/" + source["id"]))

    def snapshot(self):
        return investigation_context.capture(self.key, "alice", "test-request", "What happened?",
                                             lambda value: value, skill_snapshot=[])

    def test_other_json_stays_compatible_and_respects_json_pointer(self):
        data = b'{"values":[{"status":200},{"status":503}]}'
        source = self.upload(self.inv, "events.json", data, "other", record_path="/values")
        self.assertEqual(source["status"], "READY", source)
        rows = self.preview(self.inv, source)["records"]
        self.assertEqual([r["original_record"]["status"] for r in rows], [200, 503])
        self.upload(self.inv, "events.json", data, "config-json", 422, record_path="/values")
        self.upload(self.inv, "wrong.pdf", data, "other", 422)
        self.assertEqual(len(self.storage.objects), 1)

    def test_custom_revision_duplicate_identity_and_layout_change(self):
        def fixed(length):
            return definition("Codes", "pos", positions=[{"name": "code", "start": 1, "end": length}])
        first = catalog.create(self.bob, fixed(3))
        data = b"00012\n00134"
        source = self.upload(self.inv, "codes.dat", data, first)
        self.assertEqual(source["status"], "READY", source)
        self.assertEqual(self.upload(self.inc, "codes.dat", data, first)["status"], "DUPLICATE")
        saved = self.preview(self.inc, source)
        self.assertEqual(saved["evidence_type_name"], "Codes")
        self.assertEqual(saved["records"][0]["original_record"], {"code": "000"})
        self.assertEqual(saved["records"][1]["location"]["line_number"], 2)
        second = catalog.save_revision(first["id"], self.bob, first["revision"]["id"], fixed(4))
        self.upload(self.inv, "codes.dat", data, first, 422)
        edit = self.inc + "/sources/" + source["id"] + "/type"
        response = self.client.put(edit, json=selection(second))
        self.assertEqual(response.status_code, 422, response.text)
        self.assertIn("original file", response.text)
        newer = self.upload(self.inc, "codes.dat", data, second)
        self.assertNotEqual(source["id"], newer["id"])
        self.assertEqual(self.preview(self.inc, newer)["records"][0]["original_record"], {"code": "0001"})
        catalog.soft_delete(first["id"], self.bob, second["revision"]["id"])
        self.upload(self.inc, "codes.dat", data, second, 422)
        self.assertEqual(self.preview(self.inv, source)["evidence_type_revision_id"], first["revision"]["id"])

    def test_change_type_preserves_original_records_and_prior_request(self):
        data = b"value\n42\n"
        kind = catalog.create(self.bob, definition("Test measurements", "csv"))
        source = self.upload(self.inv, "measurements.csv", data, kind)
        self.assertEqual(source["status"], "READY", source)
        self.upload(self.inc, "measurements.csv", data, kind)
        investigation_store.attach(self.key, self.user, source["id"], [1])
        original = self.preview(self.inv, source)
        context = self.snapshot()
        self.assertIn("Test measurements", str(investigation_context.prepared(context, 6000)))
        self.assertEqual(context["evidence"][0]["evidence_type"], kind["id"])
        path = "/sources/" + source["id"] + "/type"
        self.user = self.bob
        self.assertEqual(self.client.put(self.inv + path, json={"evidence_type": "other"}).status_code, 403)
        self.assertEqual(self.client.put(self.inc + path, json={"evidence_type": "other"}).status_code, 403)
        self.user = {"userid": "manager", "role": "Power User"}
        self.ok(self.client.put(self.inc + path, json={"evidence_type": "stage-a"}))
        self.user = {"userid": "alice", "role": "User"}
        self.assertEqual(self.preview(self.inv, source)["evidence_type"], "stage-a")
        self.ok(self.client.put(self.inv + path, json={"evidence_type": "other"}))
        self.assertEqual(self.preview(self.inc, source)["records"], original["records"])
        self.assertEqual(investigation_context.saved("test-request")["snapshot"]["evidence"][0]
                         ["evidence_type_revision_id"], kind["revision"]["id"])

    def test_retry_uses_saved_layout_even_when_type_was_deleted(self):
        first = catalog.create(self.user, definition("Events", "json"))
        source = self.upload(self.inv, "events.json", b'{"items":[{"x":12}]}', first, record_path="/missing")
        self.assertEqual(source["status"], "FAILED", source)
        updated = catalog.save_revision(first["id"], self.user, first["revision"]["id"],
                                        definition("Events", "csv"))
        catalog.soft_delete(first["id"], self.user, updated["revision"]["id"])
        url = self.inv + "/sources/" + source["id"] + "/reparse"
        self.assertEqual(self.client.post(url, json={"format": "csv"}).status_code, 422)
        self.ok(self.client.post(url, json={"record_path": "/items"}))
        saved = self.preview(self.inv, source)
        self.assertEqual(saved["records"][0]["original_record"], {"x": 12})
        self.assertEqual(saved["evidence_type_revision_id"], first["revision"]["id"])

    def test_ini_clone_and_compatible_change_preserve_setting_locations(self):
        config = catalog.detail("config-ini", self.user)
        clone = catalog.clone("config-ini", self.bob, "Application INI", config["revision"]["id"])
        source = self.upload(self.inv, "app.ini", b"[db]\nport=0001\n", clone)
        original = self.preview(self.inv, source)
        self.assertEqual(original["records"][0]["original_record"], {"path": "/db/port", "value": "0001"})
        url = self.inv + "/sources/" + source["id"] + "/type"
        self.ok(self.client.put(url, json=selection(config)))
        updated = self.preview(self.inv, source)
        self.assertEqual(updated["evidence_type"], "config-ini")
        self.assertEqual(updated["records"], original["records"])
        self.upload(self.inv, "bad.txt", b"port=50", config, 422)
        self.upload(self.inv, "app.ini", b"port=50", config, 422, record_path="/db")

    def test_terraform_and_ini_s3_imports_filter_files_by_type(self):
        self.storage.objects["input", "infra/main.tf"] = b"  name = var.app\n"
        self.storage.objects["input", "infra/app.ini"] = b"[db]\nport=0030\n"
        self.storage.objects["input", "infra/data.tfstate"] = b"{}"
        for base, kind, filename, expected in (
            (self.inv, "source-code", "main.tf", {"text": "  name = var.app"}),
            (self.inc, "config-ini", "app.ini", {"path": "/db/port", "value": "0030"}),
        ):
            with self.subTest(kind=kind):
                choice = selection(catalog.detail(kind, self.user))
                uri = "s3://input/infra/"
                response = self.ok(self.client.post(base + "/s3/resolve", json={**choice, "uris": [uri]}))
                self.assertEqual([f["uri"] for f in response["files"]], [uri + filename])
                result = self.ok(self.client.post(base + "/sources/s3", json={**choice, "objects": response["files"]}))
                row = self.preview(base, result["sources"][0])["records"][0]
                self.assertEqual(row["original_record"], expected)

    def test_paginated_s3_selection_filtering_and_import(self):
        self.storage.objects["input", "src/app.cpp"] = b"int main() {}\n"
        self.storage.objects["input", "src/ignored.csv"] = b"id\n12"
        self.storage.objects["input", "src/settings.yml"] = b"mode: off"
        uri = "s3://input/src/"
        for base, kind, suffix in [(self.inc, "source-code", "app.cpp"),
                                   (self.inv, "config-yaml", "settings.yml")]:
            with self.subTest(kind=kind):
                choice = selection(catalog.detail(kind, self.user))
                seen, token = [], ""
                while True:
                    result = self.ok(self.client.get(base + "/s3", params={
                        **choice, "uri": uri, "token": token, "browse": True}))
                    seen.extend(result["files"])
                    token = result["next_token"]
                    if not token:
                        break
                self.assertEqual([f["uri"] for f in seen], [uri + suffix])
                review = self.ok(self.client.post(base + "/s3/resolve", json={**choice, "uris": [uri]}))
                self.assertEqual(review["files"], seen)
                response = self.ok(self.client.post(base + "/sources/s3", json={**choice, "objects": seen}))
                source = response["sources"][0]
                self.assertEqual(source["status"], "READY", source)
                saved = self.preview(base, source)
                self.assertEqual(saved["original_uri"], uri + suffix)
                self.assertEqual(saved["evidence_type_revision_id"], choice["evidence_type_revision_id"])
                self.assertEqual(self.storage.reads[-1], ("input", "src/" + suffix, "etag"))
                if kind == "source-code":
                    self.assertEqual(saved["records"][0]["record_kind"], "source_code")
                response = self.client.post(base + "/sources/s3", json={
                    **choice, "objects": [{"uri": uri + "ignored.csv"}]})
                self.assertEqual(response.status_code, 422)
        self.assertEqual(len(self.storage.reads), 2)

    def test_document_locations_and_warning_exclusion(self):
        data = pdf(b"", b"BT /F1 12 Tf 40 155 Td (Report) Tj ET").getvalue()
        source = self.upload(self.inv, "report.pdf", data, "document-pdf")
        self.assertEqual(source["status"], "READY", source)
        records = self.preview(self.inv, source)["records"]
        self.assertEqual(records[0]["record_kind"], "extraction_warning")
        self.assertEqual(records[1]["location"]["page_number"], 2)
        investigation_store.attach(self.key, self.user, source["id"])
        captured = self.snapshot()["evidence"][0]
        warnings = captured["provenance"]["extraction_warnings"]
        self.assertEqual([w["location"]["page_number"] for w in warnings], [1])
        snapshot = captured["records"]
        self.assertEqual([row["record_number"] for row in snapshot], [2])
        self.assertEqual(snapshot[0]["location"]["page_number"], 2)
        empty = self.upload(self.inv, "blank.pdf", pdf(b"").getvalue(), "document-pdf")
        self.assertEqual(empty["status"], "FAILED")
        self.assertIn("OCR", empty["error"])
        data = docx(paragraph("Summary", "Heading1") + paragraph("Results")).getvalue()
        note = self.upload(self.inc, "note.docx", data, "document-docx")
        self.assertEqual(note["status"], "READY", note)
        self.assertIn("paragraph_number", self.preview(self.inc, note)["records"][-1]["location"])

    def test_citations_follow_selected_document_positions_and_keep_aliases(self):
        report = self.upload(self.inv, "report.pdf", pdf(b"", _TABLE_PAGE).getvalue(), "document-pdf")
        investigation_store.attach(self.key, self.user, report["id"], [2, 4])
        body = paragraph("Summary", "Heading1") + paragraph("Results") + (
            "<w:tbl><w:tr><w:tc>" + paragraph("Payment") + "</w:tc></w:tr></w:tbl>")
        note = self.upload(self.inv, "note.docx", docx(body).getvalue(), "document-docx")
        investigation_store.attach(self.key, self.user, note["id"], [2, 3])
        captured = self.snapshot()
        self.storage.objects.clear()
        aliases = {
            f"source:{report['id']}:record:2": "E12", f"source:{report['id']}:record:4": "E13",
            f"source:{note['id']}:record:2": "E14", f"source:{note['id']}:record:3": "E15",
        }
        citations = collector_tool_store.assessment_citation_labels("test-request", captured, aliases)
        self.assertEqual(set(citations), set(aliases))
        self.assertCountEqual(citations.values(), [
            "E12 — Document · PDF · report.pdf · page 2",
            "E13 — Document · PDF · report.pdf · page 2 · table 1 · row 2",
            "E14 — Document · DOCX · note.docx · paragraph 2",
            "E15 — Document · DOCX · note.docx · table 1 · row 1",
        ])
        self.assertFalse(self.storage.reads)

    def test_citations_use_saved_type_and_location_only(self):
        kind = catalog.create(self.user, definition("Transactions", "pos",
            positions=[{"name": "code", "start": 1, "end": 3}]))
        samples = [
            ("codes.dat", b"503", kind, "Transactions · codes.dat · line 1"),
            ("main.tf", b"  region = var.region", "source-code", "Source Code · main.tf · line 1"),
            ("application.ini", b"[database]\n# connection\n\nconnection_timeout=30", "config-ini",
             "Configuration · INI · application.ini · line 4 · /database/connection_timeout"),
            ("app.cpp", b"return 1;", "source-code", "Source Code · app.cpp · line 1"),
            ("app.yaml", b"payment:\n  timeout: 3", "config-yaml",
             "Configuration · YAML · app.yaml · document 1 · line 2 · /payment/timeout"),
            ("app.json", b'{"a/b":{"max":3}}', "config-json",
             "Configuration · JSON · app.json · /a~1b/max"),
            ("app.xml", b"<server><port>80</port></server>", "config-xml",
             "Configuration · XML · app.xml · line 1 · /server[1]/port[1]"),
            ("events.jsonl", b'\n{"location":{"page_number":99},"record_number":7}', "raw-logs",
             "Raw logs · events.jsonl · line 2 · record 1"),
        ]
        expected = {}
        for name, data, choice, title in samples:
            source = self.upload(self.inv, name, data, choice)
            investigation_store.attach(self.key, self.user, source["id"])
            expected[f"source:{source['id']}:record:1"] = title
        snapshot = self.snapshot()
        catalog.soft_delete(kind["id"], self.user, kind["revision"]["id"])
        labels = collector_tool_store.assessment_citation_labels("test-request", snapshot)
        self.assertEqual({ref: label.split(" — ", 1)[1] for ref, label in labels.items()}, expected)

    def test_history_and_remediation_share_citations_without_rewriting_saved_text(self):
        source = self.upload(self.inv, "app.cpp", b"// first\nreturn 1;", "source-code")
        investigation_store.attach(self.key, self.user, source["id"], [2])
        request = collector_tool_store.create("alice", "web")
        investigation_context.capture(self.key, "alice", request, "Why?", lambda v: v, skill_snapshot=[])
        collector_tool_store.save(request, {}, "COMPLETED")
        collector_tool_store.save_response(request, "Previously saved text")
        detail = collector_tool_store.history_detail(request, self.user)
        ref = f"source:{source['id']}:record:2"
        title = "E1 — Source Code · app.cpp · line 2"
        self.assertEqual(detail["execution"]["assessment_citations"], {ref: title})
        self.assertEqual(detail["response_text"], "Previously saved text")
        # Also exercise fallback when a prior history projection omitted the label map.
        detail["execution"].pop("assessment_citations")
        with patch.object(collector_tool_store, "history_detail", return_value=detail):
            captured = remediation_context.capture(self.key, request, None, self.user)
        self.assertEqual(captured["evidence"]["E1"]["label"], title)
        self.assertEqual(captured["references"][ref], title)

    def test_citation_falls_back_to_record_for_legacy_or_invalid_location(self):
        source = {"name": "results.parquet", "evidence_type": "stage-b"}
        for location in (None, {}, {"page_number": True, "line_number": 0, "row_number": -1},
                         {"path": ["invalid"]}, "unavailable"):
            with self.subTest(location=location):
                row = {"record_number": 8, "location": location, "original_record": {"page_number": 4}}
                self.assertEqual(collector_tool_store.imported_record_citation(source, row),
                                 "stage-b · results.parquet · record 8")

    def test_legacy_sources_and_other_raw_log_formats(self):
        data = b'{"request_id":"req42","message":"timeout"}\n'
        source = self.upload(self.inv, "api.jsonl", data, "raw-logs")
        self.assertEqual(source["status"], "READY", source)
        with database_layer.connect("server") as db:
            db.execute("UPDATE rca_evidence_sources SET evidence_type_revision_id=NULL, "
                       "evidence_type_name=NULL WHERE id=?", (source["id"],))
            db.execute("UPDATE rca_evidence_records SET record_kind=NULL,location_json='{}' "
                       "WHERE source_id=?", (source["id"],))
        duplicate = self.upload(self.inc, "api.jsonl", data, "raw-logs")
        self.assertEqual((duplicate["id"], duplicate["status"]), (source["id"], "DUPLICATE"))
        investigation_store.attach(self.key, self.user, source["id"])
        context = self.snapshot()
        self.assertEqual(context["evidence_type_revisions"], [
            {"type_id": "raw-logs", "revision_id": None, "status": "unversioned"}])
        saved = context["evidence"][0]
        self.assertEqual(saved["evidence_type"], "raw-logs")
        self.assertEqual(investigation_context.evidence_type_guidance(context, {saved["evidence_id"]}), [])
        self.assertEqual(saved["records"][0]["original_record"]["request_id"], "req42")
        self.assertNotIn("location", saved["records"][0])
        self.ok(self.client.put(self.inv + "/sources/" + source["id"] + "/type",
                                json={"evidence_type": "other"}))
        self.assertEqual(self.preview(self.inc, source)["evidence_type_name"], "Other")
        self.assertEqual(self.upload(self.inv, "api.log", b"retrying", "raw-logs")["status"], "READY")

    def test_reject_invalid_revision_or_extension_before_uploading_batch(self):
        kind = catalog.create(self.user, definition("Invoices", "csv"))
        other = catalog.create(self.bob, definition("Generic CSV", "csv"))
        self.upload(self.inv, "items.csv", b"id\n12", kind["id"], 422,
                    evidence_type_revision_id=other["revision"]["id"])
        self.upload(self.inv, "items.csv", b"id\n12", "unknown", 422)
        self.upload(self.inc, "items.csv", b"id\n12", "stage-a", 422,
                    evidence_type_revision_id="builtin-changed")
        response = self.client.post(self.inv + "/sources/upload", data=selection(kind), files=[
            ("files", ("rows.csv", b"id\n12")), ("files", ("bad.json", b"{}"))])
        self.assertEqual(response.status_code, 422, response.text)
        self.assertFalse(self.storage.objects)
        self.assertFalse(self.ok(self.client.get(self.inv))["sources"])

    def test_snapshot_uses_pinned_revisions_after_edit_and_delete(self):
        first = catalog.create(self.bob, definition("Codes", "pos",
            positions=[{"name": "id", "start": 1, "end": 2}]))
        for number in (1, 2):
            source = self.upload(self.inv, f"codes{number}.dat", f"0{number}".encode(), first)
            investigation_store.attach(self.key, self.user, source["id"])
        second = catalog.save_revision(first["id"], self.bob, first["revision"]["id"],
            definition("Codes", "pos", interpretation="New three-character code",
                       positions=[{"name": "id", "start": 1, "end": 3}]))
        source = self.upload(self.inv, "codes3.dat", b"003", second)
        investigation_store.attach(self.key, self.user, source["id"])
        catalog.soft_delete(first["id"], self.bob, second["revision"]["id"])
        captured = self.snapshot()
        revisions = captured["evidence_type_revisions"]
        self.assertEqual(len(revisions), 2)
        for item in revisions:
            original = (first if item["number"] == 1 else second)["revision"]
            self.assertEqual(item["definition"], original["definition"])
            self.assertEqual(item["revision_id"], original["id"])
            self.assertEqual(item["content_sha256"], original["content_sha256"])
            self.assertFalse(item["definition_redacted"])
        self.assertEqual(investigation_context.saved("test-request")["snapshot"], captured)
        self.assertNotIn("rca_instructions", str(investigation_context.prepared(captured, 6000)))
        # Advice has its own budget and binds to each saved version even after deletion.
        ids = {s["name"]: s["evidence_id"] for s in captured["evidence"]}
        groups = investigation_context.evidence_type_guidance(captured, set(ids.values()))
        self.assertEqual(len(groups), 2)
        self.assertEqual({g["interpretation"]: set(g["applies_to"]) for g in groups}, {
            "Read the columns.": {ids["codes1.dat"], ids["codes2.dat"]},
            "New three-character code": {ids["codes3.dat"]},
        })
        self.assertEqual(investigation_context.evidence_type_guidance(captured, {ids["codes2.dat"]}), [{
            "name": "Codes", "applies_to": [ids["codes2.dat"]],
            "interpretation": "Read the columns.", "rca_instructions": "Cite records.",
        }])

    def test_type_guidance_reaches_each_stage_and_is_audited_separately(self):
        from loghawk.api.services import collector_tool_service as service
        kind = catalog.create(self.user, definition("Settlements", "csv",
            interpretation="91 means issuer unavailable. token=private-text",
            rca_instructions="Compare declines by issuer. E999 is a field code."))
        for name, code in (("before.csv", "00"), ("after.csv", "91")):
            src = self.upload(self.inv, name, f"code\n{code}".encode(), kind)
            investigation_store.attach(self.key, self.user, src["id"])
        rid = collector_tool_store.create("alice", "web")
        question = "Why was this payment declined?"
        snapshot = investigation_context.capture(self.key, "alice", rid, question, service.redact, skill_snapshot=[])
        catalog.soft_delete(kind["id"], self.user, kind["revision"]["id"])
        refs = service.assessment.context_references(snapshot)
        state = {
            "investigation_context": snapshot, "original_question": question, "question": question,
            "evidence_aliases": service.assessment.assign_aliases(refs),
            "messages": [{"role": "system", "content": snapshot["prompts"][2]["text"].split("[explanation]")[0]},
                         {"role": "user", "content": question}],
            "catalog": {}, "budget": 12000, "model_turns": 0, "discovery_calls": 0,
            "execution_requests": 0, "evidence_reads": 0, "limits": {"MAX_MODEL_TURNS": 5},
        }
        with patch.object(service, "_input_tokens", return_value=1000):
            loop, prep = service._prepare_loop_inputs(rid, state, service._available_tools(state))
            reply = {"content": json.dumps(service.assessment.partial("Missing outcome confirmation."))}
            with patch.object(service, "_publish_progress"), patch.object(service, "_start_explanation"), \
                    patch.object(service, "_audited_tool_turn", return_value=reply) as turn:
                service._structured_final_assessment(rid, state, "alice", service.time.monotonic() + 90)
            turn.assert_called_once()
            final = turn.call_args.args[1]
            invocation = collector_tool_store.begin_invocation(rid, "explanation", {"model": "test"}, "test")
            explanation = service._explanation_messages(state, collector_tool_store.execution_summary(rid), invocation)
        expected = [{"name": "Settlements", "applies_to": ["S1", "S2"],
                     "interpretation": "91 means issuer unavailable. token=[REDACTED]",
                     "rca_instructions": "Compare declines by issuer. E999 is a field code."}]
        self.assertIn("search_evidence", loop[0]["content"])
        self.assertIn(prep["guidance_input"], loop[1]["content"])
        self.assertEqual(json.loads(prep["guidance_input"])["evidence_type_guidance"], expected)
        for messages in (loop, final, explanation):
            self.assertNotIn("private-text", str(messages))
            self.assertNotIn("issuer unavailable", messages[0]["content"])
            self.assertEqual(str(messages).count("issuer unavailable"), 1)
        for messages in (final, explanation):
            self.assertEqual(json.loads(messages[-1]["content"])["evidence_type_guidance"], expected)
        self.assertEqual(state["model_evidence_labels"], ["E1", "E2"])
        detail = collector_tool_store.history_detail(rid, self.user)
        saved = next(view for view in detail["evidence_views"] if view["stage"] == "explanation_evidence_type_guidance_input")
        self.assertFalse(saved["transformation"]["citable"])
        self.assertEqual(saved["invocation_id"], invocation)
        self.assertEqual(saved["model_evidence_text"], prep["guidance_input"])

    def test_actual_format_and_changed_builtin_are_distinct_from_clone_default(self):
        source = self.upload(self.inv, "events.json", b'{"rows":[{"id":1}]}', "other", record_path="/rows")
        investigation_store.attach(self.key, self.user, source["id"])
        captured = self.snapshot()
        provenance = captured["evidence"][0]["provenance"]
        self.assertEqual(provenance["format"], "json")
        self.assertEqual(provenance["record_path"], "/rows")
        self.assertEqual(provenance["record_count"], 1)
        self.assertEqual(provenance["size_bytes"], len(b'{"rows":[{"id":1}]}'))
        self.assertTrue(provenance["snapshot_uri"].startswith("s3://saved/snapshots/"))
        saved = captured["evidence_type_revisions"][0]
        self.assertTrue(saved["builtin"])
        changed = catalog._BUILTINS["other"].model_copy(update={"description": "New definition"})
        with patch.dict(catalog._BUILTINS, {"other": changed}):
            current = investigation_context.capture(self.key, "alice", "later", "Question", lambda v: v,
                                                    skill_snapshot=[])
            self.assertEqual(current["evidence_type_revisions"][0]["status"], "unavailable")
            self.assertNotIn("definition", current["evidence_type_revisions"][0])
            self.assertEqual(investigation_context.evidence_type_guidance(current, {"S1"}), [])
            self.assertEqual(investigation_context.evidence_type_guidance(captured, {"S1"})[0]["name"], "Other")
            self.assertEqual(investigation_context.saved("test-request")["snapshot"], captured)

    def test_redaction_covers_type_definitions_and_verifies_original_hash(self):
        from loghawk.api.services.collector_tool_service import redact
        kind = catalog.create(self.user, definition("Rows", "csv", interpretation="token=sample-private-value"))
        source = self.upload(self.inv, "data.csv", b"value\n1", kind)
        investigation_store.attach(self.key, self.user, source["id"])
        captured = investigation_context.capture(self.key, "alice", "masked", "Question", redact,
                                                 skill_snapshot=[])
        revision = captured["evidence_type_revisions"][0]
        self.assertTrue(revision["definition_redacted"])
        notes = investigation_context.evidence_type_guidance(captured, {"S1"})
        self.assertEqual(notes[0]["interpretation"], "token=[REDACTED]")
        self.assertEqual(revision["content_sha256"], kind["revision"]["content_sha256"])
        self.assertNotIn("sample-private-value", str(investigation_context.saved("masked")))
        with database_layer.connect("server") as db:
            db.execute("UPDATE rca_evidence_type_revisions SET content_sha256=? WHERE id=?",
                       ("0" * 64, kind["revision"]["id"]))
        with self.assertRaisesRegex(catalog.Conflict, "revision hash"):
            self.snapshot()
        self.assertIsNone(investigation_context.saved("test-request"))

    @patch.dict("os.environ", {"LH_RCA_MAX_SNAPSHOT_MIB": "1"})
    @patch.object(investigation_context, "utc_now", return_value="2026-01-01T00:00:00Z")
    def test_snapshot_limit_counts_utf8_bytes(self, _now):
        def capture(request_id, question):
            return investigation_context.capture(self.key, "alice", request_id, question,
                                                 lambda value: value, skill_snapshot=[])

        empty = capture("empty", "")
        remaining = 1024 * 1024 - len(investigation_store.encode(empty).encode("utf-8"))
        question = "é" + "x" * (remaining - 2)
        capture("at-limit", question)
        self.assertEqual(investigation_context.saved("at-limit")["snapshot"]["question"], question)
        with self.assertRaisesRegex(ValueError, "exceeds 1 MiB .*LH_RCA_MAX_SNAPSHOT_MIB"):
            capture("over-limit", question + "x")
        self.assertIsNone(investigation_context.saved("over-limit"))

    def test_snapshot_limit_requires_positive_integer(self):
        for value in ("0", "-1", "1.5", "invalid"):
            with self.subTest(value=value), patch.dict("os.environ", {"LH_RCA_MAX_SNAPSHOT_MIB": value}):
                with self.assertRaisesRegex(ValueError, "LH_RCA_MAX_SNAPSHOT_MIB"):
                    self.snapshot()
        self.assertIsNone(investigation_context.saved("test-request"))

    def test_limits_and_snapshot_integrity(self):
        with patch.object(imports.config, "LH_INVESTIGATION_MAX_RECORDS_PER_FILE", 1):
            source = self.upload(self.inv, "report.csv", b"status\nok\nfailed", "other")
        self.assertEqual(source["status"], "FAILED", source)
        self.assertFalse(self.preview(self.inv, source)["records"])
        self.storage.objects[next(iter(self.storage.objects))] = b"status\nchanged"
        path = self.inv + "/sources/" + source["id"] + "/reparse"
        self.assertEqual(self.client.post(path, json={"format": "csv"}).status_code, 422)
        self.assertFalse(self.preview(self.inv, source)["records"])


if __name__ == "__main__":
    unittest.main()
