"""Isolated collector-tool tests: no production databases, LLMs or collectors."""

import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
EMPTY = {"type": "object", "properties": {}, "additionalProperties": False}


def setUpModule():
    global temporary, environment, config, db, models, service, store, tasks, contracts, registry
    temporary = tempfile.TemporaryDirectory(prefix="loghawk-tool-tests-")
    values = {name: temporary.name for name in (
        "LH_DATA_DIR", "LH_SERVER_LANCEDB_FILE_PATH", "LH_CONSOLE_LANCEDB_FILE_PATH",
        "LH_DOCS_STORAGE_DIR_PATH", "LH_LOG_DIR", "LH_FEATURE_DIR",
        "LH_ANOMALY_DETECTION_DIR", "LH_MODEL_DIR")}
    values.update(LH_DUCKDB_FILE_PATH="", LH_SERVER_DATABASE_URL="sqlite:///:memory:",
                  LH_CONSOLE_DATABASE_URL="sqlite:///:memory:")
    environment = patch.dict(os.environ, values)
    environment.start()
    from loghawk import config
    from loghawk.database import database_layer as db, models
    from loghawk.api.services import collector_tool_service as service, collector_tool_store as store, task_store2 as tasks
    from loghawk.builtin_tasks import contracts, builtin_task_registry as registry


def tearDownModule():
    environment.stop()
    temporary.cleanup()


class ToolTests(unittest.TestCase):
    def setUp(self):
        from sqlalchemy import create_engine
        from sqlalchemy.pool import StaticPool
        self.engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        models.SERVER_METADATA.create_all(self.engine)
        self.addCleanup(self.engine.dispose)
        for name, value in {
            "LH_LLM_TOOL_CALLING_ENABLED": True, "LH_LLM_TOOL_CONTEXT_LENGTH": 16000,
            "LH_LLM_TOOL_MAX_TOKENS": 1024, "LH_LLM_TOOL_MAX_DISCOVERY_CALLS": 5,
            "LH_LLM_TOOL_MAX_EXECUTION_REQUESTS": 5,
            "LH_LLM_TOOL_TIMEOUT_SECONDS": 120, "LH_LLM_TOOL_MAX_RESULT_CHARS": 2000,
        }.items():
            self.patch(config, name, value)
        self.patch(db, "get_engine", lambda role: self.engine)
        self.patch(db, "initialize_database", lambda role: None)
        self.patch(tasks, "initialize_database", lambda role: None)
        self.patch(tasks, "get_userid", lambda: "engineer")
        with db.connect("server") as connection:
            connection.execute("INSERT INTO auth_users (userid,password_hash,role,created_at,updated_at) VALUES ('engineer','unused','User','now','now')")
        self.runner = self.patch(service.task_runner, "run_version", Mock(return_value={
            "run_id": "run-1", "status": "COMPLETED", "stdout": "healthy"}))
        self.model = Mock()
        self.model.explain_collector_evidence.return_value = "Healthy [run-1]"
        self.patch(service, "get_llm_client", lambda: self.model)

    def patch(self, obj, name, value):
        mocker = patch.object(obj, name, value)
        mocker.start()
        self.addCleanup(mocker.stop)
        return value

    def collector(self, policy="auto-approved", schema=EMPTY, approved=True, enabled=True, kind="collector"):
        task = tasks.create_task({"name": "pods-" + os.urandom(3).hex(), "description": "Read pod health",
                                  "task_kind": kind, "execution_policy": policy, "artifact_type": "python"})
        artifact = tasks.save_artifact(task["id"], "print('healthy')", arguments_schema=schema)
        tasks.set_artifact_policy(task["id"], artifact["id"], approved=approved, enabled=enabled)
        return tasks.get_task(task["id"])

    def discover(self, task):
        return {"role": "assistant", "content": "", "tool_calls": [{
            "id": "discover", "type": "function", "function": {
                "name": "list_collectors", "arguments": json.dumps({"query": task["name"]})}}]}

    def call(self, task, args=None, call_id="call-1"):
        payload = {"collector_id": "collector_" + task["id"],
                   "version": str(task["latest_artifact"]["version"]), "arguments": args or {}}
        return {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function",
                "function": {"name": "execute_collector", "arguments": json.dumps(payload)}}]}

    def start(self):
        return service.start([{"role": "user", "content": "Check pod health"}], "engineer")

    def pending(self, task):
        self.model.complete_tool_turn.side_effect = [self.discover(task), self.call(task)]
        return self.start()

    def confirm(self, pending, approved=True, userid="engineer"):
        return service.resume(pending["request_id"], userid, pending["pending"]["confirmation_id"], approved)

    def test_discovery_schema_deduplication_preserves_distinct_contracts(self):
        from copy import deepcopy
        supplied = {"collector_id": "query", "name": "query", "version": "1",
                    "execution_policy": "ai-assisted", "arguments_schema": EMPTY}
        changed_schema = {**supplied, "collector_id": "changed",
                          "arguments_schema": {"type": "object", "required": ["query"]}}
        changed_version = {**supplied, "version": "2"}
        changed_policy = {**supplied, "execution_policy": "auto-approved"}
        new_collector = {**supplied, "collector_id": "new"}
        items = [{**supplied, "description": "Query application metrics"},
                 changed_schema, changed_version, changed_policy, new_collector]
        skill_data = {"resolved_collector_contracts": [
            supplied, {**supplied, "collector_id": "changed"}]}
        messages = [{"role": "tool", "tool_call_id": "discovery",
                     "content": json.dumps({"collectors": items, "total_matches": 5})},
                    {"role": "tool", "tool_call_id": "other",
                     "content": json.dumps({"collectors": [supplied]})}]
        original = deepcopy(messages)
        copied = deepcopy(messages)
        count = service._deduplicate_skill_discovery_contracts(
            copied, {"discovery"}, skill_data)
        self.assertEqual(count, 1)
        result = json.loads(copied[0]["content"])
        self.assertEqual(result["total_matches"], 5)
        self.assertNotIn("arguments_schema", result["collectors"][0])
        self.assertEqual(result["collectors"][0]["argument_schema_source"],
                         "activated_skill_contract")
        self.assertEqual(result["collectors"][0]["description"], "Query application metrics")
        self.assertEqual(result["collectors"][1:], items[1:])
        self.assertEqual(copied[1], original[1])
        self.assertEqual(messages, original)

    def test_snapshot_read_scheduling_and_legacy_requests(self):
        source = {"records": [{"record_number": 1}], "evidence_id": "S1"}
        snapshot = {"evidence": [source], "current_check_enforcement_version": 2,
                    "investigation_priority": "historical_then_current"}
        state = {"investigation_context": snapshot, "discovery_calls": 0, "execution_requests": 0,
                 "catalog": {}, "model_turns": 1, "limits": {"MAX_MODEL_TURNS": 8},
                 "current_check": {"required": False, "status": "not_required"}}

        def readers():
            names = {t["function"]["name"] for t in service._available_tools(state)}
            return names & service.evidence_tools.TOOL_NAMES

        self.assertFalse(readers())  # legacy snapshot
        snapshot["evidence_tools"] = {"version": 1, "max_reads": 2}
        self.assertEqual(readers(), service.evidence_tools.TOOL_NAMES)
        state["current_check"] = {"required": True, "status": "pending"}
        self.assertFalse(readers())
        state["current_check"]["status"] = "attempted"
        state["evidence_reads"] = 2
        self.assertFalse(readers())
        state["evidence_reads"] = 0
        state["model_turns"] = 7
        self.assertFalse(readers())
        state["model_turns"] = 1
        source["records"].clear()
        self.assertFalse(readers())

    def test_snapshot_search_replay_citation_and_history(self):
        from loghawk.api.services import investigation_store
        user = {"userid": "engineer", "role": "User"}
        key = investigation_store.create(user, "Historical requests", {})["id"]
        with db.connect("server") as connection:
            connection.execute("""INSERT INTO rca_evidence_sources
                (id,userid,name,evidence_type,format,status,mapping_json,record_count,created_at,updated_at)
                VALUES ('orders','engineer','orders.csv','other','csv','READY','{}',80,'now','now')""")
            for number in range(1, 81):
                fields = {"status": 200, "message": "successful"}
                if number >= 79:
                    fields.update(message="unselected timeout" if number == 79 else "payment timeout",
                                  password="private-value", evidence_ref="E999")
                connection.execute("""INSERT INTO rca_evidence_records
                    (id,source_id,record_number,original_record_json,created_at)
                    VALUES (?,'orders',?,?,'now')""", (str(number), number, json.dumps(fields)))
        investigation_store.attach(key, user, "orders", [*range(1, 79), 80])

        def turn(index, name, **payload):
            return {"role": "assistant", "content": "", "tool_calls": [{
                "id": f"tool-{index}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(payload)}}]}

        claim = {"text": "A payment timeout was recorded.", "references": ["E79"]}
        self.model.complete_tool_turn.side_effect = [
            turn(1, "record_current_check", required=False, status="not_required",
                 reason="Only historical records were requested.", skip_reason="none", collector_references=[]),
            turn(2, "search_evidence", query="TIMEOUT"),
            turn(3, "search_evidence", query=" timeout ", offset=0),
            turn(4, "read_evidence", evidence_id="S9"),
            turn(5, "compare_evidence", left="E1", right="E79", field="status"),
            turn(6, "finish_investigation", observations=[claim], hypotheses=[], contradictions=[],
                 conclusion=claim, missing_evidence=[], next_steps=[],
                 runbook_search={"requested": False, "reason": "The request only addresses the attached file."}),
        ]
        with patch.dict(os.environ, {"LH_LLM_TOOL_MAX_EVIDENCE_READS": "2"}), \
                patch.object(service, "_input_tokens", return_value=1000), \
                patch.object(service, "_perform_explanation", side_effect=lambda rid, attempt, _: (rid, attempt)):
            rid, attempt = service.start([{"role": "user", "content": "Find a timeout in the file."}],
                                         "engineer", investigation_id=key)
        history = store.history_detail(rid, user)
        self.assertEqual(history["settings"]["effective_limits"]["MAX_EVIDENCE_READS"], 2)
        self.assertIsNone(store.history_detail(rid, {"role": "User", "userid": "someone-else"}))
        snapshot = history["investigation"]["snapshot"]
        self.assertEqual(snapshot["evidence"][0]["evidence_id"], "S1")
        self.assertNotIn("unselected timeout", json.dumps(snapshot))
        events = [e for e in history["events"] if e["tool_type"] in ("evidence_read", "evidence_replay")]
        self.assertEqual([(e["tool_type"], e["status"]) for e in events], [
            ("evidence_read", "COMPLETED"), ("evidence_replay", "COMPLETED"),
            ("evidence_read", "REJECTED"), ("evidence_read", "COMPLETED")])
        self.assertTrue(all(e["run_id"] is None for e in events))
        self.assertEqual(json.loads(events[1]["result_text"])["original_event_id"], events[0]["id"])
        self.assertNotIn("private-value", str(events))
        hit = json.loads(events[0]["result_text"])["records"][0]
        self.assertEqual((hit["record_number"], hit["evidence_ref"]), (80, "E79"))
        self.assertEqual(hit["fields"]["password"], "[REDACTED]")
        self.assertTrue(json.loads(events[3]["result_text"])["equal"])
        execution = store.execution_summary(rid)
        self.assertEqual(execution["succeeded"], 0)
        self.assertEqual(execution["loop_progress"]["evidence_reads"], 2)
        self.assertEqual(execution["loop_progress"]["knowledge_searches"], 0)
        self.assertEqual(execution["assessment"]["conclusion"]["references"], ["source:orders:record:80"])
        views = [v for v in history["evidence_views"] if v["tool_call_id"] == events[0]["id"]]
        self.assertTrue(any("payment timeout" in v["model_evidence_text"] for v in views))
        turns = self.model.complete_tool_turn.call_args_list
        self.assertNotIn("payment timeout", str(turns[1].args[0]))
        self.assertIn("payment timeout", str(turns[2].args[0]))
        self.assertFalse(service.evidence_tools.TOOL_NAMES &
                         {t["function"]["name"] for t in turns[-1].args[1]})
        ctx = attempt["context"]
        with patch.object(service, "_input_tokens", return_value=1000):
            explanation = service._explanation_messages(ctx, execution)
        self.assertIn("payment timeout", str(explanation))
        self.assertIn("E79", ctx["model_evidence_labels"])
        self.assertNotIn("E999", ctx["model_evidence_labels"])
        self.runner.assert_not_called()

    def test_citation_schema_is_scoped_to_each_call_and_status_branch(self):
        from loghawk.builtin_tasks.contracts import validate_arguments
        a = service.assessment
        ctx = {"investigation_context": {"explanation_format_version": 2,
                                         "current_status_policy": {"format_version": 2}}}
        labels = ["E7364", "E2", "S1", "incident_context"]
        recent = {"candidate_observations": [{"reference": "E7364"}, {"reference": "E999"}]}
        schema = service._explanation_schema(ctx, labels, recent)
        fields = schema["properties"]
        claims = fields["assessment"]["properties"]
        for key in ("observations", "hypotheses", "contradictions", "conclusion"):
            claim = claims[key] if key == "conclusion" else claims[key]["items"]
            self.assertEqual(claim["properties"]["references"]["items"]["enum"], ["E2", "E7364"])
        status = fields["current_status"]["properties"]
        self.assertEqual(status["references"]["items"]["enum"], ["E2", "E7364"])
        outcome = status["application_outcomes"]["properties"]["references"]
        self.assertEqual(outcome["items"]["enum"], ["E7364"])
        review = a.citation_schema(service.conclusion_review.response_schema(1), labels, recent)
        issues = review["properties"]["issues"]["items"]["properties"]
        self.assertEqual(issues["references"]["items"]["enum"], ["E2", "E7364"])
        self.assertEqual(review["properties"]["current_status"]["properties"]["references"]["items"]["enum"],
                         ["E7364"])
        empty = service._explanation_schema({}, [], None)
        self.assertEqual(empty["properties"]["conclusion"]["properties"]["references"]["maxItems"], 0)
        self.assertNotIn("enum", a.CLAIM["properties"]["references"]["items"])
        draft = a.partial("Review the record.")
        draft["conclusion"]["references"] = ["E2"]
        validate_arguments(fields["assessment"], draft)
        for bad in ("S1", "incident_context", "E999"):
            draft["conclusion"]["references"] = [bad]
            with self.assertRaises(ValueError):
                validate_arguments(fields["assessment"], draft)

    def test_source_and_metadata_warnings_only_offer_supplied_records(self):
        a = service.assessment
        sources = [{"source_id": "one", "evidence_id": "S1", "name": "orders.jsonl"},
                   {"source_id": "two", "evidence_id": "S2", "name": "payments.jsonl"}]
        refs = {"source:one:record:1": "record", "collector:abc": "collector"}
        aliases = {"source:one:record:1": "E2", "source:one:record:2": "E3",
                   "source:two:record:1": "E4", "collector:abc": "E5"}
        draft = a.partial("Review the records.")
        draft["conclusion"]["references"] = ["E5", "S1", "S2", "incident_context", "E999"]
        with self.assertRaises(a.CitationReviewRequired) as raised:
            a.validate_model_assessment(draft, aliases, refs, sources=sources)
        review = raised.exception.review
        warnings = review["warnings"]
        self.assertEqual([w["reason"] for w in warnings],
                         ["source_label", "source_label", "metadata_label", "unknown_label"])
        self.assertIn("orders.jsonl", warnings[0]["message"])
        self.assertIn("E2", warnings[0]["message"])
        self.assertNotIn("E3", warnings[0]["message"])
        self.assertIn("No record", warnings[1]["message"])
        self.assertEqual(review["supplied_references"]["conclusion:0"], ["collector:abc"])
        self.assertIn("orders.jsonl", a.render_citation_draft(review))

    def test_guidance_uses_only_spare_tokens_and_visible_source_envelopes(self):
        def source(i):
            return {"source_id": f"file{i}", "evidence_id": f"S{i}", "evidence_type": "custom",
                    "evidence_type_revision_id": str(i), "records": [{"record_number": 1}]}

        def revision(i):
            return {"type_id": "custom", "revision_id": str(i), "status": "pinned", "definition": {
                "name": "Codes", "interpretation": "large" * 400 if i == 1 else "short",
                "rca_instructions": "Check the code."}}

        snapshot = {"evidence_type_guidance_version": 1, "evidence": [source(i) for i in (1, 2, 3, 4)],
                    "evidence_type_revisions": [revision(i) for i in (1, 2, 3)]}
        prepared = {"evidence": [{"evidence_id": "S1", "records": [{"evidence_ref": "E1"}]},
                                 {"evidence_id": "S4", "records": []}]}
        read = {"records": [{"evidence_id": "S2", "evidence_ref": "E2", "fields": {"evidence_id": "S3"}}]}
        events = [{"tool_type": "evidence_read", "call_id": "read", "evidence": json.dumps(read)}]

        def build(context, views, guidance=None):
            payload = {"context": context, "read": json.loads(views[0]["text"])}
            if guidance:
                payload["evidence_type_guidance"] = guidance
            return [{"role": "user", "content": json.dumps(payload)}]

        def cost(messages, tools, model):
            return len(messages[0]["content"])

        with patch.object(service.investigation_context, "prepared", return_value=prepared), \
                patch.object(service, "_input_tokens", side_effect=cost):
            def run(data, budget):
                return service._prepare_model_inputs(data, events, {}, build, [], budget,
                                                     context_length=budget + 500, max_tokens=500)
            legacy = dict(snapshot)
            legacy.pop("evidence_type_guidance_version")
            base, previous = run(legacy, 5000)
            self.assertNotIn("guidance_input", previous)
            self.assertNotIn("evidence_type_guidance", previous["info"])
            size = cost(base, [], None)
            tight, skipped = run(snapshot, size + 1)
            self.assertEqual(tight, base)
            self.assertNotIn("guidance_input", skipped)
            self.assertEqual(skipped["info"]["evidence_type_guidance"]["omitted_revisions"], 2)
            messages, result = run(snapshot, size + 500)

        payload = json.loads(messages[0]["content"])
        self.assertEqual(payload["context"], prepared)
        self.assertEqual(payload["read"], read)
        self.assertEqual(payload["evidence_type_guidance"], [{
            "name": "Codes", "applies_to": ["S2"], "interpretation": "short", "rca_instructions": "Check the code."}])
        info = result["info"]
        self.assertEqual(info["evidence_type_guidance"]["omitted_for_budget"], [["S1"]])
        self.assertEqual(info["evidence_type_guidance"]["unavailable_sources"], ["S4"])
        self.assertEqual(info["visible_evidence_labels"], ["E1", "E2"])
        self.assertEqual(info["reduction_steps"], [])
        self.assertEqual(info["reserved_output_tokens"], 500)
        self.assertEqual(info["estimated_input_tokens"], cost(messages, [], None))
        self.assertLessEqual(info["estimated_input_tokens"], size + 500)

    def test_read_schemas_yield_to_minimum_evidence_coverage(self):
        state = {"investigation_context": {
                     "evidence_tools": {"version": 1, "max_reads": 2, "max_result_chars": 2000},
                     "evidence": [{"source_id": "file", "evidence_id": "S1",
                                   "records": [{"record_number": 1, "original_record": {"id": 4}}]}]},
                 "evidence_aliases": {"source:file:record:1": "E1"},
                 "messages": [{"role": "system", "content": "Investigation"},
                              {"role": "user", "content": "Check history."}],
                 "catalog": {}, "budget": 5000, "model_turns": 1, "discovery_calls": 0,
                 "execution_requests": 0, "evidence_reads": 0}
        tools = service._available_tools(state)
        self.assertIn("search_evidence", [t["function"]["name"] for t in tools])

        def cost(messages, offered, model=None):
            return 9000 if any(t["function"]["name"] == "read_evidence" for t in offered) else 2000

        with patch.object(store, "execution_summary", return_value={"events": []}), \
                patch.object(service, "_input_tokens", side_effect=cost):
            messages, preparation = service._prepare_loop_inputs("request", state, tools)
        self.assertEqual(preparation["info"]["evidence_tools_omitted"], "input_budget")
        self.assertIn("E1", preparation["info"]["visible_evidence_labels"])
        finish = next(t["function"] for t in tools if t["function"]["name"] == "finish_investigation")
        refs = finish["parameters"]["properties"]["conclusion"]["properties"]["references"]
        self.assertEqual(refs["items"]["enum"], ["E1"])
        self.assertFalse(service.evidence_tools.TOOL_NAMES & {t["function"]["name"] for t in tools})

    def test_historical_then_current_scheduling(self):
        state = {"investigation_context": {
            "investigation_priority": "historical_then_current",
            "current_check_enforcement_version": 2,
            "current_query_focus_version": 1,
            "raw_correlation_scheduling_version": 2,
            "evidence": [{"evidence_type": "raw-logs"}]},
            "current_check": None, "catalog": {"query": {}},
            "discovery_calls": 0, "execution_requests": 0,
            "model_turns": 0, "raw_correlation_remaining_seconds": 600,
            "limits": {"MAX_MODEL_TURNS": 12, "MAX_DISCOVERY_CALLS": 6,
                       "MAX_EXECUTION_REQUESTS": 6, "MAX_RAW_CORRELATION_CALLS": 6,
                       "MAX_RAG_SEARCHES": 6}}

        def names():
            return {tool["function"]["name"] for tool in service._available_tools(state)}

        with patch.object(service.store, "execution_summary", return_value={"events": []}), \
                patch.object(service.current_status, "workflow_context", return_value={
                    "recent_discoveries": [], "qualifying_collector_call_ids": []}) as workflow:
            self.assertTrue(service._raw_correlation_independent(state))
            self.assertFalse(service._refresh_current_query_focus("request", state)["active"])
            self.assertEqual(names(), {"record_current_check"})

            state["current_check"] = {"required": True, "status": "pending"}
            self.assertNotIn("analyze_raw_logs", names())
            self.assertIn("search_knowledge", names())
            self.assertIn("execute_collector", names())
            focus = service._refresh_current_query_focus("request", state)
            self.assertTrue(focus["active"])
            self.assertEqual(focus["suggested_next_step"], "query_outcomes")
            workflow.return_value["qualifying_collector_call_ids"] = ["call-1"]
            self.assertEqual(service._refresh_current_query_focus("request", state)["suggested_next_step"],
                             "record_attempt")

            for status, required in (("attempted", True), ("skipped", True), ("not_required", False)):
                state["current_check"] = {"required": required, "status": status}
                self.assertFalse(service._refresh_current_query_focus("request", state)["active"])
                self.assertIn("analyze_raw_logs", names())
                self.assertIn("search_knowledge", names())

            # Previously saved requests retain their historical-first scheduling.
            state["investigation_context"]["investigation_priority"] = "historical_evidence"
            state["current_check"] = {"required": True, "status": "pending"}
            self.assertFalse(service._refresh_current_query_focus("request", state)["active"])
            self.assertIn("analyze_raw_logs", names())

    def test_no_progress_recovery_rebuilds_focused_input(self):
        from copy import deepcopy
        schema = {"type": "object", "properties": {"query": {"type": "string"}}}
        contract = {"collector_id": "query", "name": "query", "version": "1",
                    "execution_policy": "ai-assisted", "arguments_schema": schema}
        target = {"name": "query", "version": "1", "policy": "ai-assisted",
                  "description": "Query outcomes", "schema": schema}
        skill_data = {"resolved_collector_contracts": [contract]}
        question = "Check impact and historical evidence"
        records = [
            {"tool_type": "collector", "call_id": "current-1", "collector": "query",
             "version": "1", "status": "COMPLETED", "run_id": "run-1", "arguments": {"query": "errors"},
             "evidence": json.dumps({"evidence_ref": "collector:current-1", "result": {"data": [7]}})},
            {"tool_type": "knowledge_search", "call_id": "rag-1", "collector": "search_knowledge",
             "status": "COMPLETED", "evidence": json.dumps({"evidence_ref": "rag:1", "text": "Runbook"})},
            {"tool_type": "collector", "call_id": "reject-1", "collector": "query", "status": "REJECTED",
             "reason": "Duplicate query; reuse saved evidence."},
        ]
        state = {"investigation_context": {
                    "conversation": [{"role": "user", "content": "Earlier user scope"},
                                     {"role": "user", "content": question}],
                    "no_progress_recovery_prompt": {"text": "[no_progress_recovery] Choose a useful action."}},
                 "messages": [{"role": "system", "content": "Investigation instructions"},
                              {"role": "user", "content": question},
                              {"role": "assistant", "content": "REPETITIVE" * 10000},
                              {"role": "tool", "tool_call_id": "old", "content": "OLD_TOOL_REPLY" * 10000}],
                 "original_question": question, "catalog": {"query": target, "other": {**target, "name": "other"}},
                 "no_progress_recovery": {"status": "offered"},
                 "budget": 16000, "discovery_calls": 1, "execution_requests": 1,
                 "evidence_aliases": {"collector:current-1": "E1", "rag:1": "E2"},
                 "raw_correlation_continuations": {
                     "C1": {"fingerprint": "f", "cursor": 1},
                     "C2": {"fingerprint": "f", "cursor": 2}},
                 "raw_correlation_results": {"f:1": 0},
                 "redact_evidence": False}
        original = deepcopy(state)
        tools = [{"function": {"name": name}} for name in ("execute_collector", "analyze_raw_logs")]
        with patch.object(service.store, "execution_summary", return_value={"events": records}), \
                patch.object(service.skill_runtime, "model_context", return_value=("Skill instructions", skill_data)), \
                patch.object(service.skill_runtime, "input_metadata", return_value={}), \
                patch.object(service.investigation_context, "prepared", return_value={"incidents": [], "evidence": []}), \
                patch.object(service, "_input_tokens", side_effect=lambda m, t, model: len(json.dumps(m)) // 3):
            messages, preparation = service._prepare_loop_inputs("request", state, tools)

        self.assertEqual(state, original)
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertIn("Skill instructions", messages[0]["content"])
        text = messages[1]["content"]
        self.assertIn(question, text)
        self.assertIn("Runbook", text)
        self.assertIn('"data":[7]', text)
        self.assertIn("Duplicate query", text)
        self.assertNotIn("REPETITIVE", text)
        self.assertNotIn("OLD_TOOL_REPLY", text)
        self.assertEqual(preparation["info"]["visible_evidence_labels"], ["E1", "E2"])
        self.assertEqual(preparation["info"]["focused_recovery"]["planning_messages_removed"], 2)
        focused = json.loads(preparation["focused_recovery_input"])
        self.assertEqual([item["collector_id"] for item in focused["additional_collector_contracts"]], ["other"])
        self.assertEqual(focused["unused_raw_log_continuation_arguments"], [{"continuation": "C2"}])

    def test_catalog_requires_policy_approval_enabled_schema_and_kind(self):
        eligible = self.collector()
        for kwargs in ({"policy": "manual"}, {"policy": "disabled"}, {"approved": False},
                       {"enabled": False}, {"schema": None}, {"kind": "general"}):
            self.collector(**kwargs)
        custom = [key for key, item in service.catalog().items() if item["kind"] == "custom"]
        self.assertEqual(custom, ["collector_" + eligible["id"]])

    def test_auto_approved_uses_exact_version_and_server_audit(self):
        task = self.collector()
        result = self.pending(task)
        self.assertEqual(result["status"], "COMPLETED")
        self.runner.assert_called_once()
        self.assertEqual(self.runner.call_args.args[1]["id"], task["latest_artifact"]["id"])
        with db.connect("server") as connection:
            row = connection.execute(
                "SELECT * FROM llm_tool_calls WHERE request_id=? AND run_id=?",
                (result["request_id"], "run-1")).fetchone()
            self.assertEqual(row["origin_userid"], "engineer")
            self.assertEqual((row["origin"], row["run_id"], row["status"]), ("AI", "run-1", "COMPLETED"))
            state = json.loads(connection.execute(
                "SELECT state_json FROM llm_tool_requests WHERE id=?", (result["request_id"],)
            ).fetchone()["state_json"])
            self.assertEqual(set(state), {"explanation"})
            self.assertEqual(state["explanation"]["status"], "COMPLETED")

    def test_assisted_waits_and_rejects_wrong_user_id_and_replay(self):
        task = self.collector(policy="ai-assisted")
        pending = self.pending(task)
        self.assertEqual(pending["status"], "PENDING")
        self.runner.assert_not_called()
        with self.assertRaises(ValueError):
            self.confirm(pending, userid="other")
        with self.assertRaises(ValueError):
            service.resume(pending["request_id"], "engineer", "stale-confirmation", True)
        self.assertEqual(self.confirm(pending)["status"], "COMPLETED")
        with self.assertRaises(ValueError):
            self.confirm(pending)
        self.runner.assert_called_once()

    def test_cancel_does_not_execute_or_continue_model(self):
        pending = self.pending(self.collector(policy="ai-assisted"))
        self.assertEqual(self.confirm(pending, False)["status"], "CANCELLED")
        self.runner.assert_not_called()
        self.assertEqual(self.model.complete_tool_turn.call_count, 2)
        self.model.explain_collector_evidence.assert_not_called()

    def test_expired_confirmation(self):
        pending = self.pending(self.collector(policy="ai-assisted"))
        with db.connect("server") as connection:
            connection.execute("UPDATE llm_tool_requests SET expires_at = '2000-01-01'")
        with self.assertRaises(ValueError):
            self.confirm(pending)
        self.runner.assert_not_called()

    def test_revocation_before_confirmation_prevents_execution(self):
        task = self.collector(policy="ai-assisted")
        pending = self.pending(task)
        tasks.set_artifact_policy(task["id"], task["latest_artifact"]["id"], enabled=False)
        result = self.confirm(pending)
        self.runner.assert_not_called()
        self.assertEqual(result["execution"]["failed"], 1)
        self.assertIn("no longer eligible", str(self.model.explain_collector_evidence.call_args.args[0]))

    def test_new_version_never_replaces_confirmed_version(self):
        task = self.collector(policy="ai-assisted")
        pending = self.pending(task)
        tasks.save_artifact(task["id"], "print('different')", arguments_schema=EMPTY)
        self.confirm(pending)
        self.assertEqual(self.runner.call_args.args[1]["id"], task["latest_artifact"]["id"])

    def test_deleted_version_cannot_run(self):
        task = self.collector(policy="ai-assisted")
        pending = self.pending(task)
        tasks.delete_artifact_version(task["id"], task["latest_artifact"]["id"])
        self.confirm(pending)
        self.runner.assert_not_called()

    def test_manual_policy_after_proposal_cannot_run(self):
        task = self.collector(policy="ai-assisted")
        pending = self.pending(task)
        tasks.set_task_execution_policy(task["id"], "manual")
        self.confirm(pending)
        self.runner.assert_not_called()

    def test_invalid_arguments_are_rejected_before_reserving_execution(self):
        self.patch(config, "LH_LLM_TOOL_MAX_EXECUTION_REQUESTS", 1)
        task = self.collector()
        self.model.complete_tool_turn.side_effect = [
            self.discover(task), self.call(task, {"undeclared": "value"}), self.call(task, call_id="corrected")]
        result = self.start()
        self.assertEqual(result["execution"]["rejected"], 1)
        self.assertEqual(result["execution"]["succeeded"], 1)
        self.runner.assert_called_once()
        self.assertEqual(self.runner.call_args.args[3], {})

    def test_excessive_parallel_calls_rejected_before_any_execution(self):
        self.patch(config, "LH_LLM_TOOL_MAX_EXECUTION_REQUESTS", 1)
        task = self.collector()
        response = self.call(task)
        response["tool_calls"].extend(self.call(task, call_id="call-2")["tool_calls"])
        self.model.complete_tool_turn.side_effect = [self.discover(task), response]
        result = self.start()
        self.assertEqual(result["status"], "FAILED")
        self.assertIn("in one batch", result["response"])
        self.runner.assert_not_called()

    def _run_investigation(self, responses):
        from loghawk.api.services import investigation_store
        user = {"userid": "engineer", "role": "User"}
        key = investigation_store.create(user, "Check pod health", {})["id"]
        self.model.complete_tool_turn.side_effect = responses
        with patch.object(service, "_input_tokens", return_value=1000), \
                patch.object(service, "_perform_explanation", side_effect=lambda rid, *_: rid):
            rid = service.start([{"role": "user", "content": "Review saved pod evidence."}],
                                "engineer", investigation_id=key)
        return store.history_detail(rid, user)

    def test_model_timeout_uses_saved_evidence_once(self):
        from litellm.exceptions import Timeout as LiteLLMTimeout
        error = LiteLLMTimeout("Connection timed out", model="qwen", llm_provider="ollama_chat")
        self._assert_saved_evidence_recovery(error, "model_call_timeout")

    @staticmethod
    def _provider_error(detail="XML syntax error on line 26: unexpected EOF", provider="ollama_chat"):
        from litellm.exceptions import InternalServerError
        return InternalServerError("Ollama_chatException - " + json.dumps({"error": detail}),
                                   model="bonsai-2:9b", llm_provider=provider)

    def test_ollama_tool_parse_error_uses_saved_evidence_once(self):
        self._assert_saved_evidence_recovery(self._provider_error(), "tool_call_parse_error")

    def _assert_saved_evidence_recovery(self, error, trigger):
        task = self.collector()
        check = {"role": "assistant", "content": "", "tool_calls": [{
            "id": "check", "type": "function", "function": {"name": "record_current_check",
                "arguments": json.dumps({"required": False, "status": "not_required",
                    "reason": "Only saved pod observations were requested.",
                    "skip_reason": "none", "collector_references": []})}}]}
        claim = {"text": "The collector reported healthy pods.", "references": ["E1"]}
        result = {"observations": [claim], "hypotheses": [], "contradictions": [],
                  "missing_evidence": [], "conclusion": claim, "next_steps": []}
        self.patch(config, "LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS", 50)
        self.patch(config, "LH_LLM_TOOL_MAX_MODEL_TURNS", 6)
        history = self._run_investigation([
            check, self.discover(task), self.call(task),
            error,
            {"role": "assistant", "content": json.dumps(result)}])
        failed, recovered = history["invocations"][-2:]
        self.assertEqual((failed["status"], recovered["stage"], recovered["status"]),
                         ("FAILED", "finish_recovery", "COMPLETED"))
        recovery = self.model.complete_tool_turn.call_args
        self.assertEqual(recovery.args[1], [])
        schema = recovery.kwargs["response_schema"]
        self.assertEqual(schema, service.assessment.citation_schema(service.assessment.ASSESSMENT_SCHEMA, ["E1"]))
        self.assertIn(service._json(schema), recovery.args[0][0]["content"])
        self.assertLessEqual(recovery.kwargs["timeout"], 50)
        payload = json.loads(recovery.args[0][-1]["content"])
        self.assertEqual(payload["finalization"]["kind"], trigger)
        self.assertIn("healthy", str(payload["evidence"]))
        execution = history["execution"]
        self.assertEqual(execution["assessment"]["conclusion"]["text"], claim["text"])
        self.assertEqual(execution["loop_progress"]["model_turns"], 5)
        self.assertFalse(execution["loop_progress"]["partial"])
        self.runner.assert_called_once()

    def test_recovery_timeout_stops_and_unrelated_errors_do_not_retry(self):
        for error, turns, count in [(TimeoutError("timed out"), 3, 2),
                                    (TimeoutError("last turn"), 1, 1),
                                    (self._provider_error(), 1, 1),
                                    (self._provider_error("model unavailable"), 3, 1),
                                    (self._provider_error(provider="bedrock"), 3, 1),
                                    (ValueError("timeout"), 3, 1)]:
            with self.subTest(error=error), patch.object(config, "LH_LLM_TOOL_MAX_MODEL_TURNS", turns):
                history = self._run_investigation([error, TimeoutError("final timed out")])
                self.assertEqual(len(history["invocations"]), count)
                self.assertTrue(history["execution"]["loop_progress"]["partial"])
        self.runner.assert_not_called()

    def test_ollama_parse_error_during_json_recovery_stops(self):
        self.patch(config, "LH_LLM_TOOL_MAX_MODEL_TURNS", 4)
        error = self._provider_error()
        history = self._run_investigation([error, error])
        self.assertEqual(self.model.complete_tool_turn.call_count, 2)
        self.assertTrue(history["execution"]["loop_progress"]["partial"])
        self.runner.assert_not_called()

    def test_finish_rejection_identifies_both_string_arrays(self):
        def turn(key, name, **payload):
            return {"role": "assistant", "content": "", "tool_calls": [{
                "id": key, "type": "function",
                "function": {"name": name, "arguments": json.dumps(payload)}}]}

        self.patch(config, "LH_LLM_TOOL_MAX_MODEL_TURNS", 8)
        task = self.collector()
        claim = {"text": "The collector reported healthy pods.", "references": ["E1"]}
        common = dict(observations=[claim], hypotheses=[], contradictions=[], conclusion=claim,
                      runbook_search={"requested": False, "reason": "Only saved pod evidence requested."})
        history = self._run_investigation([
            turn("check", "record_current_check", required=False, status="not_required",
                 reason="Historical records only.", skip_reason="none", collector_references=[]),
            self.discover(task), self.call(task),
            turn("bad", "finish_investigation", **common, missing_evidence=[claim], next_steps=[claim]),
            turn("fixed", "finish_investigation", **common,
                 missing_evidence=["No traces."], next_steps=["Check traces."])])
        rejected = next(e for e in history["events"] if e["status"] == "REJECTED")
        feedback = rejected["result_text"]
        self.assertIn("must have type string", feedback)
        correction = json.loads(feedback.split("Assessment format correction:\n")[1])
        self.assertEqual(correction["invalid_fields"], ["missing_evidence", "next_steps"])
        messages = self.model.complete_tool_turn.call_args.args[0]
        self.assertTrue(any(m.get("role") == "tool" and feedback in m["content"] for m in messages))
        self.assertEqual(history["execution"]["assessment"]["next_steps"], ["Check traces."])
        self.runner.assert_called_once()

    def test_timeout_after_model_prevents_execution(self):
        task = self.collector()
        clock = [0]
        self.patch(service.time, "monotonic", lambda: clock[0])

        def respond(*args, **kwargs):
            if self.model.complete_tool_turn.call_count == 1:
                return self.discover(task)
            clock[0] = 121
            return self.call(task)

        self.model.complete_tool_turn.side_effect = respond
        result = self.start()
        self.assertEqual(result["status"], "FAILED")
        self.assertIn("budget exhausted", result["response"])
        self.assertEqual(self.model.complete_tool_turn.call_count, 2)
        self.runner.assert_not_called()

    def test_human_wait_does_not_consume_processing_budget(self):
        clock = [0]
        self.patch(service.time, "monotonic", lambda: clock[0])
        pending = self.pending(self.collector(policy="ai-assisted"))
        clock[0] = 5000
        self.confirm(pending)
        self.assertEqual(self.runner.call_args.kwargs["timeout"], 120)

    def test_multiple_proposals_do_not_accept_previous_confirmation(self):
        task = self.collector(policy="ai-assisted")
        response = self.call(task)
        response["tool_calls"].extend(self.call(task, call_id="call-2")["tool_calls"])
        self.model.complete_tool_turn.side_effect = [self.discover(task), response]
        first = self.start()
        second = self.confirm(first)
        self.assertEqual(second["status"], "PENDING")
        with self.assertRaises(ValueError):
            self.confirm(first)
        self.assertEqual(self.runner.call_count, 1)
        self.confirm(second)
        self.assertEqual(self.runner.call_count, 2)

    def test_model_failure_does_not_retry_completed_collector(self):
        task = self.collector()
        self.model.explain_collector_evidence.side_effect = RuntimeError("Model unavailable")
        result = self.pending(task)
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["execution"]["succeeded"], 1)
        self.assertIn("Model unavailable", result["response"])
        self.runner.assert_called_once()

    def test_concurrent_confirmation_claims_only_once(self):
        from concurrent.futures import ThreadPoolExecutor
        from sqlalchemy import create_engine
        with tempfile.TemporaryDirectory() as directory:
            engine = create_engine("sqlite:///" + str(Path(directory) / "claims.sqlite3"),
                                   connect_args={"check_same_thread": False})
            try:
                models.SERVER_METADATA.create_all(engine)
                with patch.object(db, "get_engine", lambda role: engine):
                    with db.connect("server") as connection:
                        connection.execute("INSERT INTO auth_users (userid,password_hash,role,created_at,updated_at) VALUES ('engineer','unused','User','now','now')")
                    request_id = store.create("engineer")
                    store.save(request_id, {"pending": {"confirmation_id": "one"}}, "PENDING")
                    def claim(_):
                        try:
                            store.claim(request_id, "engineer", "one")
                            return True
                        except ValueError:
                            return False
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        self.assertEqual(sorted(pool.map(claim, range(2))), [False, True])
            finally:
                engine.dispose()

    def test_result_redaction_and_bound(self):
        self.patch(config, "LH_LLM_API_KEY", "private-example-key")
        self.runner.return_value = {"run_id": "run-1", "status": "COMPLETED", "password": "do-not-show",
                                    "stdout": "private-example-key " + "a" * 10000}
        result = self.pending(self.collector())
        self.assertEqual(result["execution"]["succeeded"], 1)
        messages = self.model.explain_collector_evidence.call_args.args[0]
        evidence = json.loads(messages[-1]["content"])["evidence"]
        self.assertEqual(len(evidence), 1)
        text = json.dumps(evidence[0], ensure_ascii=False, separators=(",", ":"))
        self.assertLessEqual(len(text), 2000)
        self.assertNotIn("private-example-key", text)
        self.assertNotIn("do-not-show", text)

    def test_builtin_default_auto_approved_and_policy_override(self):
        names = ("prometheus-query", "prometheus-query-range", "kubernetes-deployment-config")
        registered = {task["name"]: task for task in registry.list_tasks(task_kind="collector")}
        eligible = service.catalog()
        for name in names:
            with self.subTest(name=name):
                self.assertTrue(registered[name]["approved"])
                self.assertTrue(registered[name]["enabled"])
                self.assertEqual(registered[name]["execution_policy"], "auto-approved")
                self.assertEqual(eligible["builtin_" + name.replace("-", "_")]["policy"], "auto-approved")

        registry.set_execution_policy("prometheus-query", "ai-assisted")
        self.assertEqual(service.catalog()["builtin_prometheus_query"]["policy"], "ai-assisted")
        registry.set_execution_policy("prometheus-query", "manual")
        self.assertNotIn("builtin_prometheus_query", service.catalog())

    def test_schema_defaults_ranges_and_unknown_fields(self):
        schema = {"type": "object", "properties": {"count": {"type": "integer", "minimum": 1,
                   "maximum": 10, "default": 2}}, "additionalProperties": False}
        self.assertEqual(contracts.validate_arguments(schema, {}), {"count": 2})
        for args in ({"count": True}, {"count": 11}, {"extra": 2}):
            with self.assertRaises(ValueError):
                contracts.validate_arguments(schema, args)
        with self.assertRaises(ValueError):
            contracts.validate_schema({**EMPTY, "$ref": "https://invalid.example"})

    def test_schema_change_creates_unapproved_version_preserving_old(self):
        from loghawk.api.services import task_service2
        task = self.collector()
        schema = {**EMPTY, "properties": {"namespace": {"type": "string"}}}
        updated = task_service2.save_artifact_version(task["id"], "print('healthy')", arguments_schema=schema)
        self.assertEqual(updated["latest_artifact"]["version"], 2)
        self.assertFalse(updated["latest_artifact"]["approved"])
        self.assertFalse(updated["latest_artifact"]["enabled"])
        old = tasks.get_artifact_version(task["id"], task["latest_artifact"]["id"])
        self.assertEqual(old["arguments_schema"], EMPTY)
        self.assertTrue(old["approved"])

    def test_client_accepts_tool_only_response(self):
        import sys
        from types import SimpleNamespace
        from loghawk.llm.client import LiteLLMClient
        message = Mock()
        message.model_dump.return_value = self.call(self.collector())
        completion = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")]))
        with patch.dict(sys.modules, {"litellm": SimpleNamespace(completion=completion)}):
            result = LiteLLMClient().complete_tool_turn([], [], timeout=12)
        self.assertTrue(result["tool_calls"])
        self.assertEqual(completion.call_args.kwargs["num_retries"], 0)

    def test_api_requires_auth_and_manager_for_builtin_policy(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from loghawk.api.routers import console, collectors
        from loghawk.api.routers.auth import require_console_user
        app = FastAPI()
        app.include_router(console.router, prefix="/console")
        app.include_router(collectors.router, prefix="/collectors")
        with TestClient(app) as client:
            self.assertEqual(client.post("/console/chat", json={"messages": [{"role": "user", "content": "hello"}]}).status_code, 401)
            app.dependency_overrides[require_console_user] = lambda: {"userid": "engineer", "role": "User"}
            self.assertEqual(client.put("/collectors/prometheus-query/execution-policy", json={"execution_policy": "auto-approved"}).status_code, 403)
            app.dependency_overrides[require_console_user] = lambda: {"userid": "engineer", "role": "Power User"}
            self.assertEqual(client.put("/collectors/prometheus-query/execution-policy", json={"execution_policy": "ai-assisted"}).status_code, 200)
            self.assertEqual(client.post("/console/chat/no-id/confirm", json={"confirmation_id": "none", "approved": "yes"}).status_code, 422)
            self.assertEqual(client.post("/console/chat", json={"messages": [{"role": "system", "content": "execute"}]}).status_code, 422)

    def test_console_schema_editor_tracks_versions_and_cancel(self):
        import asyncio
        from loghawk.cli.hawk_console import CollectorArgumentReviewScreen, HawkConsole
        from textual.widgets import TextArea, Button, Input

        async def no_mount(self):
            pass  # Textual dispatches superclass handlers too: patch the actual handler.
        self.patch(HawkConsole, "on_mount", no_mount)

        async def check():
            app = HawkConsole()
            async with app.run_test(size=(160, 60)) as pilot:
                task = self.collector()
                app._load_task(task)
                await pilot.pause()
                schema = app.query_one("#collector-arguments-schema", TextArea)
                self.assertEqual(json.loads(schema.text), EMPTY)
                self.assertFalse(app._editor_is_dirty())
                schema.text = json.dumps({**EMPTY, "properties": {"query": {"type": "string"}}})
                await pilot.pause()
                self.assertTrue(app._editor_is_dirty())
                self.assertFalse(app.query_one("#save-version", Button).disabled)
                app._cancel_edit()
                await pilot.pause()
                self.assertEqual(json.loads(schema.text), EMPTY)
                app._finish_tool_chat({"status": "PENDING", "request_id": "r", "response": "Confirm",
                                       "pending": {"collector": "pods", "version": "1", "arguments": {}, "confirmation_id": "c"}})
                self.assertEqual(app._pending_collector_call["confirmation_id"], "c")
                await pilot.pause()
                self.assertIsInstance(app.screen, CollectorArgumentReviewScreen)
                self.assertTrue(app.query_one("#llm-input", Input).disabled)
                app.screen.dismiss({"status": "CANCELLED", "response": "Cancelled"})
                await pilot.pause()
                self.assertIsNone(app._pending_collector_call)
                self.assertFalse(app.query_one("#llm-input", Input).disabled)
        asyncio.run(check())

    def test_interface_attribution_and_confirmation_binding(self):
        for source in ("web", "console", "cli"):
            request_id = store.create("engineer", source)
            call_id = store.record(request_id, {"name": "pods"}, {}, "REJECTED", "test")
            with db.connect("server") as connection:
                row = connection.execute("SELECT origin, origin_userid, origin_software FROM llm_tool_calls WHERE id = ?", (call_id,)).fetchone()
                self.assertEqual((row["origin"], row["origin_userid"], row["origin_software"]), ("AI", "engineer", source))
            store.save(request_id, {"pending": {"confirmation_id": "token"}}, "PENDING")
            with self.assertRaises(ValueError):
                store.claim(request_id, "engineer", "token", "other")
            self.assertIn("pending", store.claim(request_id, "engineer", "token", source))
        with self.assertRaises(ValueError):
            store.create("engineer", "other")

    def test_web_rca_requires_auth_and_sets_source(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from loghawk.api.routers import rca
        from loghawk.api.routers.auth import require_webui_user
        app = FastAPI()
        app.include_router(rca.router, prefix="/rca")
        with TestClient(app) as client:
            self.assertIn(client.post("/rca/chat", json={"messages": [{"role": "user", "content": "hello"}]}).status_code, (401, 403))
            app.dependency_overrides[require_webui_user] = lambda: {"userid": "engineer"}
            with patch.object(rca.assistant_chat_service, "chat", return_value={"response": "ok"}) as chat:
                response = client.post("/rca/chat", json={"messages": [{"role": "user", "content": "hello"}], "origin_software": "console"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(chat.call_args.kwargs["origin_software"], "web")
                self.assertEqual(chat.call_args.args[1], "engineer")
            with patch.object(rca.collector_tool_service, "resume", return_value={"response": "cancelled"}) as resume:
                response = client.post("/rca/chat/r/confirm", json={"confirmation_id": "c", "approved": False})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(resume.call_args.kwargs["origin_software"], "web")

    def test_software_migration_preserves_records(self):
        from sqlalchemy import create_engine
        from alembic.migration import MigrationContext
        from alembic.operations import Operations
        from types import SimpleNamespace
        migration = importlib.import_module("loghawk.database.migrations.versions.0016_tool_origin_software")
        engine = create_engine("sqlite://")
        try:
            with engine.begin() as conn:
                for table in ("llm_tool_requests", "llm_tool_calls"):
                    conn.exec_driver_sql(f"CREATE TABLE {table} (id TEXT PRIMARY KEY)")
                    conn.exec_driver_sql(f"INSERT INTO {table} VALUES ('kept')")
                context = SimpleNamespace(config=SimpleNamespace(attributes={"database_role": "server"}))
                with patch.object(migration, "op", Operations(MigrationContext.configure(conn))), patch.object(migration, "context", context):
                    migration.upgrade()
                    migration.upgrade()
                for table in ("llm_tool_requests", "llm_tool_calls"):
                    self.assertEqual(conn.exec_driver_sql(f"SELECT id, origin_software FROM {table}").all(), [("kept", "console")])
            context.config.attributes["database_role"] = "console"
            with patch.object(migration, "context", context), patch.object(migration, "op") as operation:
                migration.upgrade()
                operation.get_bind.assert_not_called()
        finally:
            engine.dispose()

    def test_origin_userid_is_derived_from_request_owner(self):
        for userid in ("alice", "bob"):
            request_id = store.create(userid)
            call_id = store.record(request_id, {"name": "pods"}, {}, "REJECTED", "test")
            with db.connect("server") as connection:
                row = connection.execute("SELECT origin, origin_userid FROM llm_tool_calls WHERE id = ?", (call_id,)).fetchone()
                self.assertEqual((row["origin"], row["origin_userid"]), ("AI", userid))
        with self.assertRaises(ValueError):
            store.record("missing", {"name": "pods"}, {}, "REJECTED", "test")

    def test_origin_migration_backfills_without_losing_audit_rows(self):
        from sqlalchemy import create_engine, inspect
        from alembic.migration import MigrationContext
        from alembic.operations import Operations
        from types import SimpleNamespace
        migration = importlib.import_module("loghawk.database.migrations.versions.0015_tool_origin_userid")
        engine = create_engine("sqlite://")
        try:
            with engine.begin() as conn:
                conn.exec_driver_sql("CREATE TABLE llm_tool_requests (id TEXT PRIMARY KEY, userid TEXT NOT NULL)")
                conn.exec_driver_sql("CREATE TABLE llm_tool_calls (id TEXT PRIMARY KEY, request_id TEXT NOT NULL REFERENCES llm_tool_requests(id), origin TEXT NOT NULL DEFAULT 'ai', result_text TEXT)")
                for userid in ("alice", "bob"):
                    conn.exec_driver_sql("INSERT INTO llm_tool_requests VALUES (?, ?)", (userid, userid))
                    conn.exec_driver_sql("INSERT INTO llm_tool_calls VALUES (?, ?, 'ai', 'kept')", (userid, userid))
                context = SimpleNamespace(config=SimpleNamespace(attributes={"database_role": "server"}))
                with patch.object(migration, "op", Operations(MigrationContext.configure(conn))), patch.object(migration, "context", context):
                    migration.upgrade()
                rows = conn.exec_driver_sql("SELECT origin, origin_userid, result_text FROM llm_tool_calls ORDER BY id").all()
                self.assertEqual(rows, [("AI", "alice", "kept"), ("AI", "bob", "kept")])
                columns = {c["name"]: c for c in inspect(conn).get_columns("llm_tool_calls")}
                self.assertFalse(columns["origin_userid"]["nullable"])
                self.assertEqual(conn.exec_driver_sql("PRAGMA foreign_key_check").all(), [])
            context = SimpleNamespace(config=SimpleNamespace(attributes={"database_role": "console"}))
            with patch.object(migration, "context", context), patch.object(migration, "op") as operation:
                migration.upgrade()
                operation.get_bind.assert_not_called()
        finally:
            engine.dispose()

    def test_migration_preserves_existing_versions_for_both_roles(self):
        from sqlalchemy import create_engine, inspect
        from alembic import command
        from alembic.config import Config
        for role in ("console", "server"):
            engine = create_engine("sqlite://")
            try:
                with self.subTest(role=role), engine.connect() as conn:
                    cfg = Config(str(ROOT / "alembic.ini"))
                    cfg.set_main_option("script_location", str(ROOT / "src/loghawk/database/migrations"))
                    cfg.attributes.update(connection=conn, database_role=role)
                    command.upgrade(cfg, "0013_task_description")
                    columns = inspect(conn).get_columns("task_artifacts")
                    self.assertNotIn("arguments_schema_json", {col["name"] for col in columns})
                    self.assertNotIn("llm_tool_requests", inspect(conn).get_table_names())
                    conn.exec_driver_sql("INSERT INTO tasks (id,name,description,artifact_type,created_at,updated_at) VALUES ('t','kept','test','python','now','now')")
                    conn.exec_driver_sql("INSERT INTO task_artifacts (id,task_id,version,content,created_at) VALUES ('v','t',1,'print(42)','now')")
                    conn.commit()
                    command.upgrade(cfg, "0014_collector_tool_calling")
                    self.assertEqual(conn.exec_driver_sql("SELECT content FROM task_artifacts").scalar(), "print(42)")
                    self.assertIn("arguments_schema_json", {c["name"] for c in inspect(conn).get_columns("task_artifacts")})
                    tables = inspect(conn).get_table_names()
                    for table in ("llm_tool_requests", "llm_tool_calls"):
                        self.assertEqual(table in tables, role == "server")
                    if role == "server":
                        columns = inspect(conn).get_columns("collector_registry")
                        self.assertIn("execution_policy", {col["name"] for col in columns})
            finally:
                engine.dispose()


if __name__ == "__main__":
    unittest.main()
