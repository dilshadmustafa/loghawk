import json
import unittest
from pathlib import Path
from dataclasses import replace
from irl import Runtime, Evidence, Status, Finding, Hypothesis, IRLError, ParseError
from irl.demo import DemoBackend, DemoReasoner
from irl.ollama import OllamaReasoner

ROOT=Path(__file__).resolve().parents[1]

def run(source, backend=None, reasoner=None, **kwargs):
    return Runtime(backend or DemoBackend(),reasoner or DemoReasoner(),**kwargs).run(source)

class NoEvidence(DemoBackend):
    def initial_evidence(self,name): raise KeyError(name)
    def collectors(self): return []

class FakeCitation(DemoReasoner):
    def reason(self,question,evidence,skills): return Finding("Invented",["E9999"])

class OtherCitation(DemoReasoner):
    def reason(self,question,evidence,skills): return Finding("Out of scope",["E0002"])

class NoSupport(DemoReasoner):
    def evaluate(self,hypothesis,evidence,skills):
        return Hypothesis(hypothesis.name,hypothesis.claim,Status.SUPPORTED)

class Tests(unittest.TestCase):
    def test_all_examples(self):
        for f in sorted((ROOT/"examples").glob("*.irl")):
            with self.subTest(f=f.name):
                report=run(f.read_text())
                self.assertTrue(report["audit"])
                self.assertTrue(report["conclusions"])
                if f.name=="report_review.irl":
                    self.assertTrue(report["human_review_required"])

    def test_k8s_conclusion(self):
        report=run((ROOT/"examples/kubernetes_failure.irl").read_text())
        self.assertEqual(report["iterations"][0]["stop"],"sufficient_evidence")
        self.assertIn("dependency failure",report["conclusions"][0]["root_cause"])
        self.assertIn("prompt_set:evidence_first",report["skills"])
        self.assertNotIn("database_metrics",[a.get("collector") for a in report["audit"]])
        self.assertNotIn("manual_debug",[a.get("collector") for a in report["audit"]])

    def test_correlation_and_provenance(self):
        report=run((ROOT/"examples/correlation.irl").read_text())
        match=report["findings"]["related_logs"]["data"][0]
        self.assertEqual(match["keys"],{"trace_id":"trace-51"})
        self.assertEqual(match["left"]["row"]["service"],"payment-service")
        self.assertEqual(match["right"][0]["row"]["service"],"inventory-service")
        derived=[e for e in report["evidence"] if e["kind"]=="DERIVED"][0]
        self.assertEqual(set(derived["parents"]),{"E0001","E0002"})
        self.assertIn("citations_verified",[a["event"] for a in report["audit"]])

    def test_filter(self):
        report=run('collect application_logs\nonly_payment = filter application_logs where service = "payment-service"')
        matches=report["findings"]["only_payment"]["data"]
        self.assertEqual(len(matches),1)
        self.assertEqual(matches[0]["row"]["service"],"payment-service")

    def test_composite_correlation_no_false_join(self):
        report=run("evidence inventory_logs\nlogs = collect application_logs(service = \"payment-service\")\nc = correlate logs with inventory_logs by trace_id, service")
        self.assertEqual(report["findings"]["c"]["data"],[])

    def test_forged_citation_rejected(self):
        with self.assertRaisesRegex(IRLError,"invalid or out-of-scope"):
            run('evidence raw_logs\nreason { evidence: raw_logs; question: "why?" }',reasoner=FakeCitation())

    def test_out_of_scope_citation_rejected(self):
        with self.assertRaisesRegex(IRLError,"invalid or out-of-scope"):
            run('evidence raw_logs\nevidence inventory_logs\nreason { evidence: raw_logs; question: "why?" }',reasoner=OtherCitation())

    def test_supported_without_evidence_downgraded(self):
        report=run("evidence raw_logs\nhypothesis { test }\nevaluate hypotheses\nconclude with citations",reasoner=NoSupport())
        self.assertEqual(report["hypotheses"][0]["status"],Status.INCONCLUSIVE)
        self.assertIn("Inconclusive",report["conclusions"][0]["root_cause"])

    def test_denied_by_default(self):
        b=DemoBackend()
        report=run("collect manual_debug\ncollect disabled_collector\ncollect database_metrics",backend=b)
        self.assertEqual(b.calls,[])
        self.assertEqual(len([a for a in report["audit"] if a["event"]=="collection_denied"]),3)

    def test_ai_assisted_host_approval(self):
        b=DemoBackend()
        report=run("collect database_metrics\ncollect manual_debug",backend=b,approve=lambda *args:True)
        self.assertEqual([c[0] for c in b.calls],["database_metrics"])

    def test_collector_dedup(self):
        b=DemoBackend()
        run("collect application_logs\ncollect application_logs",backend=b)
        self.assertEqual(len(b.calls),1)

    def test_collection_budget(self):
        b=DemoBackend()
        report=run("collect application_logs\ncollect prometheus_metrics",backend=b,max_collections=1)
        self.assertEqual(len(b.calls),1)
        self.assertIn("prometheus_metrics",report["missing_evidence"])

    def test_no_progress(self):
        report=run("evidence missing_source\nhypothesis { X }\ninvestigate until sufficient_evidence {\ncollect additional_evidence\nevaluate hypotheses\n}\nconclude with citations",backend=NoEvidence())
        self.assertEqual(report["iterations"][0]["stop"],"no_progress")
        self.assertEqual(report["conclusions"][0]["confidence"],"inconclusive")

    def test_loop_limit(self):
        report=run("hypothesis { X }\ninvestigate until sufficient_evidence limit 1 iterations {\ncollect relevant_evidence\nevaluate hypotheses\n}")
        self.assertEqual(report["iterations"][0],{"iterations":1,"stop":"iteration_limit"})

    def test_source_validation_before_execution(self):
        b=DemoBackend()
        with self.assertRaises(ParseError):
            run("collect application_logs\nunknown_instruction",backend=b)
        self.assertEqual(b.calls,[])

    def test_invalid_loop_limit(self):
        with self.assertRaises(ParseError):
            run("investigate until sufficient_evidence limit 1000 iterations")

    def test_hash(self):
        e=Evidence.make("E1","source",[{"x":2}])
        self.assertTrue(e.verify())
        self.assertFalse(replace(e,payload_json="[]").verify())

    def test_declared_contradiction(self):
        report=run((ROOT/"examples/hypothesis.irl").read_text())
        self.assertEqual(report["hypotheses"][0]["status"],Status.INCONCLUSIVE)
        self.assertTrue(report["conclusions"][0]["uncertainties"]["conflicting_evidence"])

    def test_ollama_mock(self):
        calls=[]
        def transport(body):
            calls.append(body)
            return {"message":{"content":json.dumps({"claim":"Observed timeout","evidence_references":["E0001"],"uncertainty":"Cause unknown"})}}
        reasoner=OllamaReasoner("local-model",transport=transport)
        report=run('evidence raw_logs\nanswer = reason { evidence: raw_logs; question: "what happened?" }\nverify answer.evidence_references',reasoner=reasoner)
        self.assertEqual(report["findings"]["answer"]["evidence_references"],["E0001"])
        self.assertNotIn("tools",calls[0])
        self.assertEqual(calls[0]["format"]["type"],"object")

    def test_ollama_prohibits_tool_calls(self):
        reasoner=OllamaReasoner("local-model",transport=lambda r:{"message":{"tool_calls":[{}]}})
        with self.assertRaisesRegex(IRLError,"unexpected tool calls"):
            run('evidence raw_logs\nreason { evidence: raw_logs; question: "why?" }',reasoner=reasoner)

if __name__=="__main__": unittest.main()
