"""Offline, fictional fixtures and heuristic reasoner. Not an LLM or production adapter."""
from .model import Collector, Policy, Hypothesis, Finding, Status
from copy import deepcopy

T="2026-09-15T10:10:00Z"
PAY={"timestamp":T,"service":"payment-service","trace_id":"trace-51","request_id":"r-51",
     "event":"dependency_timeout","dependency":"inventory-service","message":"Inventory request timed out"}
INV={"timestamp":T,"service":"inventory-service","trace_id":"trace-51","request_id":"r-51",
     "event":"db_pool_exhausted","message":"Database connection pool exhausted"}
MET={"timestamp":T,"service":"inventory-service","event":"pool_saturation","pool_used":32,"pool_capacity":32}
BASE={
    "incidents":[{"timestamp":T,"service":"payment-service","severity":"CRITICAL"}],
    "stage_a":[{"timestamp":T,"service":"payment-service","error_count":52}],
    "stage_b":[{"timestamp":T,"service":"payment-service","anomaly":True}],
    "stage_c":[{"timestamp":T,"service":"payment-service","finding":"elevated error rate"}],
    "raw_logs":[PAY],
    "inventory_logs":[INV],
    "documents":[{"test":"demo_marker_A","value":12.0,"unit":"units","reference_low":4.0,"reference_high":10.0,
                  "report_date":"2026-10-01"},
                 {"test":"demo_marker_A","value":8.0,"unit":"units","reference_low":4.0,"reference_high":10.0,
                  "report_date":"2026-09-01"}],
    "patient_metadata":{"record":"fictional-example","age":None}
}
COLLECTED={
    "application_logs":[PAY,INV],
    "prometheus_metrics":[MET],
    "kubernetes_events":[{"timestamp":T,"service":"inventory-service","event":"pod_ready","ready":True}],
    "database_metrics":[MET],
    "manual_debug":[{"event":"debug"}],
    "disabled_collector":[{"event":"disabled"}]
}

class DemoBackend:
    def __init__(self):
        self.calls=[]
    def initial_evidence(self,name):
        return deepcopy(BASE[name])
    def collectors(self):
        return [
            Collector("application_logs",Policy.AUTO_APPROVED,description="Fictional log sample"),
            Collector("prometheus_metrics",Policy.AUTO_APPROVED,description="Fictional metrics"),
            Collector("kubernetes_events",Policy.AUTO_APPROVED,description="Fictional Kubernetes events"),
            Collector("database_metrics",Policy.AI_ASSISTED),
            Collector("manual_debug",Policy.MANUAL),
            Collector("disabled_collector",Policy.AUTO_APPROVED,enabled=False),
        ]
    def collect(self,name,args,scope):
        c=next(x for x in self.collectors() if x.name==name)
        if not c.enabled or not c.approved or c.policy==Policy.MANUAL:
            raise PermissionError("collector prohibited")
        self.calls.append((name,args,scope))
        data=deepcopy(COLLECTED[name])
        if "service" in args:
            data=[r for r in data if r.get("service")==args["service"]]
        # Scope and timestamps are fictional demo metadata, not live filtering.
        return data
    def prompt_set(self,name):
        return {"evidence_first":"Use evidence citations, report uncertainty, and distinguish observations from causes."}[name]
    def skill(self,name):
        skills={
            "kubernetes_troubleshooting":"Check pod health, events, resource saturation, dependency errors.",
            "prometheus_analysis":"Compare saturation metrics and incident time range."
        }
        return skills[name]

def rows(evidence):
    for e in evidence:
        data=e.payload
        if isinstance(data,dict): data=data.get("rows",[data])
        if isinstance(data,list):
            for row in data:
                if isinstance(row,dict):
                    yield e.id,row

class DemoReasoner:
    """Rule-based fake only. Shows runtime contracts without external dependencies."""
    def propose(self,evidence,objective,skills):
        return [Hypothesis("dependency_failure","dependency failure"),
                Hypothesis("resource_exhaustion","resource exhaustion"),
                Hypothesis("application_failure","application failure")]
    def evaluate(self,hypothesis,evidence,skills):
        claim=hypothesis.claim.lower()
        events=list(rows(evidence))
        event_ids=lambda event:list(dict.fromkeys(eid for eid,row in events if row.get("event")==event))
        if "dependency" in claim or "inventory timeout" in claim:
            support=event_ids("dependency_timeout")+event_ids("db_pool_exhausted")
            enough=bool(event_ids("dependency_timeout") and event_ids("db_pool_exhausted"))
        elif "resource exhaustion" in claim or "pool" in claim:
            support=event_ids("db_pool_exhausted")+event_ids("pool_saturation")
            enough=bool(event_ids("db_pool_exhausted") and event_ids("pool_saturation"))
        else:
            support=[]; enough=False
        contra=event_ids("hypothesis_refuted")
        status=Status.SUPPORTED if enough and not contra else Status.INCONCLUSIVE
        return Hypothesis(hypothesis.name,hypothesis.claim,status,list(dict.fromkeys(support)),contra,
            "Fictional rule matched related timeout/exhaustion records." if enough else "Demo rules found insufficient evidence.")
    def reason(self,question,evidence,skills):
        events=list(rows(evidence))
        q=question.lower()
        if any(x in q for x in ("laboratory","abnormalities","reference_ranges","missing_information")):
            lab=[(eid,r) for eid,r in events if "test" in r]
            if "missing_information" in q:
                missing=[eid for eid,r in events if "age" in r and r["age"] is None]
                return Finding("Example metadata has missing age." if missing else "No missing age detected by demo rule.",missing,
                               "Not a completeness or medical assessment.")
            vals=[{"evidence_id":eid,**r,"outside_range":not r["reference_low"]<=r["value"]<=r["reference_high"]}
                  for eid,r in lab if all(k in r for k in ("value","reference_low","reference_high"))]
            return Finding("Fictional report values and supplied reference ranges compared.",
                           list(dict.fromkeys(v["evidence_id"] for v in vals)),
                           "Illustration only; not a medical interpretation.",vals)
        timeout=[eid for eid,r in events if r.get("event")=="dependency_timeout"]
        pool=[eid for eid,r in events if r.get("event")=="db_pool_exhausted"]
        if timeout and pool:
            return Finding("The fictional payment timeout and inventory database pool exhaustion occur on a shared trace; plausible dependency failure.",
                           list(dict.fromkeys(timeout+pool)),
                           "Temporal association is not proof of causation.")
        return Finding("Demo rules could not establish a cause.",[e.id for e in evidence],
                       "No actual LLM inference was performed.")
