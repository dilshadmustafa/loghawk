"""Interpreter for IRL statements. All effects run through host adapters."""
from __future__ import annotations
from dataclasses import asdict, replace
from collections import defaultdict
from copy import deepcopy
from .syntax import Node, parse, flatten, arguments, csv_words, unquote, IRLError, ParseError
from .model import (Evidence, Hypothesis, Finding, Status, Policy, Backend, Reasoner,
                    Collector, canonical, utcnow)

SPECIAL_COLLECT = {"relevant_evidence", "additional_evidence"}
CONCLUSION_FIELDS = {"root_cause", "supporting_evidence", "confidence",
    "alternative_explanations", "recommended_actions", "observations",
    "uncertainties", "questions_for_physician"}

def error(node, message):
    raise ParseError(f"line {node.line}: {message}")

def unpack(n):
    w = list(n.words)
    target = None
    if len(w) > 2 and w[1] == "=":
        target, w = w[0], w[2:]
    elif len(w) > 3 and w[0] in ("evidence", "finding") and w[2] == "=":
        target, w = w[1], w[3:]
    return target, w

def sections(n):
    out = {}
    for child in n.body or ():
        w = list(child.words)
        key = w.pop(0)
        if w and w[0] == ":":
            w.pop(0)
        if child.body is not None or not w or key in out:
            error(child, "expected a unique field followed by a value")
        out[key] = w
    return out

def correlation(n, words):
    if "by" not in words:
        error(n, "correlate requires by and one or more fields")
    i = words.index("by")
    lhs, rhs = words[1:i] or ["evidence"], words[i+1:]
    if len(lhs) not in (1, 3) or len(lhs) == 3 and lhs[1] != "with":
        error(n, "use correlate SOURCE [with SOURCE] by FIELD[, FIELD]")
    keys = csv_words(rhs) + flatten(n)
    if not keys:
        error(n, "correlation requires at least one field")
    return lhs, keys

def limit_of(n, w, default=5):
    if w[:3] != ["investigate","until","sufficient_evidence"]:
        error(n, "expected investigate until sufficient_evidence")
    if len(w) == 3:
        return default
    if len(w) != 6 or w[3] != "limit" or not w[4].isdigit() or w[5] != "iterations":
        error(n, "expected limit N iterations")
    count = int(w[4])
    if not 1 <= count <= 50:
        error(n, "loop limit must be 1..50")
    return count

def validate(n):
    """Validate complete AST before invoking a backend."""
    t, w = unpack(n)
    k = w[0]
    if t and (t == "evidence" or t.startswith("E") and t[1:].isdigit() and len(t)>4):
        error(n, "reserved assignment name")
    if t and k not in {"collect","correlate","reason","filter"}:
        error(n, "only collect, correlate, filter and reason return assignable values")
    if k == "objective":
        if len(w) != 2 or not w[1].startswith('"') or n.body is not None:
            error(n, "objective requires a quoted string")
    elif k == "scope":
        f = sections(n)
        if not f or set(f)-{"service","time_range","incident"} or n.body is None:
            error(n, "scope accepts service, time_range, incident")
        for key, value in f.items():
            if key == "time_range":
                if len(value) != 3 or value[1] != "to" or not all(value[i].startswith('"') for i in (0,2)):
                    error(n, 'time_range requires "start" to "end"')
            elif len(value) != 1:
                error(n, f"{key} expects one value")
    elif k == "evidence":
        if n.body is not None and len(w) == 1:
            if not flatten(n):
                error(n, "evidence list cannot be empty")
        elif n.body is not None or len(w) not in (2,4) or (len(w)==4 and w[2]!="type"):
            error(n, "use evidence NAME [type KIND] or evidence { NAME ... }")
    elif k in ("skill","prompt_set"):
        if len(w)!=2 or n.body is not None:
            error(n, f"{k} requires a name")
    elif k == "discover":
        if w[1:] not in (["affected_services"],["incident_time_range"],["eligible_collectors"]) or n.body is not None:
            error(n, "unknown discover operation")
    elif k == "collect":
        if n.body is not None:
            error(n,"collect cannot have a block")
        arguments(w[1:], n.line)
    elif k == "correlate":
        correlation(n,w)
    elif k == "filter":
        if len(w)!=6 or w[2]!="where" or w[4]!="=" or n.body is not None:
            error(n,'use filter SOURCE where FIELD = VALUE')
    elif k == "hypothesis":
        if n.body is None or len(w)>2:
            error(n,"expected hypothesis [NAME] { ... }")
        if len(w)==1:
            if not flatten(n): error(n,"empty hypothesis list")
        else:
            f=sections(n)
            if "claim" not in f or len(f["claim"])!=1 or not f["claim"][0].startswith('"') or set(f)-{"claim","support","contradict","status"}:
                error(n,"hypothesis requires claim; optional support, contradict, status")
            if "status" in f and (len(f["status"])!=1 or f["status"][0] not in Status._value2member_map_):
                error(n,"invalid hypothesis status")
    elif k == "hypothesize":
        if w[1:] != ["root_causes"] or n.body is not None:
            error(n,"use hypothesize root_causes")
    elif k == "evaluate":
        if w[1:] != ["hypotheses"] or n.body is not None: error(n,"use evaluate hypotheses")
    elif k == "reason":
        f=sections(n)
        if len(w)!=1 or n.body is None or set(f)!={"evidence","question"} or len(f["question"])!=1 or not f["question"][0].startswith('"'):
            error(n,'reason { evidence: SOURCE; question: "..." }')
    elif k == "verify":
        if len(w)!=2 or not w[1].endswith(".evidence_references") or n.body is not None:
            error(n,"use verify FINDING.evidence_references")
    elif k == "investigate":
        limit_of(n,w)
        for ch in n.body or (): validate(ch)
    elif k == "if":
        if len(w)!=2 or w[1] not in ("evidence_missing","evidence_conflicting") or n.body is None:
            error(n,"expected if evidence_missing/evidence_conflicting { ... }")
        for ch in n.body: validate(ch)
    elif k == "conclude":
        if n.body is None:
            if w[1:]!=["with","citations"]: error(n,"use conclude with citations or conclusion block")
        elif len(w)!=1 or not flatten(n) or set(flatten(n))-CONCLUSION_FIELDS:
            error(n,"unknown conclusion field")
    elif k in ("extract","compare","identify"):
        valid = {"extract":[["laboratory_results"]],
            "compare":[["results","with","reference_ranges"]],
            "identify":[["abnormalities"],["missing_information"]]}
        if w[1:] not in valid[k] or n.body is not None: error(n,f"unsupported {k} operation")
    elif k=="require":
        if w[1:]!=["human_review"] or n.body is not None: error(n,"use require human_review")
    else:
        error(n,f"unknown statement {k}")

# A special no-argument reasoning operation inside an investigation loop.
# Validate it separately from the bounded-loop form.
_validate_base = validate
def validate(n):
    target, w = unpack(n)
    if w == ["investigate", "contradiction"]:
        if target: error(n,"cannot assign contradiction investigation")
        if n.body is not None: error(n,"unexpected block")
        return
    if w == ["correlate", "historical_reports"] and n.body is None:
        return
    _validate_base(n)

class Runtime:
    def __init__(self, backend: Backend, reasoner: Reasoner, *, max_iterations=5,
                 max_collections=30, max_steps=1000, approve=None):
        if not 1<=max_iterations<=50 or max_collections<0 or max_steps<1:
            raise ValueError("invalid execution budget")
        self.backend=backend
        self.reasoner=reasoner
        self.max_iterations=max_iterations
        self.max_collections=max_collections
        self.max_steps=max_steps
        # Host-controlled callback. IRL cannot grant approval itself.
        self.approve=approve or (lambda collector, args, scope: False)
        self.evidence={}
        self.aliases={}
        self.skills={}
        self.hypotheses={}
        self.findings={}
        self.scope={}
        self.objective=""
        self.audit=[]
        self.missing=set()
        self.attempted=set()
        self.collection_count=0
        self.steps=0
        self.review_required=False
        self.conclusions=[]
        self.iterations=[]
        self.discovery={}
        self.counter=0
        self.ran=False

    def log(self, event, **details):
        aid=f"A{len(self.audit)+1:04}"
        self.audit.append({"id":aid,"time":utcnow(),"event":event,**details})
        return aid

    def add(self, name, value, source=None, kind="JSON", audit_id=None, parents=()):
        self.counter+=1
        eid=f"E{self.counter:04}"
        e=Evidence.make(eid,source or name,value,kind,self.scope.get("incident"),audit_id,parents)
        self.evidence[eid]=e
        self.aliases.setdefault(name,[]).append(eid)
        self.missing.discard(name)
        return eid

    def attach(self,name,kind=None):
        if name in self.aliases: return
        try:
            data=self.backend.initial_evidence(name)
        except KeyError:
            self.missing.add(name)
            self.log("evidence_missing",source=name)
            return
        if data is None:
            self.missing.add(name); self.log("evidence_missing",source=name); return
        aid=self.log("evidence_attached",source=name)
        self.add(name,data,kind=kind or "JSON",audit_id=aid)

    def resolve(self,name):
        if name=="evidence":
            return [eid for eid,e in self.evidence.items() if e.kind!="DERIVED"]
        if name in self.evidence:
            return [name]
        if name in self.aliases:
            return self.aliases[name][:]
        if name in self.findings:
            return self.findings[name].evidence_references[:]
        raise IRLError(f"unknown evidence or finding {name!r}")

    def sources(self,names):
        return list(dict.fromkeys(e for name in names for e in self.resolve(name)))

    def records(self,refs):
        return [self.evidence[x] for x in refs]

    def derived(self,name,finding):
        self.findings[name]=finding
        parents=self.citations(finding.evidence_references)
        aid=self.log("derived_evidence",operation=finding.claim,parents=parents)
        eid=self.add(name,{"rows":finding.data},kind="DERIVED",audit_id=aid,parents=parents)
        self.aliases[name]=[eid]+parents

    def citations(self,refs,allowed=None):
        if not isinstance(refs,list) or any(not isinstance(r,str) for r in refs):
            raise IRLError("reasoning output citation list must contain evidence IDs")
        valid=set(self.evidence) if allowed is None else set(allowed)
        for ref in refs:
            if ref not in valid or not self.evidence[ref].verify():
                raise IRLError(f"invalid or out-of-scope evidence citation: {ref!r}")
        return list(dict.fromkeys(refs))

    def eligible(self):
        return [c for c in self.backend.collectors()
            if c.enabled and c.approved and c.policy != Policy.MANUAL]

    def collect_one(self,name,args):
        # Budget counts attempts, including denied and failed calls.
        key=(name,canonical(args),canonical(self.scope))
        if key in self.attempted:
            self.log("collection_deduplicated",collector=name)
            return []
        if self.collection_count>=self.max_collections:
            self.log("collection_budget_reached",collector=name)
            self.missing.add(name)
            return []
        self.attempted.add(key)
        self.collection_count+=1
        c=next((x for x in self.backend.collectors() if x.name==name),None)
        allowed = c is not None and c.enabled and c.approved and c.policy in (Policy.AI_ASSISTED,Policy.AUTO_APPROVED)
        if allowed and c.policy==Policy.AI_ASSISTED:
            allowed=bool(self.approve(c,deepcopy(args),deepcopy(self.scope)))
        if not allowed:
            self.log("collection_denied",collector=name,reason="missing, disabled, unapproved, manual, or approval absent")
            self.missing.add(name)
            return []
        try:
            result=self.backend.collect(name,deepcopy(args),deepcopy(self.scope))
            if result is None: raise ValueError("collector returned no evidence")
            canonical(result)
        except Exception as ex:
            self.log("collection_failed",collector=name,error=type(ex).__name__)
            self.missing.add(name)
            return []
        aid=self.log("collection_succeeded",collector=name,policy=str(c.policy.value))
        return [self.add(name,result,audit_id=aid)]

    def collect(self,name,args):
        if name not in SPECIAL_COLLECT:
            return self.collect_one(name,args)
        # Conservative default: all eligible AUTO collectors in the demo.
        # Host adapter should expose only scope-relevant collectors.
        available=[c for c in self.eligible() if c.policy==Policy.AUTO_APPROVED]
        refs=[]
        for c in available:
            refs.extend(self.collect_one(c.name,args))
        if not available:
            self.log("no_eligible_collectors",selector=name)
        return refs

    def rows(self, refs):
        for eid in refs:
            payload=self.evidence[eid].payload
            if isinstance(payload,dict):
                payload=payload.get("rows",[payload])
            if isinstance(payload,list):
                for index,row in enumerate(payload):
                    if isinstance(row,dict):
                        yield {"evidence_id":eid,"row_index":index,"row":row}

    def correlate(self,left,right,keys):
        """Single source: separate indexes by key. Explicit WITH: composite exact join."""
        a=self.sources([left])
        b=self.sources([right]) if right else []
        result=[]
        if right:
            index=defaultdict(list)
            for item in self.rows(b):
                row=item["row"]
                if all(row.get(k) is not None for k in keys):
                    index[tuple(canonical(row[k]) for k in keys)].append(item)
            for item in self.rows(a):
                row=item["row"]
                if all(row.get(k) is not None for k in keys):
                    found=index.get(tuple(canonical(row[k]) for k in keys),[])
                    if found:
                        result.append({"keys":{k:row[k] for k in keys},"left":item,"right":found})
        else:
            for key in keys:
                index=defaultdict(list)
                for item in self.rows(a):
                    v=item["row"].get(key)
                    if v is not None:
                        index[canonical(v)].append(item)
                for group in index.values():
                    if len({i["evidence_id"] for i in group})>1 or len(group)>1:
                        result.append({"key":key,"value":group[0]["row"][key],"matches":group})
        matched=[]
        for group in result:
            items=[group["left"]]+group["right"] if right else group["matches"]
            matched.extend(item["evidence_id"] for item in items)
        return Finding(f"Exact correlation by {', '.join(keys)}",list(dict.fromkeys(matched)),
            "Correlation does not establish causality.",result)

    def condition(self):
        conflict=any(h.supporting and h.contradicting for h in self.hypotheses.values())
        sufficient=any(h.status==Status.SUPPORTED and h.supporting and not h.contradicting
                       for h in self.hypotheses.values()) and not conflict and not self.missing
        return sufficient, conflict

    def evaluate(self):
        refs=self.resolve("evidence")
        evidence=self.records(refs)
        for name,h in list(self.hypotheses.items()):
            if not evidence:
                self.hypotheses[name]=replace(h,status=Status.INCONCLUSIVE,explanation="No evidence")
                continue
            out=self.reasoner.evaluate(deepcopy(h),evidence,dict(self.skills))
            if not isinstance(out,Hypothesis) or out.name != name or out.claim != h.claim:
                raise IRLError("reasoner changed hypothesis identity")
            support=self.citations(h.supporting+self.citations(out.supporting,refs),refs)
            contradict=self.citations(h.contradicting+self.citations(out.contradicting,refs),refs)
            status=Status(out.status)
            if (status==Status.SUPPORTED and not support) or (status==Status.CONTRADICTED and not contradict):
                status=Status.INCONCLUSIVE
            if support and contradict or (status==Status.SUPPORTED and contradict):
                status=Status.INCONCLUSIVE
            self.hypotheses[name]=replace(out,status=status,supporting=support,contradicting=contradict)
            self.log("hypothesis_evaluated",name=name,status=status.value,support=support,contradict=contradict)

    def reason(self,question,refs):
        if not refs:
            return Finding("No evidence available",[],"Insufficient evidence")
        output=self.reasoner.reason(question,self.records(refs),dict(self.skills))
        if not isinstance(output,Finding):
            raise IRLError("reasoner must return Finding")
        output.evidence_references=self.citations(output.evidence_references,refs)
        if not output.evidence_references:
            output.uncertainty=(output.uncertainty+" No cited evidence; unverified.").strip()
        return output

    def loop(self,n,w):
        count=min(limit_of(n,w,self.max_iterations),self.max_iterations)
        stop="iteration_limit"
        for i in range(count):
            before=(sum(e.kind!="DERIVED" for e in self.evidence.values()),len(self.attempted),canonical([asdict(h) for h in self.hypotheses.values()]))
            self.log("iteration_started",iteration=i+1)
            if n.body is None:
                self.step()
                self.collect("additional_evidence",{})
                self.evaluate()
            else:
                for ch in n.body: self.execute(ch)
            sufficient, conflict=self.condition()
            if sufficient:
                stop="sufficient_evidence"; break
            after=(sum(e.kind!="DERIVED" for e in self.evidence.values()),len(self.attempted),canonical([asdict(h) for h in self.hypotheses.values()]))
            if before==after:
                stop="no_progress"; break
        self.iterations.append({"iterations":i+1,"stop":stop})
        self.log("loop_stopped",reason=stop,iterations=i+1)

    def conclusion(self,fields):
        sufficient,conflict=self.condition()
        supported=[h for h in self.hypotheses.values() if h.status==Status.SUPPORTED]
        alternatives=[asdict(h) for h in self.hypotheses.values() if h not in supported]
        refs=list(dict.fromkeys(r for h in supported for r in h.supporting))
        observations=[asdict(f) for f in self.findings.values()]
        refs=list(dict.fromkeys(refs+[r for f in self.findings.values() for r in f.evidence_references]))
        all_fields={
            "root_cause":[h.claim for h in supported] if sufficient else "Inconclusive: no verified sufficient evidence",
            "supporting_evidence":self.citations(refs),
            "confidence":"qualitatively supported; not a calibrated probability" if sufficient else "inconclusive",
            "alternative_explanations":alternatives,
            "recommended_actions":"Human verification of findings before remediation; no tasks executed.",
            "observations":observations,
            "uncertainties":{"missing_evidence":sorted(self.missing),"conflicting_evidence":conflict,
                "unresolved_hypotheses":[h.name for h in self.hypotheses.values() if h.status in (Status.PROPOSED,Status.INCONCLUSIVE)]},
            "questions_for_physician":"Review source report, units, reference ranges and clinical context."
        }
        self.conclusions.append({field:all_fields[field] for field in fields})

    def step(self):
        self.steps+=1
        if self.steps>self.max_steps: raise IRLError("execution step budget exceeded")

    def execute(self,n):
        self.step()
        target,w=unpack(n)
        k=w[0]
        if k=="objective": self.objective=unquote(w[1])
        elif k=="scope":
            for key,value in sections(n).items():
                self.scope[key]=[unquote(value[0]),unquote(value[2])] if key=="time_range" else unquote(value[0])
        elif k=="evidence":
            for name in flatten(n) if n.body is not None else [w[1]]:
                self.attach(name,w[3] if len(w)==4 else None)
        elif k in ("skill","prompt_set"):
            key=w[1] if k=="skill" else "prompt_set:"+w[1]
            loader=self.backend.skill if k=="skill" else getattr(self.backend,"prompt_set",None)
            if loader is None: raise IRLError("backend has no prompt_set loader")
            self.skills[key]=loader(w[1])
            self.log(k+"_loaded",name=w[1])
        elif k=="discover":
            rows=list(self.rows(list(self.evidence)))
            if w[1]=="affected_services":
                self.discovery[w[1]]=sorted({r["row"]["service"] for r in rows if isinstance(r["row"].get("service"),str)})
            elif w[1]=="incident_time_range":
                stamps=sorted(r["row"]["timestamp"] for r in rows if isinstance(r["row"].get("timestamp"),str))
                self.discovery[w[1]]=[stamps[0],stamps[-1]] if stamps else None
            else: self.discovery[w[1]]=[c.name for c in self.eligible()]
            self.log("discovered",subject=w[1],result=self.discovery[w[1]])
        elif k=="collect":
            name,args=arguments(w[1:],n.line)
            refs=self.collect(name,args)
            if target: self.aliases[target]=refs
        elif k=="correlate":
            if w==["correlate","historical_reports"]:
                f=self.correlate("evidence",None,["test"])
            else:
                lhs,keys=correlation(n,w)
                f=self.correlate(lhs[0],lhs[2] if len(lhs)==3 else None,keys)
            self.derived(target or f"correlation_{len(self.findings)+1}",f)
        elif k=="filter":
            raw=unquote(w[5])
            refs=self.resolve(w[1])
            data=[r for r in self.rows(refs) if str(r["row"].get(w[3]))==raw]
            self.derived(target or f"filter_{len(self.findings)+1}",Finding(f"Filter {w[3]} = {raw}",
                list(dict.fromkeys(x["evidence_id"] for x in data)),data=data))
        elif k=="hypothesis":
            if len(w)==1:
                for name in flatten(n): self.hypotheses[name]=Hypothesis(name,name.replace("_"," "))
            else:
                f=sections(n)
                support=self.sources(csv_words(f.get("support",[])))
                contradict=self.sources(csv_words(f.get("contradict",[])))
                # Explicit claims are declarations, not model-verified conclusions.
                status=Status(f.get("status",["PROPOSED"])[0])
                if status in (Status.SUPPORTED,Status.CONTRADICTED): status=Status.PROPOSED
                self.hypotheses[w[1]]=Hypothesis(w[1],unquote(f["claim"][0]),
                    status,support,contradict)
        elif k=="hypothesize":
            for h in self.reasoner.propose(self.records(self.resolve("evidence")),self.objective,dict(self.skills)):
                if not isinstance(h,Hypothesis): raise IRLError("reasoner must propose Hypothesis objects")
                self.hypotheses.setdefault(h.name,Hypothesis(h.name,h.claim))
        elif k=="evaluate": self.evaluate()
        elif k=="reason":
            f=sections(n); refs=self.sources(csv_words(f["evidence"]))
            self.findings[target or f"finding_{len(self.findings)+1}"]=self.reason(unquote(f["question"][0]),refs)
        elif k=="verify":
            name=w[1].rsplit(".",1)[0]
            if name not in self.findings: raise IRLError(f"unknown finding {name}")
            if not self.findings[name].evidence_references: raise IRLError(f"finding {name} has no citations")
            self.citations(self.findings[name].evidence_references); self.log("citations_verified",finding=name)
        elif w==["investigate","contradiction"]:
            for h in self.hypotheses.values():
                if h.contradicting:
                    self.findings[f"contradiction_{h.name}"]=self.reason(
                        f"Explain conflicting evidence for {h.claim}",list(dict.fromkeys(h.supporting+h.contradicting)))
        elif k=="investigate": self.loop(n,w)
        elif k=="if":
            cond=bool(self.missing) if w[1]=="evidence_missing" else self.condition()[1]
            if cond:
                for ch in n.body: self.execute(ch)
        elif k=="conclude":
            self.conclusion(flatten(n) if n.body is not None else ["root_cause","supporting_evidence","confidence","alternative_explanations","uncertainties"])
        elif k in ("extract","compare","identify"):
            question=n.text
            self.findings[f"{k}_{len(self.findings)+1}"]=self.reason(question,list(self.evidence))
        elif k=="require":
            self.review_required=True
            self.log("human_review_required")
        else: raise IRLError(f"unsupported statement: {n.text}")

    def run(self,source):
        if self.ran: raise IRLError("create a fresh runtime for each investigation")
        program=parse(source)
        for n in program.body: validate(n)
        self.ran=True
        self.log("investigation_started",name=program.words[1])
        for n in program.body:
            try: self.execute(n)
            except IRLError as ex: raise IRLError(f"line {n.line}: {ex}") from ex
        self.log("investigation_finished",review_required=self.review_required)
        return {
            "investigation":program.words[1],"objective":self.objective,"scope":self.scope,
            "evidence":[e.export() for e in self.evidence.values()],"aliases":self.aliases,
            "skills":list(self.skills),"discoveries":self.discovery,"hypotheses":[asdict(h) for h in self.hypotheses.values()],
            "findings":{k:asdict(v) for k,v in self.findings.items()},
            "conclusions":self.conclusions,"iterations":self.iterations,
            "missing_evidence":sorted(self.missing),"human_review_required":self.review_required,
            "audit":self.audit,"collection_attempts":self.collection_count}
