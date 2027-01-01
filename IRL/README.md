# IRL — Investigation and Reasoning Language

**Purpose:** Evidence-driven investigation as code, with explicit control flow and pluggable reasoning.

IRL is an interpreted, domain-specific language. It is not a general-purpose language, a replacement for LogHawk, or an autonomous remediation system. This standalone Python implementation is a starting point for designing a LogHawk integration.

## Run in under a minute

Requires Python **3.10 or newer**. No third-party package is needed for the offline examples.

Extract the ZIP, enter the directory containing this README and run:

```bash
python -m irl check examples/kubernetes_failure.irl
python -m irl run examples/kubernetes_failure.irl -o investigation.json
python -m unittest discover -s tests -v
```

On Windows, use PowerShell, Command Prompt or WSL. If your Python command is `py` or `python3`, substitute it. All five examples are offline; they use **fictional data** and deterministic demo rules, not a live cluster.

Optional editable install (requires setuptools installed or accessible):

```bash
python -m pip install -e .
irl check examples/payment_failure.irl
irl run examples/payment_failure.irl
```

## A complete program

```irl
investigation KubernetesFailure {
    objective "Identify the root cause of service failure"
    evidence {
        incidents
        stage_a
        stage_b
        stage_c
        raw_logs
    }
    prompt_set evidence_first
    skill kubernetes_troubleshooting
    skill prometheus_analysis

    discover affected_services
    discover incident_time_range

    hypothesis {
        resource_exhaustion
        application_failure
        network_failure
        dependency_failure
    }

    investigate until sufficient_evidence {
        collect relevant_evidence
        correlate evidence by {
            timestamp
            service
            trace_id
            request_id
        }
        evaluate hypotheses

        if evidence_missing {
            discover eligible_collectors
            collect additional_evidence
        }
        if evidence_conflicting {
            investigate contradiction
        }
    }

    conclude {
        root_cause
        supporting_evidence
        confidence
        alternative_explanations
        recommended_actions
    }
}
```

A JSON report includes original and derived evidence, SHA-256 payload hashes, provenance, scope, discovered services and time range, hypothesis statuses, cited findings, conclusion fields, iteration counts, missing evidence and an append-only *in-memory* audit list. The payload hash covers serialized payload bytes, not all metadata, and is not a digital signature or tamper-proof audit store.

## Files

| File | Responsibility |
|---|---|
| `irl/syntax.py` | Lexer, syntax tree, parser |
| `irl/model.py` | Evidence and provenance, hypothesis/finding records, execution policy, host protocols |
| `irl/runtime.py` | Validation, interpreter, collector gate, correlation, evidence resolution, loop, reports |
| `irl/demo.py` | Fictional evidence, mock collectors, rule-based reasoning |
| `irl/ollama.py` | Optional structured JSON reasoning through a configured Ollama endpoint |
| `irl/__main__.py` | Command line interface |
| `examples/kubernetes_failure.irl` | Full evidence-driven investigation loop |
| `examples/payment_failure.irl` | Scoped incident investigation and implicit bounded loop |
| `examples/correlation.irl` | Assignment, collector arguments, deterministic exact joins, reasoning and citation verification |
| `examples/hypothesis.irl` | Explicit hypothesis declaration with cited support and contradiction |
| `examples/report_review.irl` | Fictional structured report review with human review flag |
| `tests/test_irl.py` | Regression and safety behavior tests |
| `sample-investigation.json` | Generated example report |

## Try IRL with the local Qwen model

First confirm that Ollama is running and identify the exact installed model name via `ollama list`. Use the exact name from that output:

```bash
python -m irl run examples/kubernetes_failure.irl --ollama-model qwen3:4b --ollama-url http://localhost:11434 -o qwen-investigation.json
```

Replace `qwen3:4b` with your actual installed model tag. This mode sends the **fictional sample** evidence and instructions to the configured endpoint, not live LogHawk evidence. If a non-local endpoint is used, evidence is transmitted to that host; use only authorized endpoints and approved/redacted data. The adapter uses an Ollama chat request with structured JSON output, no tools, and checks model-produced citations. The runtime invokes collectors, not the model. The included unit tests exercise the interface using mocked responses; a real Ollama model/endpoint was **not** available for end-to-end testing. Compatibility, quality and performance depend on the model and Ollama version.

## Language reference

Statements are separated by newline or semicolon. The main `investigation NAME { ... }` wrapper is optional for small snippets. Strings use double quotes with JSON escaping. Comments begin with `#` or `//`. Collector arguments are named literal values: strings, nonnegative integers/floats, booleans or null. Blocks are enclosed in braces. The interpreter validates the complete statement structure before running any collectors.

| Construct | Behavior |
|---|---|
| `objective "text"` | Record investigation objective |
| `scope { service "payment-service"; time_range "10:00" to "11:00" }` | Record scope, pass to host adapter on collection |
| `evidence { incidents; raw_logs }` | Attach named source data via the host backend |
| `evidence documents type PDF` | Attach host-provided content labelled PDF; the label is not an extraction/validation engine |
| `prompt_set evidence_first` | Load host-managed reasoning instructions |
| `skill kubernetes_troubleshooting` | Load host-managed skill text |
| `discover affected_services` | Scan source rows for service names |
| `discover incident_time_range` | Scan and lexically sort timestamp strings; use normalized ISO-8601 timestamps in adapters |
| `discover eligible_collectors` | List enabled, approved, non-manual collectors |
| `collect application_logs(service = "payment-service")` | Request collector under policy |
| `logs = collect application_logs` | Assign evidence references to a variable |
| `evidence E1 = collect prometheus_metrics` | Typed evidence declaration shorthand |
| `collect relevant_evidence` | Prototype: attempt scoped eligible auto-approved collectors exposed by adapter |
| `collect additional_evidence` | Same selector, without repeating identical calls; does not invent new arguments |
| `correlate evidence by timestamp, trace_id` | Separate exact grouping by each key, with row references |
| `correlate by trace_id, timestamp` | Same operation, implicit source evidence |
| `related = correlate logs with inventory_logs by trace_id` | Exact two-source composite-key join; provenance in derived evidence |
| `filtered = filter logs where service = "payment-service"` | Simple equality filter with original row references |
| `hypothesis { dependency_failure; resource_exhaustion }` | Declare candidate hypotheses |
| `hypothesis H1 { claim "text"; support E1; contradict E2; status INCONCLUSIVE }` | Declare a hypothesis and cited observations; asserted support is not proof |
| `hypothesize root_causes` | Ask reasoning adapter to propose candidates |
| `evaluate hypotheses` | Evaluate candidates; validate evidence references |
| `reason { evidence: logs; question: "Why?" }` | Ask reasoner a scoped question |
| `finding = reason { evidence: related; question: "Why?" }` | Save a finding; give model derived evidence plus source parents |
| `verify finding.evidence_references` | Reject missing, invalid or out-of-scope references (not semantic verification) |
| `investigate until sufficient_evidence { ... }` | Repeat explicit body within limits, stop on sufficiency, no progress, or iteration cap |
| `investigate until sufficient_evidence limit 5 iterations` | Shorthand collect additional evidence then evaluate hypotheses |
| `if evidence_missing { ... }` | Branch on unresolved required/missing/denied source requests |
| `if evidence_conflicting { ... }` | Branch when a hypothesis has both support and contradiction |
| `investigate contradiction` | Scoped reasoning about conflicting evidence |
| `conclude with citations` | Produce a standard conclusion |
| `conclude { root_cause; supporting_evidence; confidence; uncertainties }` | Produce selected fields |
| `extract laboratory_results` | Demonstration reasoning operation; not a real PDF extraction pipeline |
| `compare results with reference_ranges` | Demonstration comparison of fictional structured values |
| `correlate historical_reports` | Group structured rows by test name |
| `identify abnormalities` | Demonstration flagging outside supplied ranges |
| `identify missing_information` | Demonstration review of missing metadata |
| `require human_review` | Mark report review required; not an implemented approval workflow |

The implementation supports these named constructs, not arbitrary natural language statements. `root_cause` is a list of **candidate supported explanations**, not a proven causal fact. `confidence` is qualitative, never a fabricated percentage. A supported candidate must cite actual supplied evidence. If required evidence is missing, evidence conflicts or no candidate is supported, the conclusion is inconclusive. Hypotheses may also be proposed, contradicted or inconclusive. Citation integrity does not establish whether the interpretation is correct.

### Example: exact trace join

```irl
investigation LogCorrelation {
    evidence inventory_logs
    logs = collect application_logs(service = "payment-service")
    related_logs = correlate logs
        with inventory_logs
        by trace_id
    finding = reason {
        evidence: related_logs
        question: "Why did the payment request fail?"
    }
    verify finding.evidence_references
    conclude { observations; supporting_evidence; uncertainties }
}
```

For explicit two-source joins, all listed keys must match exactly; null/missing keys do not match. For `correlate evidence by a,b`, each key is grouped separately. Joins and filters preserve source evidence IDs and row indices. There is no fuzzy timestamp matching, causal discovery algorithm, distributed execution, or large-scale Spark integration in v0.1.

## Architecture and recommended LogHawk integration

```text
IRL file -> lexer/parser -> validated syntax tree -> interpreter
                                                     |
                          +--------------------------+--------------------+
                          |                          |                    |
                    Evidence ops              Policy/collector gate    Reasoner
                    exact correlation         host-approved execution   structured output
                    hashes / lineage          audit / budgets           Ollama or other
                          |                          |
                          +------- backend adapter --+
                                          |
                            LogHawk APIs / services / LHRunner
```

This is a suggested integration contract inferred from earlier LogHawk design discussions, not a source-level integration. Existing LogHawk policy controls and evidence storage should remain authoritative. IRL must not directly run arbitrary scripts or bypass LogHawk's API, LHRunner or approvals.

### Python embedding API

```python
from irl import Runtime
from irl.demo import DemoBackend, DemoReasoner

program = """
investigation Example {
    evidence raw_logs
    collect prometheus_metrics
    hypothesize root_causes
    evaluate hypotheses
    conclude with citations
}
"""
report = Runtime(DemoBackend(), DemoReasoner()).run(program)
```

Implement an adapter with these methods (see `irl/model.py`):

-   `initial_evidence(name)`: resolve authorized evidence within the active investigation, returning normalized JSON-compatible rows or metadata.
-   `collectors()`: return a list of approved, enabled, scope-eligible Collector descriptors, **not executable shell commands**.
-   `collect(name, args, scope)`: delegate to authorized LogHawk collector execution. Return data only after the actual execution succeeds. Enforce the current policy, arguments, authorization and redaction independently inside LogHawk.
-   `skill(name)`: load a versioned custom skill.
-   `prompt_set(name)` (optional): load versioned configured prompt text.

Implement the Reasoner protocol to map reasoning primitives to your configured model backend and prompt templates. A reasoner never receives the collector backend; it returns hypotheses or findings as structured records.

| LogHawk component | IRL role |
|---|---|
| Investigation detail and linked incident evidence | Host evidence adapter |
| Prompt sets | `prompt_set` |
| Custom skills | `skill` |
| Approved collectors and LHRunner | `collect` behind existing controls |
| Evidence-driven investigation loop | Bounded, programmable IRL loop |
| Existing model configuration | Reasoner adapter (Ollama or existing LogHawk LLM abstraction) |
| Existing audit and persistence | Durable implementation of IRL report/evidence/audit storage |
| Tasks/remediation/rollback | Deliberately excluded from v0.1; add separately only via controlled approval workflow |

Do not let an IRL program change collector policy, run arbitrary Python/shell, alter system prompt trust levels, grant approvals, or commit remediation. An externally provided host callback can approve AI-assisted collection; the demo CLI flag is demonstration-specific. Manual collectors cannot be invoked by IRL. A production integration should use a host approval token bound to execution arguments, actor, incident and expiration, not a Boolean approval shortcut.

## Boundaries and roadmap

-   Offline demo reasoner is deliberately limited; it is not a real RCA engine.
-   Evidence hashing and citations protect format and provenance, not factual validity or model reasoning quality.
-   Current parser checks syntax/statement structure, not a complete static type system. Unresolved names and host failures can arise at runtime; collection and reasoning failures do not constitute proof.
-   All runtime state is in memory. No persistence, retries, replay, concurrency, cancellation protocol, transactional execution, authentication, encryption, redaction, row-level permissions or durable audit is included.
-   Collection budgets count attempts (including denied/failed). Calls with identical name, arguments and scope are deduplicated. Loops are bounded (default 5, at most 50 per loop and a global statement budget); the demo is for small datasets.
-   Scope is passed through, not independently enforced on every returned evidence row. Host enforces tenant, role, time range, service, data size and sensitive-field redaction. Demo fixtures are fictional and preselected, not live or fully filtered by scope.
-   Human review flag records intent; it does not gate a workflow. Healthcare example handles structured invented input only, does not parse PDFs, and is not diagnosis.
-   Runtime sufficiency is a simple heuristic. Product-grade use calls for objective-specific stopping criteria, evidence conflict resolution, and verified hypothesis support.
-   No generic SQL, DSL plugins, orchestration, or arbitrary tasks are embedded. Future work: typed/validated collector args, evidence selectors and queries, per-domain inference, Temporal persistence, LogHawk integration, and benchmarking against the existing loop using identical evidence and models.
