---
name: kubernetes-troubleshooting
description: >
  Investigate Kubernetes pod state and deployment configuration using
  eligible read-only collectors. Separate infrastructure observations
  from application outcomes and historical incident evidence.
metadata:
  version: "1.1"
---

# Kubernetes troubleshooting

1. Establish the namespace and affected workloads from the request or
   saved evidence. Do not silently assume the default namespace.
   Do not infer deployment identity by removing a generated pod suffix.

2. Use server-resolved collector IDs, versions and argument schemas.
   Request pod status when it can resolve a specific infrastructure gap.
   A bounded pod list may omit other pods.

3. Interpret phase, readiness and restart counts separately:
   - Running does not establish readiness or application success.
   - Ready does not establish successful business requests.
   - A restart count does not establish when or why restarts occurred.
   - A reported node name does not establish node health.

4. Inspect deployment configuration when supported by a concrete
   deployment/configuration hypothesis. Use the exact namespace and
   implicated deployment established by the request or evidence, rather
   than selecting only the first affected service.
   Use a supplied eligible contract directly; discover it only if missing.
   Supply environment_names=[] only when variable values are not needed.
   This requests no explicit variable values; it does not enumerate them.
   Request relevant names from evidence, applicable skill documentation
   or the user. Do not substitute guessed environments such as prod for
   documented variable names. If names are unknown, use relevant supplied
   documentation or a runbook search within budget, or report that gap.
   Do not resolve Secret or ConfigMap contents. not_explicitly_set does
   not exclude envFrom or image defaults; reference_only and truncated
   values do not establish the setting's complete runtime value.

5. Compare desired, reported, updated, ready and available replicas.
   Generation differences can indicate unreconciled configuration;
   they do not independently establish a root cause.
   Deployment environment declarations are not verified process values.

6. These collectors do not provide Kubernetes events, container
   termination reasons, resource usage, probe details or application
   logs. Report those gaps instead of inventing findings or claiming
   that CrashLoopBackOff, OOM or image-pull failures were verified.

7. Current configuration and pod state do not prove historical state.
   Preserve the UTC collection time. Keep historical raw-log findings
   separate from current infrastructure observations.

8. Pod readiness, replica availability and configuration do not establish
   ongoing application impact or recovery. Use qualifying application
   outcomes when available; otherwise report current impact as UNKNOWN.
   Do not invent Prometheus metrics.

9. Finish with supported findings, hypotheses, coverage limitations and
   useful next steps. Follow existing citation rules. Do not execute
   restarts, scaling, patches, rollbacks or remediation.

## Scoped example: LogHawk Kind demo persistent payment fault

Use this example only when the request/evidence establishes the LogHawk
Kind demo, namespace loghawk-demo and deployment payment-service as the
relevant target. These names and settings do not apply to other applications.
This is a configuration check within the existing investigation priority and
budgets, not a replacement for historical raw-log analysis or current outcomes.

The demo documents these settings:

- DEMO_PERSISTENT_FAULT_MODE: normal or error.
- DEMO_PERSISTENT_FAULT_UNTIL_UTC: fixed timezone-aware expiry.
- DEMO_PERSISTENT_FAULT_SCENARIO: configured scenario name.

Using the supplied deployment collector ID/version, request these arguments:

```json
{
  "namespace": "loghawk-demo",
  "deployment": "payment-service",
  "environment_names": [
    "DEMO_PERSISTENT_FAULT_MODE",
    "DEMO_PERSISTENT_FAULT_UNTIL_UTC",
    "DEMO_PERSISTENT_FAULT_SCENARIO"
  ]
}
```

Inspect the returned container name, image, UID, literal settings and observed_at:

1. Verify that the response describes the intended target. Cite that result.
2. Parse the complete expiry with its timezone and compare it with observed_at
   in UTC. A missing, referenced, truncated or timezone-free expiry is a gap.
3. Under the demo's documented behavior, persistent injection requires mode=error
   and the current time to be earlier than the deadline. A deadline at or before
   observed_at means this persistent fault's configured injection period expired,
   even if the mode declaration still says error. This does not exclude other
   failure mechanisms or verify the environment loaded by running processes.
4. A future deadline and mode=error support a configured fault hypothesis;
   they do not prove that application requests are currently failing.
5. Interpret recent application outcomes separately. Expiry does not establish
   recovery. A rate/increase window overlapping the expiry can include failures
   from before expiry; preserve that timing limitation instead of claiming a
   contradiction or silently treating the entire window as post-expiry traffic.
6. Configuration on order-service cannot establish payment-service's fault
   settings. Empty environment_names does not inspect the three settings above.
7. Report dated configuration findings, measured outcomes and remaining gaps
   separately. Do not extend the deadline, disable the fault or run remediation.
