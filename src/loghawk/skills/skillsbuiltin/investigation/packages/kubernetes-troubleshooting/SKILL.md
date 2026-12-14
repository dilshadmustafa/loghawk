---
name: kubernetes-troubleshooting
description: >
  Investigate Kubernetes pod state and deployment configuration using
  eligible read-only collectors. Separate infrastructure observations
  from application outcomes and historical incident evidence.
metadata:
  version: "1.0"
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
   deployment name established by evidence.
   Supply environment_names=[] when no specific variables are needed.
   Request variable names only when supported by evidence or the user.
   Do not resolve Secret or ConfigMap contents.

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
