---
name: kind-demo-recovery-verification
description: >
  Plan verification of the Kind demo configuration, rollout and recent
  application requests without mistaking readiness for recovery.
metadata:
  version: "1.0"
---

# Kind demo recovery verification

## Discover the collector

Use list_verification_collectors to find kind-demo-application-recovery.
Inspect its returned task_ref and registered argument schema.

This read-only collector targets the Kind demo and returns measurements.
It does not decide or approve application recovery.

Supply expected_deployment_uid from evidenced current state.
For post-change verification, supply not_before_utc from the successful real
remediation's completed_at. Until that value exists, leave it unresolved.
Do not invent a future timestamp or runtime expression binding.

## Select the observation window

window_seconds defaults to 300. Require the entire verification window to
follow the completed change: window_after_change must be true.

The collector returns immediately. It does not wait for a complete window.
If the window overlaps the change, propose a later check rather than claiming
post-change verification or repeatedly calling the model.

A post-change window and a recent sample do not prove continuous scrape
coverage. Retain warnings and coverage limitations.

## Read the measurements correctly

Check configuration, rollout and application outcomes separately:
- deployment.fault_mode_disabled: MODE is explicitly normal.
- deployment.rollout_complete: the deployment reports completed rollout.
- deployment.fault_expired: expiry is distinct from explicit disabling.
- all_service_measurements_available: expected request measurements exist.
- all_service_freshness_available: sample timestamps are available.

Service objects are:
services.order_service
services.payment_service
services.inventory_service

For each service inspect:
- measurements_available
- estimated_successful_requests
- estimated_failed_requests
- estimated_total_requests
- failure_fraction
- sample_age_seconds
- freshness_available

Request values are increase estimates over the stated window.
failure_fraction is a fraction from 0 to 1, not a percentage.
Missing measurements are not zero. Zero traffic cannot establish recovery.

Positive failed-request measurements establish observed failures within their
scope and window. The demo can produce background failures during normal
operation, so neither universal zero errors nor an arbitrary error threshold
is an automatic recovery requirement.

Require explicit reviewed criteria for successful traffic, acceptable failures
and sample freshness. If criteria are unavailable, mark them unresolved.

Readiness, scrape success and disabled configuration alone do not establish
successful application requests. Current failures do not prove uninterrupted
continuity with the historical incident.

## Express reviewable verification checks

Use the existing VerificationCheck structure and registered collector contract.
Each check has one predicate. Use supported operators:
eq, ne, gt, gte, lt, lte, nonempty, is_true, is_false.

Example boolean predicate:
{"path":"window_after_change","operator":"is_true"}

Boolean operators take no comparison value.
Use named dotted field paths; do not invent array indexing or expressions.

Keep checks within the plan schema's limits. Describe any criteria that cannot
be expressed as unresolved requirements; never silently omit them.

application_recovery_verified is deliberately false in collector output.
Do not require that field to become true. The reviewed verification criteria
must evaluate the configuration, rollout, traffic and freshness measurements.

Report observation time, window, per-service outcomes and limitations.
Do not claim verification was executed while only proposing the plan.
