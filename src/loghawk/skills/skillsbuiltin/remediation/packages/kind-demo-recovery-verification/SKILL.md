---
name: kind-demo-recovery-verification
description: >
  Plan verification of the Kind demo configuration, rollout and recent
  application requests without mistaking readiness for recovery.
metadata:
  version: "1.3"
---

# Kind demo recovery verification

## Respect optional component choices

Follow planning_options and the saved per-step rollback_requested and
verification_requested choices. These human choices override this skill's defaults.
If rollback is not requested, use rollback=null and rollback_unavailable_reason=null;
do not discover a rollback task or treat its absence as missing input.
If verification is not requested, use verification=[] and verification_wait_seconds=0;
do not discover or propose verification collectors, wait for measurements or claim recovery.
Apply the relevant sections below only for components that are requested.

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

## Submission checklist and validation recovery

A discovery result does not authorize a collector reference in a plan.
Call inspect_task on the exact returned task_ref for
kind-demo-application-recovery before including it in any verification check.
Reuse the inspected contract for multiple predicates instead of rediscovering
it. Check the remediation and rollback contracts were also inspected.

Use only the registered argument names. Missing deployment UID or
not_before_utc values remain absent and listed in unresolved_inputs.
Do not invent current state or a future successful remediation timestamp.

For a step with rollback requested, a rollback object requires rollback_unavailable_reason=null.
If the requested rollback is unavailable, use rollback=null and a nonempty explanation.
JSON null is different from the string "null" or an empty string.

When validation rejects a plan, inspect the retained proposal and exact error.
During an offered contract-inspection recovery turn, inspect missing contracts
using the available metadata tools; no verification collector runs.
Then return the complete corrected JSON when finalization is requested.
If inspection or required evidence remains unavailable, explain the gap and
avoid submitting the same uninspected reference again.


## One observation, multiple conditions

inspect_task exposes this collector's compact result_contract. Expand
service_roots with service_fields to obtain paths such as
services.payment_service.failure_fraction. Paths are relative to result.data.
demo_requests_total is a Prometheus metric name, not a returned scalar field.
Do not use demo_requests_total == 0 or application_recovery_verified == true.

Use a single VerificationCheck with predicate={"all":[...]} for related checks.
Every child is one path/operator/value comparison; groups cannot be nested and
contain at most 32 conditions. All children evaluate the same collector result.
Do not create one collector call per child condition.

Require collection_complete, window_after_change, deployment.fault_mode_disabled,
deployment.rollout_complete, all_service_measurements_available and
all_service_freshness_available to be true. For each of order_service,
payment_service and inventory_service, require positive estimated successful
requests, an explicitly reviewed maximum failure_fraction, and a maximum
sample_age_seconds. Fractions use 0–1; the UI displays percentages.

The optional reviewed Kind-demo UI preset is a five-minute window, at least
20 estimated successful requests per service, at most 5% failures per service,
and sample age at most 60 seconds. These are editable lab tolerances accounting
for deliberate background errors, not a universal production recovery policy.
Do not invent these criteria for a different workload without review.
