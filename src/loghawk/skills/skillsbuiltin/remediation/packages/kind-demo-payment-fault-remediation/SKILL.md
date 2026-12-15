---
name: kind-demo-payment-fault-remediation
description: >
  Plan a guarded change to disable the Kind demo payment fault,
  preserve its previous state, and propose an explicit rollback.
metadata:
  version: "1.0"
---

# Kind demo payment fault remediation

## Scope and evidence

This skill supports planning only. It grants no execution permission.

The supported lab target is context kind-loghawk, namespace loghawk-demo,
deployment payment-service, container app, with ownership label
app.kubernetes.io/part-of=loghawk-incident-demo.

Confirm the target from evidence. Do not apply this remedy to other workloads.

A historical RCA is not proof that the injected fault remains active.
Cite primary configuration and application observations. Treat AI conclusions
as interpretations requiring supporting evidence.

Inspect these exact settings when current evidence is missing:
- DEMO_PERSISTENT_FAULT_MODE
- DEMO_PERSISTENT_FAULT_UNTIL_UTC
- DEMO_PERSISTENT_FAULT_SCENARIO

The planner cannot collect live evidence. Record required collection as a
precondition or missing evidence; never claim it already occurred.

## Discover and inspect contracts

Use list_tasks with task_kind=remediation to find:
kind-demo-disable-payment-fault.

Use list_tasks with task_kind=rollback to find:
kind-demo-restore-payment-fault.

Inspect each returned task_ref before using it. Use the registered version,
argument schema and policy. Never invent a task_ref or assume availability.

## Build the proposed action

Disabling the persistent fault changes MODE from error to normal and rolls
out the deployment. Restarting with the same active fault does not remove it.

Preserve the original expiry and scenario. Do not extend the fault deadline,
change images, scale workloads or modify unrelated environment variables.

Required task arguments must come from evidenced current state:
- expected_deployment_uid
- expected_image
- expected_fault_until_utc
- expected_fault_scenario

Require the original expiry to remain in the future and configuration to
match the inspected target. An expired fault does not justify restoring it.

Missing values must remain absent and be listed in unresolved_inputs.
Do not invent values, placeholder strings or runtime expression bindings.

The task defaults to dry_run=true. A dry run previews the change; it does
not remediate. A proposed real action must explicitly use dry_run=false
and remains subject to human review and execution approval.

Record the UID, image, original MODE, expiry and scenario in
required_previous_state. Preserve exact original literals.

## Rollback and uncertain outcomes

Propose kind-demo-restore-payment-fault using the captured previous state.
Explain that rollback deliberately reintroduces the lab failure until the
original expiry. It must not activate an expired fault or extend its duration.

Retain the task's captured previous state and paired task arguments.
Their dry_run=true default is a preview, not an executed rollback.

A rollout timeout or uncertain patch response does not prove that no change
occurred. Require inspection of the receipt and current deployment before
another action. Do not propose blind retries or automatic rollback.

## Verification and conclusion

A successful patch or rollout is not proof of application recovery.
Propose kind-demo-application-recovery after inspecting its collector contract.
Use the recovery-verification skill when selected.

Separate historical propagation, current fault configuration, current request
outcomes and the underlying cause. If evidence is insufficient, produce a
conditional plan with explicit missing evidence.
