"""Deterministic, explicitly scoped Kind payment fault operation.

This script is self-contained because the artifact runner copies it to a temporary
file. It changes one literal fault-mode value, never its original deadline.
The API registry owns authorization; a plan is not execution approval.
"""
from __future__ import annotations

from datetime import UTC, datetime
import json
import os
import sys
import time

ACTION = "disable"
CONTEXT = "kind-loghawk"
NAMESPACE = "loghawk-demo"
DEPLOYMENT = "payment-service"
CONTAINER = "app"
OWNER_LABEL = "app.kubernetes.io/part-of"
OWNER_VALUE = "loghawk-incident-demo"
MODE = "DEMO_PERSISTENT_FAULT_MODE"
UNTIL = "DEMO_PERSISTENT_FAULT_UNTIL_UTC"
SCENARIO = "DEMO_PERSISTENT_FAULT_SCENARIO"
SOURCE_MODE, TARGET_MODE = (("error", "normal") if ACTION == "disable" else ("normal", "error"))


def _now():
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _arguments(value):
    required = {"expected_deployment_uid", "expected_image",
                "expected_fault_until_utc", "expected_fault_scenario"}
    if not isinstance(value, dict) or set(value) - required - {"dry_run", "rollout_timeout_seconds"}:
        raise ValueError("Task arguments must be an object containing only declared fields.")
    limits = {"expected_deployment_uid": 100, "expected_image": 512,
              "expected_fault_until_utc": 40, "expected_fault_scenario": 100}
    for field in required:
        item = value.get(field)
        if not isinstance(item, str) or not 1 <= len(item) <= limits[field] or not item.strip():
            raise ValueError(field + " must be a nonempty bounded string from current/captured deployment evidence.")
    result = dict(value)
    result.setdefault("dry_run", True)
    result.setdefault("rollout_timeout_seconds", 30)
    if type(result["dry_run"]) is not bool:
        raise ValueError("dry_run must be a boolean.")
    timeout = result["rollout_timeout_seconds"]
    if type(timeout) is not int or not 1 <= timeout <= 30:
        raise ValueError("rollout_timeout_seconds must be an integer from 1 to 30.")
    return result


def _future_deadline(value):
    try:
        point = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise ValueError("The original fault expiry must be an RFC 3339 timestamp.") from exc
    if point.utcoffset() is None:
        raise ValueError("The original fault expiry needs an explicit timezone.")
    if point.astimezone(UTC) <= datetime.now(UTC):
        raise ValueError("The original fault deadline has expired; do not extend it or reactivate an expired incident.")


def _inspect(resource, arguments):
    metadata, spec = resource.metadata, resource.spec
    if metadata.name != DEPLOYMENT or metadata.namespace != NAMESPACE:
        raise ValueError("Deployment identity is outside the allowed demo scope.")
    if (metadata.labels or {}).get(OWNER_LABEL) != OWNER_VALUE:
        raise ValueError("Deployment is not labelled as owned by the LogHawk demo.")
    if metadata.uid != arguments["expected_deployment_uid"]:
        raise ValueError("Deployment UID changed; obtain fresh state before proceeding.")
    if not metadata.resource_version or type(metadata.generation) is not int:
        raise ValueError("Deployment concurrency metadata is unavailable.")
    if spec.paused or type(spec.replicas) is not int or spec.replicas < 1:
        raise ValueError("The deployment must be unpaused with at least one desired replica.")
    containers = spec.template.spec.containers or []
    matching = [(index, item) for index, item in enumerate(containers) if item.name == CONTAINER]
    if len(matching) != 1:
        raise ValueError("Exactly one app container must be present.")
    container_index, container = matching[0]
    if container.image != arguments["expected_image"]:
        raise ValueError("Deployment image changed; obtain fresh state before proceeding.")
    environment = container.env or []
    fault, indexes = {}, {}
    for name in (MODE, UNTIL, SCENARIO):
        entries = [(index, item) for index, item in enumerate(environment) if item.name == name]
        if len(entries) != 1 or entries[0][1].value_from is not None or not isinstance(entries[0][1].value, str):
            raise ValueError(name + " must have exactly one explicit literal value; references or missing entries are unsupported.")
        indexes[name], entry = entries[0]
        fault[name] = entry.value
    if fault[MODE] not in {SOURCE_MODE, TARGET_MODE}:
        raise ValueError("Fault mode is neither the expected source nor target mode.")
    if fault[UNTIL] != arguments["expected_fault_until_utc"]:
        raise ValueError("Original fault expiry changed; do not substitute or extend it.")
    if fault[SCENARIO] != arguments["expected_fault_scenario"]:
        raise ValueError("Fault scenario changed; obtain fresh state before proceeding.")
    _future_deadline(fault[UNTIL])
    snapshot = {"captured_at": _now(), "context": CONTEXT, "namespace": NAMESPACE,
                "deployment": DEPLOYMENT, "container": CONTAINER, "uid": metadata.uid,
                "resource_version": metadata.resource_version, "generation": metadata.generation,
                "image": container.image, "fault_settings": fault}
    mode_path = f"/spec/template/spec/containers/{container_index}/env/{indexes[MODE]}"
    return snapshot, mode_path


def _rollout(apps, arguments, generation, data):
    deadline = time.monotonic() + arguments["rollout_timeout_seconds"]
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Mode change is recorded but rollout was not confirmed within the bounded wait; inspect the deployment before retry or rollback.")
        current = apps.read_namespaced_deployment(
            name=DEPLOYMENT, namespace=NAMESPACE,
            _request_timeout=(min(2.0, remaining), min(4.0, remaining)))
        snapshot, _ = _inspect(current, arguments)
        data["current_state"] = snapshot
        if current.metadata.generation != generation or snapshot["fault_settings"][MODE] != TARGET_MODE:
            raise ValueError("Deployment changed during rollout; no further mutation was attempted.")
        status = current.status
        desired = current.spec.replicas
        if status and any(condition.type == "Progressing" and condition.status == "False"
                          and condition.reason == "ProgressDeadlineExceeded"
                          for condition in (status.conditions or [])):
            raise RuntimeError("Kubernetes reports ProgressDeadlineExceeded; inspect the applied mode and captured previous state.")
        if (status and (status.observed_generation or 0) >= generation
                and status.replicas == desired and status.updated_replicas == desired
                and status.ready_replicas == desired and status.available_replicas == desired
                and not status.unavailable_replicas):
            data["rollout_completed"] = True
            return
        time.sleep(min(1.0, max(0, deadline - time.monotonic())))


def operate(value, data):
    arguments = _arguments(value)
    data.update(dry_run=arguments["dry_run"], failure_stage="dependency_loading")
    from kubernetes import client, config as kube_config

    configuration = client.Configuration()
    kube_config.load_kube_config(
        config_file=os.environ.get("LH_TOOLS_KUBERNETES_KUBECONFIG", "").strip() or None,
        context=CONTEXT, client_configuration=configuration, persist_config=False)
    configuration.retries = 0
    with client.ApiClient(configuration) as api:
        data["failure_stage"] = "namespace_validation"
        namespace = client.CoreV1Api(api).read_namespace(name=NAMESPACE, _request_timeout=8)
        if (namespace.metadata.labels or {}).get(OWNER_LABEL) != OWNER_VALUE:
            raise ValueError("Namespace is not labelled as owned by the LogHawk demo.")
        apps = client.AppsV1Api(api)
        data["failure_stage"] = "deployment_validation"
        resource = apps.read_namespaced_deployment(name=DEPLOYMENT, namespace=NAMESPACE, _request_timeout=8)
        previous, mode_path = _inspect(resource, arguments)
        data["previous_state"] = previous
        data["current_state"] = previous
        data["planned_change"] = {"variable": MODE, "from": previous["fault_settings"][MODE], "to": TARGET_MODE}
        data["paired_task"] = ("kind-demo-restore-payment-fault" if ACTION == "disable"
                               else "kind-demo-disable-payment-fault")
        data["paired_task_arguments"] = {key: arguments[key] for key in (
            "expected_deployment_uid", "expected_image", "expected_fault_until_utc", "expected_fault_scenario")}
        data["paired_task_arguments"].update(dry_run=True, rollout_timeout_seconds=arguments["rollout_timeout_seconds"])
        if arguments["dry_run"]:
            data.pop("failure_stage", None)
            return "Dry-run only: validated deployment state and proposed fault-mode change; no patch was sent."
        if previous["fault_settings"][MODE] != TARGET_MODE:
            # Flush the exact selected before-state before sending a mutation.
            # The normal runner retains stderr, including on timeout or failure.
            print(json.dumps({"event": "before_fault_mode_change", "recorded_at": _now(),
                              "previous_state": previous, "planned_change": data["planned_change"],
                              "paired_task": data["paired_task"],
                              "paired_task_arguments": data["paired_task_arguments"]}), file=sys.stderr, flush=True)
            operations = [
                {"op": "test", "path": "/metadata/uid", "value": arguments["expected_deployment_uid"]},
                {"op": "test", "path": "/metadata/resourceVersion", "value": resource.metadata.resource_version},
                {"op": "test", "path": f"{mode_path}/value", "value": SOURCE_MODE},
                {"op": "replace", "path": f"{mode_path}/value", "value": TARGET_MODE},
            ]
            data.update(failure_stage="patch", patch_attempted=True, changed=None)
            try:
                resource = apps.patch_namespaced_deployment(
                    name=DEPLOYMENT, namespace=NAMESPACE, body=operations,
                    _content_type="application/json-patch+json", _request_timeout=8)
            except client.exceptions.ApiException as exc:
                if exc.status in {400, 401, 403, 404, 409, 415, 422}:
                    data["changed"] = False
                raise
            data["changed"] = True
            # A response failure before confirmation leaves changed=null, not a
            # false assertion that the cluster was untouched.
            current, _ = _inspect(resource, arguments)
            data["current_state"] = current
        data["failure_stage"] = "rollout"
        _rollout(apps, arguments, resource.metadata.generation, data)
    data.pop("failure_stage", None)
    return ("Fault mode changed and deployment rollout confirmed; application recovery requires separate verification."
            if data["changed"] else
            "Fault mode was already at the requested value; no patch was sent and rollout was confirmed.")


def main():
    data = {"action": ACTION, "context": CONTEXT, "namespace": NAMESPACE,
            "deployment": DEPLOYMENT, "container": CONTAINER, "started_at": _now(),
            "changed": False, "patch_attempted": False, "rollout_completed": False,
            "application_recovery_verified": False,
            "notice": "Rollback intentionally reintroduces the lab failure and preserves its original expiry. No automatic rollback is performed."}
    code = 0
    try:
        summary = operate(json.loads(os.environ.get("LH_RUNNER_ARGUMENTS_JSON", "{}")), data)
    except Exception as exc:
        code = 1
        # Do not print ApiException bodies/headers or client configuration:
        # fault diagnostics must not expose credentials or unrelated resources.
        if hasattr(exc, "status"):
            message = f"Kubernetes API request failed (HTTP {exc.status}); inspect permissions, connectivity and deployment concurrency."
        else:
            message = str(exc)[:1000]
        data["error"] = {"type": type(exc).__name__, "message": message}
        summary = ("Task failed after a confirmed mode change; inspect rollout and captured previous state."
                   if data["changed"] is True else
                   "Patch outcome is unconfirmed; inspect current deployment state before retry or rollback."
                   if data["changed"] is None else
                   "Task failed without a confirmed cluster change; inspect the failure stage.")
    data["completed_at"] = _now()
    print(json.dumps({"summary": summary, "data": data}, ensure_ascii=False), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
