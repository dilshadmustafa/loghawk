"""Read-only Kind demo configuration, rollout and application measurements.

No remediation, rollback, waiting for a measurement window, or overall recovery
classification occurs here. The plan owns traffic and failure thresholds.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
import math
import os
import sys
from urllib.parse import urlparse

CONTEXT = "kind-loghawk"
NAMESPACE = "loghawk-demo"
DEPLOYMENT = "payment-service"
CONTAINER = "app"
OWNER_LABEL = "app.kubernetes.io/part-of"
OWNER_VALUE = "loghawk-incident-demo"
MODE = "DEMO_PERSISTENT_FAULT_MODE"
UNTIL = "DEMO_PERSISTENT_FAULT_UNTIL_UTC"
SCENARIO = "DEMO_PERSISTENT_FAULT_SCENARIO"
SERVICES = {"order-service": "order_service", "payment-service": "payment_service",
            "inventory-service": "inventory_service"}
STATUSES = ("200", "503", "504")
SELECTOR = ('demo_requests_total{namespace="loghawk-demo",container="app",endpoint="http",'
            'service=~"order-service|payment-service|inventory-service"}')
MAX_RESPONSE_BYTES = 131072
ERROR_BODY_BYTES = 2048
ERROR_HEADERS = ("Content-Type", "Server", "Via", "Retry-After", "X-Request-ID", "X-Correlation-ID")


def _stamp(point):
    return point.astimezone(UTC).isoformat(timespec="microseconds")


def _instant(value):
    try:
        point = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if point.utcoffset() is None:
            raise ValueError("Timezone is missing.")
        return point.astimezone(UTC)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("A timestamp must be RFC 3339 with an explicit timezone.") from exc


def _arguments(value):
    if not isinstance(value, dict) or set(value) - {"expected_deployment_uid", "not_before_utc", "window_seconds"}:
        raise ValueError("Collector arguments must be an object containing only declared fields.")
    uid = value.get("expected_deployment_uid")
    if not isinstance(uid, str) or not 1 <= len(uid) <= 100 or not uid.strip():
        raise ValueError("expected_deployment_uid must be a nonempty current/captured deployment UID.")
    window = value.get("window_seconds", 300)
    if type(window) is not int or not 60 <= window <= 900:
        raise ValueError("window_seconds must be an integer from 60 to 900.")
    not_before = value.get("not_before_utc", "")
    if not isinstance(not_before, str) or len(not_before) > 40:
        raise ValueError("not_before_utc must be empty or an explicit timezone-aware timestamp.")
    point = _instant(not_before) if not_before else None
    if point is not None and point > datetime.now(UTC):
        raise ValueError("not_before_utc must not be in the future.")
    return uid, window, point


def _configuration(expected_uid, limitations):
    from kubernetes import client, config as kube_config

    configuration = client.Configuration()
    kube_config.load_kube_config(
        config_file=os.environ.get("LH_TOOLS_KUBERNETES_KUBECONFIG", "").strip() or None,
        context=CONTEXT, client_configuration=configuration, persist_config=False)
    configuration.retries = 0
    with client.ApiClient(configuration) as api:
        namespace = client.CoreV1Api(api).read_namespace(name=NAMESPACE, _request_timeout=8)
        if (namespace.metadata.labels or {}).get(OWNER_LABEL) != OWNER_VALUE:
            raise ValueError("Namespace is not owned by the LogHawk demo.")
        resource = client.AppsV1Api(api).read_namespaced_deployment(
            name=DEPLOYMENT, namespace=NAMESPACE, _request_timeout=8)
        metadata, spec, status = resource.metadata, resource.spec, resource.status
        if (metadata.name != DEPLOYMENT or metadata.namespace != NAMESPACE
                or metadata.uid != expected_uid
                or (metadata.labels or {}).get(OWNER_LABEL) != OWNER_VALUE):
            raise ValueError("Payment deployment identity or ownership does not match the expected demo target.")
        containers = [item for item in (spec.template.spec.containers or []) if item.name == CONTAINER]
        if len(containers) != 1:
            raise ValueError("Exactly one app container must be present in the payment deployment.")
        container = containers[0]
        fault, field_status = {}, {}
        for name, maximum in ((MODE, 32), (UNTIL, 40), (SCENARIO, 100)):
            entries = [entry for entry in (container.env or []) if entry.name == name]
            if not entries:
                field_status[name] = "missing"
            elif len(entries) != 1:
                field_status[name] = "ambiguous"
            elif entries[0].value_from is not None:
                field_status[name] = "reference_only"
            elif not isinstance(entries[0].value, str) or len(entries[0].value) > maximum:
                field_status[name] = "invalid_or_oversized"
            else:
                field_status[name] = "literal"
                fault[name] = entries[0].value
            if field_status[name] != "literal":
                fault[name] = None
                limitations.append(name + " is " + field_status[name] + "; no default or referenced value was assumed.")
        observed = datetime.now(UTC)
        mode = fault[MODE]
        disabled = mode == "normal" if mode in {"normal", "error"} else None
        if mode not in {None, "normal", "error"}:
            limitations.append("Unrecognized explicit persistent fault mode; active/disabled state is unknown.")
        expiry, expired = None, None
        if fault[UNTIL] is not None:
            try:
                expiry = _instant(fault[UNTIL])
                expired = expiry <= observed
            except ValueError:
                limitations.append("The fault expiry is not a usable timezone-aware timestamp.")
        active = False if mode == "normal" else (not expired if mode == "error" and expired is not None else None)
        desired = spec.replicas
        rollout = bool(
            not spec.paused and type(desired) is int and desired > 0
            and type(metadata.generation) is int and status
            and (status.observed_generation or 0) >= metadata.generation
            and status.replicas == desired and status.updated_replicas == desired
            and status.ready_replicas == desired and status.available_replicas == desired
            and not status.unavailable_replicas)
        return {"observed_at": _stamp(observed), "uid": metadata.uid,
                "resource_version": metadata.resource_version, "generation": metadata.generation,
                "observed_generation": status.observed_generation if status else None,
                "image": container.image, "fault_settings": fault, "fault_setting_status": field_status,
                "fault_mode_disabled": disabled, "fault_active_by_config": active,
                "fault_expired": expired, "rollout_complete": rollout,
                "replicas": {"desired": desired, "reported": status.replicas if status else None,
                             "updated": status.updated_replicas if status else None,
                             "ready": status.ready_replicas if status else None,
                             "available": status.available_replicas if status else None},
                "notice": "Deployment declarations and readiness do not establish process behavior or application recovery."}


class PrometheusFailure(RuntimeError):
    def __init__(self, response, body, payload):
        payload = payload if isinstance(payload, dict) else {}
        self.diagnostics = {
            "status_code": response.status_code,
            "error_type": str(payload.get("errorType") or "unknown")[:100],
            "error": str(payload.get("error") or "No structured Prometheus error details returned.")[:1000],
            "response_headers": {name: str(response.headers[name])[:256]
                                 for name in ERROR_HEADERS if name in response.headers},
            "body_preview": body[:ERROR_BODY_BYTES].decode("utf-8", errors="replace"),
            "body_bytes_observed": len(body),
            "body_truncated": len(body) > ERROR_BODY_BYTES}
        super().__init__(f"Prometheus HTTP {response.status_code} did not return a successful query result.")


def _query(promql, evaluation):
    import requests
    import promql_parser

    promql_parser.parse(promql)
    base = os.environ.get("LH_TOOLS_PROMETHEUS_URL", "").strip().rstrip("/")
    parsed = urlparse(base)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Configure a reachable HTTP(S) LH_TOOLS_PROMETHEUS_URL without embedded credentials or a query string.")
    headers = {}
    token = os.environ.get("LH_TOOLS_PROMETHEUS_BEARER_TOKEN", "").strip()
    if token:
        headers["Authorization"] = "Bearer " + token
    try:
        with requests.post(base + "/api/v1/query",
                           data={"query": promql, "time": _stamp(evaluation), "limit": 30},
                           headers=headers, timeout=(3, 8), stream=True, allow_redirects=False) as response:
            body = bytearray()
            for chunk in response.iter_content(chunk_size=8192):
                body.extend(chunk)
                if len(body) > MAX_RESPONSE_BYTES:
                    raise ValueError("Prometheus response exceeded the bounded response size; no partial measurements were interpreted.")
            try:
                payload = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                payload = {}
            if not response.ok or not isinstance(payload, dict) or payload.get("status") != "success":
                raise PrometheusFailure(response, bytes(body), payload)
            data = payload.get("data")
            if not isinstance(data, dict) or data.get("resultType") != "vector" or not isinstance(data.get("result"), list):
                raise ValueError("Prometheus response does not contain an instant-vector result.")
            if len(data["result"]) > 30:
                raise ValueError("Prometheus response exceeds the declared series limit.")
            notes = {}
            for field in ("warnings", "infos"):
                values = payload.get(field, [])
                notes[field] = [str(item)[:500] for item in values[:5]] if isinstance(values, list) else ["Malformed " + field]
                notes[field + "_omitted"] = max(0, len(values) - 5) if isinstance(values, list) else 0
            return data["result"], notes
    except requests.RequestException as exc:
        raise RuntimeError("Prometheus connection failed or timed out; inspect endpoint connectivity and server logs.") from None


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("Measurement is not a numeric sample value.")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("Measurement is negative or non-finite.")
    return number


def _values(rows, evaluation, *, by_status, limitations):
    values, invalid = {}, set()
    for row in rows:
        label = row.get("metric") if isinstance(row, dict) else None
        label = label if isinstance(label, dict) else {}
        service = label.get("service")
        status = label.get("status") if by_status else None
        if service not in SERVICES or (by_status and status not in STATUSES):
            limitations.append("An unexpected metric label set was excluded from interpretation.")
            if service in SERVICES:
                invalid.add(service)
            continue
        key = (service, status)
        try:
            sample = row.get("value")
            if not isinstance(sample, list) or len(sample) != 2:
                raise ValueError("Malformed sample.")
            if abs(_number(sample[0]) - evaluation.timestamp()) > 0.01:
                raise ValueError("Sample evaluation time does not match the requested observation time.")
            number = _number(sample[1])
            if not by_status and number > evaluation.timestamp() + 1:
                raise ValueError("Newest sample timestamp is in the future.")
            if key in values:
                raise ValueError("Duplicate aggregate sample.")
            values[key] = {"value": number, "raw_value": sample[1]}
        except (TypeError, ValueError, OverflowError):
            invalid.add(service)
            limitations.append(service + " has an invalid, duplicate or inconsistent metric sample.")
    return values, invalid


def _initial_service(service):
    return {"service": service, "measurements_available": False,
            "estimated_successful_requests": None, "estimated_failed_requests": None,
            "estimated_total_requests": None, "failure_fraction": None,
            "mean_request_rate_per_second": None, "status_measurements": {},
            "latest_sample_at": None, "sample_age_seconds": None, "freshness_available": False}


def collect(arguments, data):
    uid, window, not_before = _arguments(arguments)
    data["deployment"] = _configuration(uid, data["limitations"])
    evaluation = datetime.now(UTC)
    window_start = evaluation - timedelta(seconds=window)
    data.update(observed_at=_stamp(evaluation), window_start=_stamp(window_start),
                window_end=_stamp(evaluation), window_seconds=window,
                not_before_utc=_stamp(not_before) if not_before else None,
                window_after_change=not_before is not None and window_start >= not_before)
    if not_before is None:
        data["limitations"].append("Post-change timing is unverified because not_before_utc was not supplied.")
    elif not data["window_after_change"]:
        data["limitations"].append("The lookback window begins before not_before_utc; it is not a post-change-only observation.")
    queries = {"request_increase": "sum by (service, status) (increase(" + SELECTOR + f"[{window}s]))",
               "newest_sample": "max by (service) (timestamp(" + SELECTOR + "))"}
    data["queries"] = queries
    errors = []
    for component, query in queries.items():
        try:
            rows, notes = _query(query, evaluation)
            data["query_diagnostics"][component] = notes
            if notes["warnings"] or notes["infos"]:
                data["limitations"].append(component + " returned Prometheus warnings/infos; inspect query_diagnostics.")
            values, invalid = _values(rows, evaluation, by_status=component == "request_increase", limitations=data["limitations"])
            for service, key in SERVICES.items():
                item = data["services"][key]
                if service in invalid:
                    continue
                if component == "request_increase":
                    samples = {status: values[(service, status)] for status in STATUSES if (service, status) in values}
                    item["status_measurements"] = samples
                    if set(samples) != set(STATUSES):
                        data["limitations"].append(service + " is missing one or more expected status series; request estimates remain unavailable.")
                        continue
                    success = samples["200"]["value"]
                    failed = samples["503"]["value"] + samples["504"]["value"]
                    total = success + failed
                    if not math.isfinite(failed) or not math.isfinite(total):
                        data["limitations"].append(service + " request estimates overflowed; aggregate measurements remain unavailable.")
                        continue
                    item.update(measurements_available=True, estimated_successful_requests=success,
                                estimated_failed_requests=failed, estimated_total_requests=total,
                                failure_fraction=failed / total if total > 0 else None,
                                mean_request_rate_per_second=total / window)
                    if total == 0:
                        data["limitations"].append(service + " has zero measured request increase; recovery and failure proportion are not established.")
                elif (service, None) in values:
                    point = datetime.fromtimestamp(values[(service, None)]["value"], UTC)
                    item.update(latest_sample_at=_stamp(point),
                                sample_age_seconds=max(0, evaluation.timestamp() - point.timestamp()), freshness_available=True)
                else:
                    data["limitations"].append(service + " has no usable newest-sample timestamp.")
        except Exception as exc:
            error = {"component": component, "type": type(exc).__name__, "message": str(exc)[:1000]}
            if isinstance(exc, PrometheusFailure):
                error["http_response"] = exc.diagnostics
            errors.append(error)
    data["errors"] = errors
    data["collection_complete"] = not errors
    data["all_service_measurements_available"] = all(item["measurements_available"] for item in data["services"].values())
    data["all_service_freshness_available"] = all(item["freshness_available"] for item in data["services"].values())
    return not errors


def main():
    data = {"context": CONTEXT, "namespace": NAMESPACE, "deployment_name": DEPLOYMENT,
            "collection_started_at": _stamp(datetime.now(UTC)), "collection_complete": False,
            "window_after_change": False, "application_recovery_verified": False,
            "all_service_measurements_available": False, "all_service_freshness_available": False,
            "services": {key: _initial_service(service) for service, key in SERVICES.items()},
            "query_diagnostics": {}, "errors": [], "limitations": [
                "increase() returns extrapolated request-count estimates, not exact integer event counts.",
                "Window timing does not prove continuous scrape coverage. Missing or invalid series are not zero failures.",
                "Metric scope is the configured Prometheus endpoint and explicit demo labels; the endpoint must monitor this Kind cluster.",
                "Deployment declarations, newest-sample age and request measurements are separate observations; the plan defines recovery criteria.",
                "Kubernetes configuration and Prometheus queries are not one atomic snapshot."]}
    try:
        success = collect(json.loads(os.environ.get("LH_RUNNER_ARGUMENTS_JSON", "{}")), data)
    except Exception as exc:
        message = (f"Kubernetes API read failed (HTTP {exc.status}); inspect target, permissions and connectivity."
                   if hasattr(exc, "status") else str(exc)[:1000])
        data["errors"].append({"component": "arguments_or_kubernetes", "type": type(exc).__name__, "message": message})
        success = False
    data["collection_completed_at"] = _stamp(datetime.now(UTC))
    summary = ("Collected demo deployment state and request measurements; inspect availability, time bounds and plan predicates before claiming recovery."
               if success else "Recovery evidence collection failed or was incomplete; any retained measurements remain available with diagnostics.")
    print(json.dumps({"summary": summary, "data": data}, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
