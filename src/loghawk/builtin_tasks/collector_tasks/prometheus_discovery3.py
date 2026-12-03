"""Version 3: bounded read-only metric discovery with exact multi-value label scopes.

Standalone collector: the approved runner supplies .env_tools and JSON arguments.
Discovery metadata is guidance for constructing queries, not incident observations.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
import os
import re
import sys
import time
from urllib.parse import urlparse

import requests


DEFAULT_LIMIT = 5
MAX_LIMIT = 20
MAX_RESPONSE_BYTES = 256 * 1024
MAX_OUTPUT_CHARS = 6000
REQUEST_BUDGET_SECONDS = 30
SOCKET_WAIT_SECONDS = 5
ERROR_BODY_BYTES = 2048
ERROR_HEADERS = ("Content-Type", "Server", "Via", "Retry-After", "X-Request-ID", "X-Correlation-ID")
METRIC_NAME = re.compile(r"[A-Za-z_:][A-Za-z0-9_:]*")
LABEL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})"
)
NOTICE = (
    "Discovery is metadata, not health evidence. Series/label matches may include "
    "series without samples in this interval. Type metadata is current, not historical. "
    "Limits can omit matches; an empty result does not establish absence or zero errors."
)


class PrometheusHTTPFailure(RuntimeError):
    """Keep bounded response diagnostics separate from the generic run summary."""

    def __init__(self, response: requests.Response, payload: dict, body: bytes, *,
                 incomplete=False, body_bytes_observed=None):
        status = response.status_code
        error_type = str(payload.get("errorType") or "unknown")[:100]
        self.result = {
            "summary": f"Prometheus HTTP {status} failed.",
            "data": {"http_response": {
                "status_code": status,
                "error_type": error_type,
                "error": str(payload["error"])[:1000] if payload.get("error") is not None else None,
                "response_headers": {
                    name: str(response.headers[name])[:256] for name in ERROR_HEADERS
                    if name in response.headers
                },
                "body_preview": body[:ERROR_BODY_BYTES].decode("utf-8", errors="replace"),
                "body_bytes_observed": body_bytes_observed if body_bytes_observed is not None else len(body),
                "body_truncated": incomplete or len(body) > ERROR_BODY_BYTES,
            }},
        }
        super().__init__("Prometheus HTTP request failed; response diagnostics saved.")


def _dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _iso(value):
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _timestamp(value, field):
    if not isinstance(value, str) or not TIMESTAMP.fullmatch(value.strip()):
        raise ValueError(f"{field} requires RFC3339 with Z or an explicit UTC offset.")
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).astimezone(UTC)
    except (ValueError, OverflowError):
        raise ValueError(f"{field} is not a valid timezone-aware timestamp.") from None


def _name(value, field, pattern):
    if not isinstance(value, str) or not 1 <= len(value) <= 128 or not pattern.fullmatch(value):
        raise ValueError(f"{field} requires a legacy Prometheus identifier, not a query or regex.")
    return value


def _label_groups(filters):
    if not isinstance(filters, list) or len(filters) > 6:
        raise ValueError("label_filters must contain at most six exact label/value pairs.")
    groups = {}
    for item in filters:
        if not isinstance(item, dict) or set(item) != {"label", "value"}:
            raise ValueError("Each label filter requires only label and value.")
        label = _name(item["label"], "label", LABEL_NAME)
        if label == "__name__":
            raise ValueError("Label filters cannot override __name__; use metric_name.")
        value = item["value"]
        if not isinstance(value, str) or len(value) > 256:
            raise ValueError("Label values must be strings of at most 256 characters.")
        groups.setdefault(label, set()).add(value)
    return {label: sorted(groups[label]) for label in sorted(groups)}


def _literal_regex(value):
    return "".join(
        "\\" + char if char in r"\.^$|?*+()[]{}" else char
        for char in value
    )


def _arguments(arguments):
    if not isinstance(arguments, dict):
        raise ValueError("Collector arguments must be a JSON object.")
    operation = arguments.get("operation")
    if operation not in {"metric_names", "scoped_metric_names", "metric_details"}:
        raise ValueError("operation must be metric_names, scoped_metric_names or metric_details.")
    allowed = {"operation", "start_time", "end_time", "limit"}
    allowed |= ({"metric_prefix"} if operation == "metric_names" else
                {"label_filters"} if operation == "scoped_metric_names" else {"metric_name", "label_filters"})
    if set(arguments) - allowed:
        raise ValueError("Arguments include fields incompatible with this operation.")
    limit = arguments.get("limit", DEFAULT_LIMIT)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
        raise ValueError("limit must be an integer from 1 to 20.")
    if ("start_time" in arguments) != ("end_time" in arguments):
        raise ValueError("Provide both start_time and end_time, or omit both.")
    explicit = "start_time" in arguments
    if explicit:
        start = _timestamp(arguments["start_time"], "start_time")
        end = _timestamp(arguments["end_time"], "end_time")
        if not timedelta(0) < end - start <= timedelta(hours=24):
            raise ValueError("The discovery interval must be positive and at most 24 hours.")
    else:
        end = datetime.now(UTC)
        start = end - timedelta(hours=1)

    if operation == "metric_names":
        prefix = _name(arguments.get("metric_prefix"), "metric_prefix", METRIC_NAME)
        # The allowed identifier alphabet contains no regex metacharacters.
        selector = "{__name__=~" + _dump(prefix + ".*") + "}"
        metric = None
    else:
        metric = _name(arguments.get("metric_name"), "metric_name", METRIC_NAME) if operation == "metric_details" else None
        groups = _label_groups(arguments.get("label_filters", []))
        parts = ["__name__=" + _dump(metric)] if metric is not None else []
        for label, values in groups.items():
            if len(values) == 1:
                parts.append(label + "=" + _dump(values[0]))
            else:
                alternatives = "(" + "|".join(_literal_regex(value) for value in values) + ")"
                parts.append(label + "=~" + _dump(alternatives))
        if operation == "scoped_metric_names" and not any(
            all(value != "" for value in values) for values in groups.values()
        ):
            raise ValueError(
                "scoped_metric_names requires at least one label group "
                "whose alternatives are all nonempty."
            )
        selector = "{" + ",".join(parts) + "}"
    return operation, metric, selector, limit, start, end, explicit


def _request(session, base_url, endpoint, parameters, deadline, *, method="GET"):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RuntimeError("Prometheus discovery time budget exhausted; narrow the request.")
    wait = min(SOCKET_WAIT_SECONDS, remaining)
    kwargs = {"params": parameters} if method == "GET" else {"data": parameters}
    try:
        with session.request(
            method, base_url + endpoint, stream=True, allow_redirects=False,
            timeout=(wait, wait), **kwargs,
        ) as response:
            content = bytearray()
            for chunk in response.iter_content(chunk_size=8192):
                if time.monotonic() >= deadline:
                    raise RuntimeError("Prometheus discovery time budget exhausted; narrow the request.")
                if len(content) + len(chunk) > MAX_RESPONSE_BYTES:
                    if not response.ok:
                        prefix = (content + chunk[:ERROR_BODY_BYTES + 1])[:ERROR_BODY_BYTES + 1]
                        raise PrometheusHTTPFailure(response, {}, bytes(prefix), incomplete=True,
                                                     body_bytes_observed=len(content) + len(chunk))
                    raise RuntimeError(
                        "Prometheus discovery response exceeds 256 KiB; narrow the prefix, "
                        "metric, label filters or time interval. No partial JSON was accepted."
                    )
                content.extend(chunk)
            if time.monotonic() >= deadline:
                raise RuntimeError("Prometheus discovery time budget exhausted; narrow the request.")
            try:
                payload = json.loads(content)
            except (ValueError, UnicodeError):
                if not response.ok:
                    raise PrometheusHTTPFailure(response, {}, bytes(content)) from None
                raise RuntimeError(
                    f"Prometheus discovery HTTP {response.status_code}: invalid JSON response."
                ) from None
            if not isinstance(payload, dict):
                if not response.ok:
                    raise PrometheusHTTPFailure(response, {}, bytes(content))
                raise RuntimeError("Prometheus discovery returned an invalid response object.")
            if not response.ok or payload.get("status") != "success":
                raise PrometheusHTTPFailure(response, payload, bytes(content))
            return payload
    except requests.Timeout:
        raise RuntimeError("Prometheus discovery timed out; check server availability and narrow the request.") from None
    except requests.ConnectionError:
        raise RuntimeError("Prometheus discovery connection failed; check the configured endpoint and port-forward.") from None
    except requests.RequestException:
        raise RuntimeError("Prometheus discovery transport failed; check the configured endpoint and TLS settings.") from None


def _metadata(payload, metric):
    data = payload.get("data")
    if not isinstance(data, dict):
        raise RuntimeError("Prometheus metadata response must be an object.")
    values = data.get(metric, [])
    if not isinstance(values, list) or any(not isinstance(item, dict) for item in values):
        raise RuntimeError("Prometheus metric metadata entries must be objects.")
    entries = []
    for value in values:
        entry = {key: value[key] for key in ("type", "help", "unit") if key in value}
        if any(not isinstance(value, str) for value in entry.values()):
            raise RuntimeError("Prometheus metric metadata fields must be strings.")
        entries.append(entry)
    types = sorted({entry.get("type", "unknown") for entry in entries})
    known = [value for value in types if value in {
        "counter", "gauge", "histogram", "gaugehistogram", "summary", "info", "stateset"
    }]
    status = "known" if len(types) == 1 and len(known) == 1 else (
        "ambiguous" if len(types) > 1 else "unknown"
    )
    return entries, known, status


def _fit(result, received):
    """Keep complete values/labelsets and report every local omission."""
    data = result["data"]
    groups = ("metric_names", "series", "metadata", "warnings", "infos")

    def update():
        coverage = data["coverage"]
        for key in groups:
            if key in data:
                coverage[key] = {
                    "received_items": received[key],
                    "included_items": len(data[key]),
                    "omitted_items": received[key] - len(data[key]),
                }
        data["truncated"] = (
            data["server_limit_reached"]
            or any(received[key] > len(data[key]) for key in groups if key in data)
        )
        count = len(data.get("metric_names", data.get("series", [])))
        result["summary"] = (
            f"Prometheus discovery included {count} "
            f"{'metric names' if data['operation'] in {'metric_names', 'scoped_metric_names'} else 'complete label sets'}; "
            "see coverage and current metadata limitations."
        )

    update()
    while len(_dump(result)) > MAX_OUTPUT_CHARS:
        # Reduce the largest collection, retaining at least one whole primary item when possible.
        candidates = [key for key in groups if data.get(key)]
        primary = "metric_names" if data["operation"] in {"metric_names", "scoped_metric_names"} else "series"
        preferred = [key for key in candidates if key != primary or len(data[key]) > 1]
        if preferred:
            candidates = preferred
        if not candidates:
            raise RuntimeError("Prometheus discovery metadata exceeds the output bound; narrow the request.")
        selected = max(candidates, key=lambda key: len(_dump(data[key])))
        data[selected].pop()
        update()
    return result


def collect(arguments):
    operation, metric, selector, limit, start, end, explicit = _arguments(arguments)
    groups = _label_groups(arguments.get("label_filters", []))
    base_url = os.environ.get("LH_TOOLS_PROMETHEUS_URL", "").strip().rstrip("/")
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.query or parsed.fragment:
        raise RuntimeError("Set LH_TOOLS_PROMETHEUS_URL to a reachable HTTP(S) Prometheus base URL in .env_tools.")
    deadline = time.monotonic() + REQUEST_BUDGET_SECONDS
    data = {
        "kind": "prometheus_discovery", "operation": operation, "selector": selector,
        "metric_metadata_scope": "current_only", "notice": NOTICE,
        "requested_start_time": _iso(start), "requested_end_time": _iso(end),
        "window_source": "explicit" if explicit else "default_last_hour",
        "requested_limit": limit, "server_limit_reached": False,
        "total_matching": None, "coverage": {},
    }
    if operation != "metric_names":
        data["label_filter_groups"] = [
            {"label": label, "values": values} for label, values in groups.items()]
        data["label_filter_semantics"] = "OR within each label; AND between labels"
        data["notice"] += (
            " Grouped values select their union; returned names do not establish "
            "coverage for each requested value.")
    received = {}
    parameters = {
        "match[]": selector, "start": _iso(start), "end": _iso(end), "limit": limit + 1,
    }
    responses = []
    with requests.Session() as session:
        token = os.environ.get("LH_TOOLS_PROMETHEUS_BEARER_TOKEN", "").strip()
        if token:
            session.headers["Authorization"] = "Bearer " + token
        if operation in {"metric_names", "scoped_metric_names"}:
            payload = _request(session, base_url, "/api/v1/label/__name__/values", parameters, deadline)
            values = payload.get("data")
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                raise RuntimeError("Prometheus metric-name response must be a list of strings.")
            if operation == "metric_names":
                prefix = arguments["metric_prefix"]
                if any(not value.startswith(prefix) for value in values):
                    raise RuntimeError("Prometheus did not honor the requested metric prefix.")
            data["metric_names"] = values[:limit]
            received["metric_names"] = len(values)
            data["server_limit_reached"] = len(values) >= limit + 1
            responses.append(payload)
        else:
            payload = _request(session, base_url, "/api/v1/metadata",
                               {"metric": metric, "limit": 1, "limit_per_metric": limit + 1}, deadline)
            metadata, types, status = _metadata(payload, metric)
            data.update(metric_name=metric, metadata=metadata[:limit],
                        reported_types=types, type_status=status,
                        metadata_limit_reached=len(metadata) >= limit + 1)
            received["metadata"] = len(metadata)
            responses.append(payload)
            payload = _request(session, base_url, "/api/v1/series", parameters, deadline, method="POST")
            series = payload.get("data")
            if not isinstance(series, list) or any(
                not isinstance(item, dict)
                or any(not isinstance(key, str) or not isinstance(value, str) for key, value in item.items())
                or item.get("__name__") != metric
                or any(item.get(label, "") not in values for label, values in groups.items())
                for item in series
            ):
                raise RuntimeError("Prometheus series response contains invalid or unmatched label sets.")
            responses.append(payload)
            data["series"] = series[:limit]
            received["series"] = len(series)
            data["server_limit_reached"] = (
                len(series) >= limit + 1 or data["metadata_limit_reached"]
            )
    for key in ("warnings", "infos"):
        values = []
        for payload in responses:
            entries = payload.get(key, [])
            if not isinstance(entries, list) or any(not isinstance(value, str) for value in entries):
                raise RuntimeError(f"Prometheus {key} must be a list of strings.")
            values.extend(entries)
        data[key] = values[:5]
        received[key] = len(values)
    return _fit({"summary": "", "data": data}, received)


def main():
    try:
        arguments = json.loads(os.environ.get("LH_RUNNER_ARGUMENTS_JSON", "{}"))
        print(_dump(collect(arguments)))
        return 0
    except PrometheusHTTPFailure as exc:
        result = exc.result
        response = result["data"]["http_response"]
        while len(_dump(result)) >= MAX_OUTPUT_CHARS:
            fields = [(response, "body_preview"), (response, "error"),
                      (response, "error_type"),
                      *((response["response_headers"], name)
                        for name in response["response_headers"])]
            container, name = max(fields, key=lambda item: len(str(item[0].get(item[1]) or "")))
            value = str(container.get(name) or "")
            if not value:
                break
            container[name] = value[:len(value) // 2]
            response["diagnostics_truncated"] = True
            if name == "body_preview":
                response["body_truncated"] = True
        print(_dump(result))
        print("RuntimeError: Prometheus HTTP request failed; response diagnostics saved.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
