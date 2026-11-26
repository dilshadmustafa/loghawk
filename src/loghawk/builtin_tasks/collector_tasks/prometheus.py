"""Read-only Prometheus instant query connector."""

from __future__ import annotations

import json
import os
import sys

from urllib.parse import urlparse

import requests
import promql_parser


ERROR_BODY_BYTES = 2048
ERROR_HEADERS = ("Content-Type", "Server", "Via", "Retry-After", "X-Request-ID", "X-Correlation-ID")


class PrometheusHTTPFailure(RuntimeError):
    """Keep bounded response diagnostics separate from the generic run summary."""

    def __init__(self, response: requests.Response, payload: dict):
        body = response.content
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
                "body_bytes_observed": len(body),
                "body_truncated": len(body) > ERROR_BODY_BYTES,
            }},
        }
        super().__init__("Prometheus HTTP request failed; response diagnostics saved.")


def query(promql: str) -> dict:
    base_url = os.environ.get("LH_TOOLS_PROMETHEUS_URL", "").strip().rstrip("/")
    bearer_token = os.environ.get("LH_TOOLS_PROMETHEUS_BEARER_TOKEN", "").strip()
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise RuntimeError("Set LH_TOOLS_PROMETHEUS_URL to a reachable HTTP(S) Prometheus URL in .env_tools.")
    headers = {}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    response = requests.post(
        f"{base_url}/api/v1/query",
        data={"query": promql, "limit": 100},
        headers=headers,
        timeout=20,
    )
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    if not response.ok or payload.get("status") != "success":
        raise PrometheusHTTPFailure(response, payload)
    data = payload.get("data", {})
    results = data.get("result", []) if isinstance(data, dict) else []
    return {
        "summary": f"Prometheus returned {len(results)} result series.",
        "data": {"resultType": data.get("resultType"), "result": results[:100]},
    }


def collect(arguments: dict) -> dict:
    promql = arguments.get("query")
    if not isinstance(promql, str) or not promql.strip():
        raise ValueError('Provide a query, for example {"query":"up"}')
    try:
        promql_parser.parse(promql)
    except ValueError as exc:
        raise ValueError(f"Invalid PromQL expression: {str(exc)[:300]}") from None
    return query(promql)


def main() -> int:
    try:
        arguments = json.loads(
            os.environ.get("LH_RUNNER_ARGUMENTS_JSON", "{}")
        )
        if not isinstance(arguments, dict):
            raise ValueError("Collector arguments must be a JSON object.")
        print(json.dumps(collect(arguments), ensure_ascii=False))
        return 0
    except PrometheusHTTPFailure as exc:
        print(json.dumps(exc.result, ensure_ascii=False))
        print("RuntimeError: Prometheus HTTP request failed; response diagnostics saved.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
