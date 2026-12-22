"""Read current Kubernetes deployment configuration without changing the cluster."""

from __future__ import annotations

from datetime import UTC, datetime
import json
import os
import sys


MAX_CONTAINERS = 20
MAX_ENV_FROM = 20
MAX_VALUE_CHARS = 4096


def _environment(container, names, api):
    entries = {}
    for entry in container.env or []:
        entries.setdefault(entry.name, []).append(entry)
    result = []
    for name in dict.fromkeys(names):
        matches = entries.get(name, [])
        if not matches:
            result.append({
                "name": name, "status": "not_explicitly_set",
                "notice": "Not present in explicit env entries; envFrom or image defaults may supply it.",
            })
            continue
        for entry in matches:
            item = {"name": name}
            if entry.value_from is not None:
                item.update(status="reference_only", value_from=api.sanitize_for_serialization(entry.value_from))
            else:
                value = entry.value or ""
                item.update(status="literal", value=value[:MAX_VALUE_CHARS],
                            original_chars=len(value), omitted_chars=max(0, len(value) - MAX_VALUE_CHARS))
            result.append(item)
    sources = container.env_from or []
    return {
        "environment": result,
        "env_from_references": [api.sanitize_for_serialization(item) for item in sources[:MAX_ENV_FROM]],
        "omitted_env_from_references": max(0, len(sources) - MAX_ENV_FROM),
        "notice": "Secret/ConfigMap references are not resolved. Values are deployment declarations, not verified process environment values.",
    }


def collect(arguments: dict) -> dict:
    namespace = arguments.get("namespace")
    deployment = arguments.get("deployment")
    names = arguments.get("environment_names")
    context_name = arguments.get("context")
    if context_name is not None and (not isinstance(context_name, str) or not 1 <= len(context_name) <= 253):
        raise ValueError("context must be a nonempty kubeconfig context name of at most 253 characters.")
    if not all(isinstance(value, str) and 1 <= len(value) <= 253 for value in (namespace, deployment)):
        raise ValueError("namespace and deployment must be nonempty strings of at most 253 characters.")
    if not isinstance(names, list) or len(names) > 20 or not all(
        isinstance(value, str) and 1 <= len(value) <= 253 for value in names
    ):
        raise ValueError("environment_names must contain at most 20 explicit variable names.")
    try:
        from kubernetes import client, config as kube_config
        from kubernetes.config.config_exception import ConfigException
    except ImportError as exc:
        raise RuntimeError("Kubernetes collector dependency is missing; install requirements_tools.txt.") from exc

    kubeconfig_path = os.environ.get("LH_TOOLS_KUBERNETES_KUBECONFIG", "").strip() or None
    configuration = client.Configuration()
    resolved_context, configuration_source = None, "in_cluster"

    def load_context():
        nonlocal resolved_context, configuration_source
        _, current = kube_config.list_kube_config_contexts(config_file=kubeconfig_path)
        resolved_context = context_name or (current or {}).get("name")
        if not resolved_context:
            raise ValueError("No kubeconfig context was selected.")
        kube_config.load_kube_config(
            config_file=kubeconfig_path, context=resolved_context,
            client_configuration=configuration, persist_config=False)
        configuration_source = "kubeconfig"

    if context_name or kubeconfig_path:
        load_context()
    else:
        try:
            kube_config.load_incluster_config(client_configuration=configuration)
        except ConfigException:
            load_context()

    with client.ApiClient(configuration) as api:
        try:
            resource = client.AppsV1Api(api).read_namespaced_deployment(
                name=deployment, namespace=namespace, _request_timeout=20,
            )
        except client.exceptions.ApiException as exc:
            raise RuntimeError(
                f"Kubernetes deployment read failed (HTTP {exc.status}); check deployment name, namespace, connectivity and deployments/get permission."
            ) from None
        metadata, spec, status = resource.metadata, resource.spec, resource.status
        containers = spec.template.spec.containers or []
        data = {
            "observed_at": datetime.now(UTC).isoformat(),
            "context": resolved_context, "configuration_source": configuration_source,
            "api_server": configuration.host,
            "labels": {key: str(value)[:256] for key, value in
                       sorted((metadata.labels or {}).items())[:64]},
            "omitted_labels": max(0, len(metadata.labels or {}) - 64),
            "observation_scope": "current_deployment_configuration",
            "notice": "Current configuration does not establish historical configuration, fault onset or recovery. Replica counts do not establish application request success.",
            "namespace": metadata.namespace, "deployment": metadata.name,
            "uid": metadata.uid, "resource_version": metadata.resource_version,
            "generation": metadata.generation,
            "observed_generation": status.observed_generation if status else None,
            "replicas": {
                "desired": spec.replicas,
                "reported": status.replicas if status else None,
                "updated": status.updated_replicas if status else None,
                "ready": status.ready_replicas if status else None,
                "available": status.available_replicas if status else None,
                "unavailable": status.unavailable_replicas if status else None,
            },
            "container_scope": "regular containers in the deployment pod template",
            "containers": [
                {"name": item.name, "image": item.image, **_environment(item, names, api)}
                for item in containers[:MAX_CONTAINERS]
            ],
            "total_containers": len(containers),
            "omitted_containers": max(0, len(containers) - MAX_CONTAINERS),
        }
    return {"summary": f"Read current deployment configuration for {namespace}/{deployment}.", "data": data}


def main() -> int:
    try:
        arguments = json.loads(os.environ.get("LH_RUNNER_ARGUMENTS_JSON", "{}"))
        if not isinstance(arguments, dict):
            raise ValueError("Collector arguments must be a JSON object.")
        print(json.dumps(collect(arguments), ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
