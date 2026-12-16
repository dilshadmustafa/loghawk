"""Build and verify frozen Skill packages without registry or filesystem access."""
from copy import deepcopy
from hashlib import sha256
import json
import re

from .authoring import validate_package
from .capabilities import snapshot_selection_valid
from .loader import MAX_SELECTED_SKILLS, MAX_SNAPSHOT_BYTES, parse_document, parse_capability_document

CATEGORIES = {"investigation", "raw_log_correlation", "remediation"}
_CUSTOM_ID = re.compile(r"[0-9a-f]{32}")
_BUILTIN_ID = re.compile(r"builtin:(investigation|raw_log_correlation|remediation):([a-z0-9]+(?:-[a-z0-9]+)*)")
_BUILTIN_REVISION = re.compile(r"builtin-[0-9a-f]{64}")


def encode(value):
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Skill metadata must contain finite JSON-compatible values.") from exc


def normalize_selections(selections):
    if not isinstance(selections, list) or len(selections) > MAX_SELECTED_SKILLS:
        raise ValueError(f"Select at most {MAX_SELECTED_SKILLS} skills per category.")
    result, seen = [], set()
    for item in selections:
        if not isinstance(item, dict) or set(item) != {"skill_id", "revision_id"}:
            raise ValueError("Each Skill selection requires exactly skill_id and revision_id.")
        key, revision = item["skill_id"], item["revision_id"]
        if not isinstance(key, str) or not isinstance(revision, str):
            raise ValueError("Skill and revision identifiers must be strings.")
        builtin = _BUILTIN_ID.fullmatch(key)
        if builtin:
            if len(builtin[2]) > 64 or not _BUILTIN_REVISION.fullmatch(revision):
                raise ValueError("Select an exact packaged built-in Skill revision.")
        elif not _CUSTOM_ID.fullmatch(key) or not _CUSTOM_ID.fullmatch(revision):
            raise ValueError("Select an exact custom Skill and revision identifier.")
        if key in seen:
            raise ValueError("Select each Skill only once, including across its revisions.")
        seen.add(key)
        result.append({"skill_id": key, "revision_id": revision})
    return result


def snapshot_selections(snapshot):
    """Return pinned IDs, or None when a nonempty legacy snapshot has names only."""
    skills = (snapshot or {}).get("skills", [])
    if any("skill_id" not in skill or "revision_id" not in skill for skill in skills):
        return None
    return [{"skill_id": skill["skill_id"], "revision_id": skill["revision_id"]} for skill in skills]


def package_from_revision(value):
    """Compile exact registry files and identity metadata into a frozen package."""
    category, name, revision = value["category"], value["name"], value["revision"]
    if category not in CATEGORIES or revision["status"] != "READY":
        raise ValueError("Only Ready Skill revisions in a supported category may be captured.")
    normalize_selections([{"skill_id": value["id"], "revision_id": revision["id"]}])
    if type(value["builtin"]) is not bool or not isinstance(value["userid"], str) or not value["userid"].strip():
        raise ValueError("Captured Skill ownership is invalid.")
    builtin = _BUILTIN_ID.fullmatch(value["id"])
    if bool(builtin) != value["builtin"] or (builtin and (builtin[1] != category or builtin[2] != name)):
        raise ValueError("Captured Skill identity does not match its category/name.")
    if type(revision["number"]) is not int or revision["number"] < 1:
        raise ValueError("Captured Skill revision number is invalid.")
    resources = deepcopy(revision["resources"])
    validation = validate_package(category, name, resources)
    if validation["status"] != "READY" or validation["content_sha256"] != revision["content_sha256"]:
        raise ValueError("Selected Skill revision failed readiness or content-hash validation.")
    if builtin and revision["id"] != "builtin-" + validation["content_sha256"]:
        raise ValueError("Built-in Skill revision does not match its content hash.")
    document = parse_document(name, resources["SKILL.md"])
    document.update(skill_id=value["id"], revision_id=revision["id"], revision_number=revision["number"],
                    userid=value["userid"], builtin=value["builtin"], category=category,
                    authored_content_sha256=revision["content_sha256"], resources=resources)
    document["references"] = [{"path": path, "content": resources[path],
        "content_sha256": sha256(resources[path].encode("utf-8")).hexdigest()}
        for path in sorted(resources) if path.startswith("references/")]
    if "loghawk.yaml" in resources:
        sidecar = parse_capability_document(name, resources["loghawk.yaml"])
        document["capability_contract"] = sidecar["declaration"]
        document["capability_contract_source"] = {key: item for key, item in sidecar.items() if key != "declaration"}
    document["package_sha256"] = sha256(encode(document).encode("utf-8")).hexdigest()
    return document, validation["total_bytes"]


def verify_snapshot(snapshot, category):
    """Validate captured content only; never reload or upgrade an old selection."""
    if (category not in CATEGORIES or not isinstance(snapshot, dict)
            or type(snapshot.get("format_version")) is not int
            or snapshot["format_version"] not in {1, 2} or not snapshot_selection_valid(snapshot)
            or snapshot.get("category", "investigation") != category
            or (snapshot["format_version"] == 2 and snapshot.get("category") != category)):
        raise ValueError("Invalid saved Skill snapshot or category.")
    seen, total = set(), 0
    for skill in snapshot["skills"]:
        if not isinstance(skill, dict) or not isinstance(skill.get("name"), str):
            raise ValueError("Invalid captured Skill package.")
        identity = skill.get("skill_id", skill["name"])
        if not isinstance(identity, str) or identity in seen:
            raise ValueError("Skill snapshots must not repeat Skill identities.")
        seen.add(identity)
        original = {key: item for key, item in skill.items() if key != "package_sha256"}
        if sha256(encode(original).encode("utf-8")).hexdigest() != skill.get("package_sha256"):
            raise ValueError("Skill snapshot package hash does not match its captured content.")
        if snapshot["format_version"] == 2:
            if skill.get("category") != category:
                raise ValueError("Captured Skill belongs to a different category.")
            try:
                expected, size = package_from_revision({
                    "id": skill["skill_id"], "category": category, "name": skill["name"],
                    "userid": skill["userid"], "builtin": skill["builtin"],
                    "revision": {"id": skill["revision_id"], "number": skill["revision_number"],
                                 "status": "READY", "resources": skill["resources"],
                                 "content_sha256": skill["authored_content_sha256"]},
                })
            except (KeyError, TypeError) as exc:
                raise ValueError("Captured Skill package is incomplete.") from exc
            if encode(expected) != encode(skill):
                raise ValueError("Captured Skill fields differ from their exact source files.")
            total += size
    if total > MAX_SNAPSHOT_BYTES:
        raise ValueError("Captured Skill content exceeds 64 KiB per category.")
    return deepcopy(snapshot)
