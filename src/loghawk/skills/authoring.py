"""Validate authored skill packages without persisting or executing their contents.

Structural validation determines draft/readiness, not instruction quality or
permission to execute any task mentioned by a skill.
"""

from hashlib import sha256
import json

import yaml

from .loader import (
    MAX_CAPABILITY_BYTES,
    MAX_REFERENCES,
    MAX_REFERENCE_BYTES,
    MAX_SKILL_BYTES,
    MAX_SNAPSHOT_BYTES,
    _name,
    _relative_path,
    _SkillYamlLoader,
    parse_capability_document,
    parse_document,
)

_CATEGORIES = frozenset({"investigation", "raw_log_correlation", "remediation"})


def limits() -> dict:
    """Return package limits for API/UI size meters."""
    return {
        "max_skill_bytes": MAX_SKILL_BYTES,
        "max_reference_bytes": MAX_REFERENCE_BYTES,
        "max_capability_bytes": MAX_CAPABILITY_BYTES,
        "max_package_bytes": MAX_SNAPSHOT_BYTES,
        "max_references": MAX_REFERENCES,
    }


def _text_bytes(content: str) -> bytes:
    if not isinstance(content, str) or "\x00" in content:
        raise ValueError("Skill resources must be text without NUL characters.")
    try:
        return content.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Skill resources must be valid UTF-8 text.") from exc


def build_skill_md(metadata: dict, instructions: str) -> str:
    """Generate YAML frontmatter and Markdown from builder fields.

    Incomplete descriptions/instructions may be built for a draft. Use
    validate_package to obtain file-specific readiness errors before publishing.
    """
    if not isinstance(metadata, dict) or any(not isinstance(key, str) for key in metadata):
        raise ValueError("Skill metadata must be an object with string keys.")
    _name(metadata.get("name"))
    for key, value in metadata.items():
        _text_bytes(key)
        if key == "metadata":
            if (not isinstance(value, dict)
                    or any(not isinstance(item, str) or not isinstance(text, str)
                           for item, text in value.items())):
                raise ValueError("Skill metadata.metadata must map strings to strings.")
            for item, text in value.items():
                _text_bytes(item)
                _text_bytes(text)
        else:
            _text_bytes(value)
    _text_bytes(instructions)
    header = yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False)
    document = "---\n" + header + "---\n\n" + instructions
    if len(_text_bytes(document)) > MAX_SKILL_BYTES:
        raise ValueError("SKILL.md exceeds its byte limit.")
    return document


def _resource_limit(path: str) -> int:
    relative = _relative_path(path)
    if (len(path) > 240 or any(ord(char) < 32 or ord(char) == 127 for char in path)
            or any(part != part.strip() or part.endswith(".") for part in relative.parts)
            or any(char in path for char in '<>"|?*')):
        raise ValueError("Skill resource paths contain unsupported characters or are too long.")
    if path == "SKILL.md":
        return MAX_SKILL_BYTES
    if path == "loghawk.yaml":
        return MAX_CAPABILITY_BYTES
    if (len(relative.parts) == 2 and relative.parts[0] == "references"
            and relative.suffix == ".md" and relative.stem):
        return MAX_REFERENCE_BYTES
    raise ValueError("Only SKILL.md, loghawk.yaml and direct references/*.md files are supported.")


def validate_package(category: str, name: str, resources: dict[str, str]) -> dict:
    """Validate bounded package text and return file-specific readiness results.

    Unsafe resource shapes, paths and byte limits raise ValueError. Missing or
    invalid required content remains a bounded DRAFT with actionable file errors.
    No resources are written and no skill instructions or tasks are executed.
    """
    if not isinstance(category, str) or category not in _CATEGORIES:
        raise ValueError("Skill category must be investigation, raw_log_correlation or remediation.")
    _name(name)
    if not isinstance(resources, dict) or len(resources) > MAX_REFERENCES + 2:
        raise ValueError("Skill resources must be a bounded object of file paths and text.")

    rows = []
    seen = set()
    total = 0
    reference_count = 0
    for path, content in resources.items():
        maximum = _resource_limit(path)
        folded = path.casefold()
        if folded in seen:
            raise ValueError("Skill resource paths cannot contain case-insensitive duplicates.")
        seen.add(folded)
        raw = _text_bytes(content)
        if len(raw) > maximum:
            raise ValueError("Skill resource exceeds its byte limit: " + path)
        total += len(raw)
        if total > MAX_SNAPSHOT_BYTES:
            raise ValueError("Authored skill package exceeds 64 KiB.")
        if path.startswith("references/"):
            reference_count += 1
        rows.append({"path": path, "bytes": len(raw),
                     "sha256": sha256(raw).hexdigest(), "errors": []})
    if reference_count > MAX_REFERENCES:
        raise ValueError("Skill has too many reference documents.")

    errors = []

    def add_error(row, message):
        row["errors"].append(message)
        errors.append({"path": row["path"], "message": message})

    if "SKILL.md" not in resources:
        row = {"path": "SKILL.md", "bytes": 0, "sha256": None, "errors": []}
        rows.append(row)
        add_error(row, "SKILL.md is required.")
    for row in sorted(rows, key=lambda item: item["path"]):
        path = row["path"]
        if path not in resources:
            continue
        content = resources[path]
        try:
            if path == "SKILL.md":
                parse_document(name, content)
            elif path == "loghawk.yaml":
                if category != "investigation":
                    raise ValueError("loghawk.yaml capabilities apply only to Investigation skills.")
                parse_capability_document(name, content)
            elif not content.strip():
                raise ValueError("Reference instructions cannot be empty.")
        except ValueError as exc:
            add_error(row, str(exc))

    encoded = json.dumps({"format_version": 1, "category": category,
                          "name": name, "resources": resources},
                         ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "status": "DRAFT" if errors else "READY",
        "category": category,
        "total_bytes": total,
        "content_sha256": sha256(encoded.encode("utf-8")).hexdigest(),
        "errors": errors,
        "files": sorted(rows, key=lambda item: item["path"]),
        "limits": limits(),
    }


def inspect_package(category, name, resources):
    """Inspect bounded authored text for form editing without changing resources."""
    validation = validate_package(category, name, resources)
    form = None
    if "SKILL.md" not in resources:
        form = {"metadata": {"name": name, "description": ""}, "instructions": ""}
    else:
        lines = resources["SKILL.md"].splitlines(keepends=True)
        end = (next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
               if lines and lines[0].strip() == "---" else None)
        if end is not None:
            header = "".join(lines[1:end])
            if len(header.encode("utf-8")) <= 8192:
                try:
                    metadata = yaml.load(header, Loader=_SkillYamlLoader)
                except yaml.YAMLError:
                    metadata = None
                if isinstance(metadata, dict) and all(
                    (isinstance(value, dict) and all(isinstance(v, str) for v in value.values()))
                    if key == "metadata" else isinstance(value, str)
                    for key, value in metadata.items()
                ):
                    form = {"metadata": metadata, "instructions": "".join(lines[end + 1:])}
    capabilities = None
    capabilities_editable = "loghawk.yaml" not in resources
    if "loghawk.yaml" in resources and category == "investigation":
        try:
            capabilities = parse_capability_document(name, resources["loghawk.yaml"])["declaration"]
            capabilities_editable = True
        except ValueError:
            pass
    return {"validation": validation, "form": form, "capabilities": capabilities,
            "capabilities_editable": capabilities_editable}
