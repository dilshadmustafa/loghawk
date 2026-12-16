"""Read cataloged instruction packages without granting execution permissions."""

from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path, PurePosixPath
import re

import yaml

from loghawk import config

from .capabilities import validate_capability_declaration

MAX_SELECTED_SKILLS = config.LH_SKILLS_MAX_SELECTED
MAX_SKILL_BYTES = 24 * 1024
MAX_REFERENCE_BYTES = 16 * 1024
MAX_CAPABILITY_BYTES = 8 * 1024
MAX_SNAPSHOT_BYTES = 64 * 1024
MAX_CATALOG_BYTES = 16 * 1024
MAX_CATALOG_SKILLS = 100
MAX_REFERENCES = 64
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_COLLECTIONS = {
    "investigation": "loghawk.skills.skillsbuiltin.investigation",
    "raw_log_correlation": "loghawk.skills.skillsbuiltin.raw_log_correlation",
    "remediation": "loghawk.skills.skillsbuiltin.remediation",
}


def _collection_root(category):
    if not isinstance(category, str) or category not in _COLLECTIONS:
        raise ValueError("Skill category must be investigation, raw_log_correlation or remediation.")
    return files(_COLLECTIONS[category])


class _SkillYamlLoader(yaml.SafeLoader):
    """Safe YAML with string mapping keys, no aliases and no duplicate keys."""

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise yaml.YAMLError("YAML aliases are not supported in skill metadata.")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        if not isinstance(node, yaml.MappingNode):
            raise yaml.YAMLError("Skill metadata requires a YAML mapping.")
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in mapping:
                raise yaml.YAMLError("Skill metadata keys must be unique strings.")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _name(value):
    if not isinstance(value, str) or len(value) > 64 or not _NAME.fullmatch(value):
        raise ValueError("Skill names must be 1-64 lowercase letters/digits with single separating hyphens.")
    return value


def _relative_path(value):
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or any(part in {"", ".", ".."} for part in value.split("/"))
            or PurePosixPath(value).is_absolute()):
        raise ValueError("Skill resource paths must be relative and cannot traverse directories.")
    return PurePosixPath(value)


def _read(resource, maximum, *, boundary):
    # Filesystem installations must not follow links outside the package boundary.
    if isinstance(resource, Path) and isinstance(boundary, Path):
        if not resource.resolve().is_relative_to(boundary.resolve()):
            raise ValueError("Skill resource resolves outside its package boundary.")
    try:
        with resource.open("rb") as stream:
            raw = stream.read(maximum + 1)
    except (OSError, FileNotFoundError) as exc:
        raise ValueError("A cataloged skill resource is unavailable.") from exc
    if len(raw) > maximum:
        raise ValueError("Skill resource exceeds its byte limit.")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Skill resources must be UTF-8 text.") from exc
    return text, len(raw)


def _catalog_names(category="investigation"):
    base = _collection_root(category)
    text, _ = _read(base.joinpath("catalog.json"), MAX_CATALOG_BYTES, boundary=base)
    try:
        catalog = json.loads(text)
    except ValueError as exc:
        raise ValueError("The skill catalog must contain valid JSON.") from exc
    if (not isinstance(catalog, dict) or type(catalog.get("format_version")) is not int
            or catalog["format_version"] != 1 or not isinstance(catalog.get("skills"), list)
            or len(catalog["skills"]) > MAX_CATALOG_SKILLS):
        raise ValueError("Unsupported or oversized skill catalog.")
    names = [_name(name) for name in catalog["skills"]]
    if len(set(names)) != len(names):
        raise ValueError("The skill catalog contains duplicate names.")
    return names


def _skill_root(name, category="investigation"):
    base = _collection_root(category)
    root = base.joinpath("packages", _name(name))
    if isinstance(root, Path) and isinstance(base, Path):
        if not root.resolve().is_relative_to(base.resolve()):
            raise ValueError("Skill directory resolves outside the bundled package.")
    return root


def _document(name, category="investigation"):
    root = _skill_root(name, category)
    text, size = _read(root.joinpath("SKILL.md"), MAX_SKILL_BYTES, boundary=root)
    return parse_document(name, text), size


def parse_document(name, text):
    """Parse bounded skill text without reading a directory."""
    _name(name)
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ValueError("SKILL.md must start with YAML frontmatter delimited by ---.")
    end = next((index for index in range(1, len(lines)) if lines[index].strip() == "---"), None)
    if end is None:
        raise ValueError("SKILL.md frontmatter has no closing delimiter.")
    header = "".join(lines[1:end])
    if len(header.encode("utf-8")) > 8192:
        raise ValueError("Skill YAML metadata exceeds 8 KiB.")
    try:
        metadata = yaml.load(header, Loader=_SkillYamlLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Skill YAML metadata is invalid: " + name) from exc
    if not isinstance(metadata, dict) or metadata.get("name") != name:
        raise ValueError("Skill metadata name must match its cataloged directory.")
    description = metadata.get("description")
    if not isinstance(description, str) or not description.strip() or len(description) > 1024:
        raise ValueError("Skill description must contain 1-1024 characters.")
    for field, limit in (("license", 1024), ("compatibility", 500), ("allowed-tools", 2048)):
        if field in metadata and (not isinstance(metadata[field], str) or len(metadata[field]) > limit):
            raise ValueError("Invalid skill metadata field: " + field)
    extra = metadata.get("metadata", {})
    if not isinstance(extra, dict) or any(not isinstance(value, str) for value in extra.values()):
        raise ValueError("Skill metadata.metadata must map strings to strings.")
    instructions = "".join(lines[end + 1:])
    if not instructions.strip():
        raise ValueError("Skill instructions cannot be empty.")
    source_hash = sha256(text.encode("utf-8")).hexdigest()
    version = extra.get("version", "sha256:" + source_hash)
    if not version.strip() or len(version) > 200:
        raise ValueError("Skill metadata.version must contain 1-200 characters when supplied.")
    return {
        "name": name, "description": description, "version": version,
        "metadata": metadata, "instructions": instructions,
        "content_sha256": sha256(instructions.encode("utf-8")).hexdigest(),
        "source_sha256": source_hash,
    }


def _capability_sidecar(name, category="investigation"):
    root = _skill_root(name, category)
    resource = root.joinpath("loghawk.yaml")
    if not resource.is_file():
        return None, 0
    text, size = _read(resource, MAX_CAPABILITY_BYTES, boundary=root)
    return parse_capability_document(name, text), size


def parse_capability_document(name, text):
    """Parse bounded capability text without reading a directory."""
    try:
        declaration = yaml.load(text, Loader=_SkillYamlLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Skill capability YAML is invalid: " + name) from exc
    return {"path": "loghawk.yaml", "content": text,
            "content_sha256": sha256(text.encode("utf-8")).hexdigest(),
            "declaration": validate_capability_declaration(declaration)}


def list_skills(*, category="investigation") -> list[dict]:
    """Return bounded, validated metadata; do not expose instructions or execute code."""
    result = []
    for name in _catalog_names(category):
        document, _ = _document(name, category)
        _capability_sidecar(name, category)  # Validate metadata without exposing its full content.
        result.append({key: document[key] for key in ("name", "description", "version")})
    return result


def snapshot_skills(names: list[str], *, category="investigation") -> dict:
    """Freeze selected instructions and all bounded direct Markdown references."""
    if not isinstance(names, list):
        raise ValueError("Selected skill names must be a list.")
    selected = list(dict.fromkeys(_name(name) for name in names))
    if len(selected) > MAX_SELECTED_SKILLS:
        raise ValueError(f"At most {MAX_SELECTED_SKILLS} skills can be selected per category.")
    if not isinstance(category, str) or category not in _COLLECTIONS:
        raise ValueError("Skill category must be investigation, raw_log_correlation or remediation.")
    snapshot = {"format_version": 1, "max_selected_skills": MAX_SELECTED_SKILLS, "skills": []}
    if category != "investigation":
        snapshot["category"] = category
    if not selected:
        return snapshot
    available = set(_catalog_names(category))
    if any(name not in available for name in selected):
        raise ValueError("Selected skill is not in the bundled catalog.")
    total = 0
    for name in selected:
        document, size = _document(name, category)
        sidecar, sidecar_size = _capability_sidecar(name, category)
        total += size + sidecar_size
        if sidecar is not None:
            document["capability_contract"] = sidecar["declaration"]
            document["capability_contract_source"] = {
                key: value for key, value in sidecar.items() if key != "declaration"}
        if total > MAX_SNAPSHOT_BYTES:
            raise ValueError("Captured skill content exceeds 64 KiB.")
        root = _skill_root(name, category)
        folder = root.joinpath("references")
        references = []
        if folder.is_dir():
            count = 0
            for resource in folder.iterdir():
                if not resource.name.endswith(".md") or not resource.is_file():
                    continue
                count += 1
                if count > MAX_REFERENCES:
                    raise ValueError("Skill has too many reference documents.")
                path = "references/" + resource.name
                _relative_path(path)
                content, size = _read(resource, MAX_REFERENCE_BYTES, boundary=root)
                total += size
                if total > MAX_SNAPSHOT_BYTES:
                    raise ValueError("Captured skill content exceeds 64 KiB.")
                references.append({"path": path, "content": content,
                                   "content_sha256": sha256(content.encode("utf-8")).hexdigest()})
        document["references"] = sorted(references, key=lambda item: item["path"])
        # Includes metadata, instructions and reference contents; independent of file ordering.
        encoded = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        document["package_sha256"] = sha256(encoded.encode("utf-8")).hexdigest()
        snapshot["skills"].append(document)
    return snapshot


def read_snapshot_reference(snapshot: dict, skill_name: str, reference_path: str) -> str:
    """Read an already-captured reference without reopening disk files."""
    if not isinstance(skill_name, str) or not skill_name:
        raise ValueError("Supply a captured Skill ID or an unambiguous legacy name.")
    path = _relative_path(reference_path)
    if len(path.parts) != 2 or path.parts[0] != "references" or path.suffix != ".md":
        raise ValueError("Only captured references/*.md documents can be loaded.")
    if (not isinstance(snapshot, dict) or type(snapshot.get("format_version")) is not int
            or snapshot["format_version"] not in {1, 2} or not isinstance(snapshot.get("skills"), list)):
        raise ValueError("Unsupported skill snapshot.")
    if snapshot.get("format_version") == 2:
        from .selection import verify_snapshot
        verify_snapshot(snapshot, snapshot.get("category"))
    matches = [item for item in snapshot["skills"] if isinstance(item, dict)
               and item.get("skill_id") == skill_name]
    if not matches:
        _name(skill_name)
        matches = [item for item in snapshot["skills"] if isinstance(item, dict) and item.get("name") == skill_name]
    if len(matches) > 1:
        raise ValueError("Skill name is ambiguous. Supply its captured Skill ID.")
    for document in matches:
        for reference in document.get("references", []):
            if not isinstance(reference, dict) or reference.get("path") != reference_path:
                continue
            content = reference.get("content")
            if (not isinstance(content, str) or len(content.encode("utf-8")) > MAX_REFERENCE_BYTES
                    or sha256(content.encode("utf-8")).hexdigest() != reference.get("content_sha256")):
                raise ValueError("Captured skill reference failed its size or hash check.")
            return content
    raise ValueError("Requested skill reference is not present in this request snapshot.")
