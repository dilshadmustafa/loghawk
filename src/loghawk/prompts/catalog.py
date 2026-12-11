"""Catalog and validate prompt collections without modifying packaged prompts."""
from copy import deepcopy
from hashlib import sha256
from importlib.resources import files
import json

from loghawk.prompts.promptsetbuiltin.loader import load_prompt

BUILTIN_ID = "promptsetbuiltin"
BUILTIN_NAME = "PromptSetBuiltin"


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(prompts):
    return sha256(encode({"format_version": 1, "prompts": prompts}).encode("utf-8")).hexdigest()


def limits():
    # Import lazily: merely reading this module does not initialize configuration.
    from loghawk import config
    return {"max_prompt_bytes": config.LH_PROMPTSET_MAX_PROMPT_BYTES,
            "max_collection_bytes": config.LH_PROMPTSET_MAX_COLLECTION_BYTES}


def prompt_catalog():
    data = json.loads(files("loghawk.prompts.promptsetbuiltin").joinpath("catalog.json").read_text(encoding="utf-8"))
    if data.get("format_version") != 1 or data.get("name") != BUILTIN_NAME:
        raise ValueError("Unsupported built-in prompt catalog.")
    entries = data.get("prompts")
    if not isinstance(entries, list) or not entries:
        raise ValueError("The built-in prompt catalog is empty.")
    paths = [entry.get("path") for entry in entries]
    if any(not isinstance(path, str) or not path for path in paths) or len(paths) != len(set(paths)):
        raise ValueError("The built-in prompt catalog contains invalid or duplicate paths.")
    return deepcopy(data)


def builtin_collection():
    return {entry["path"]: load_prompt(entry["path"]) for entry in prompt_catalog()["prompts"]}


def validate_collection(prompts):
    """Reject unsafe shape/size; save incomplete authored content as a draft."""
    if not isinstance(prompts, dict) or any(not isinstance(key, str) for key in prompts):
        raise ValueError("Prompt content must be an object mapping catalog paths to text.")
    entries = prompt_catalog()["prompts"]
    expected = {entry["path"] for entry in entries}
    unknown = sorted(set(prompts) - expected)
    if unknown:
        raise ValueError("Unknown prompt path(s): " + ", ".join(unknown[:10]))
    bounds = limits()
    sizes = {}
    for path, text in prompts.items():
        if not isinstance(text, str):
            raise ValueError(f"Prompt {path} must contain text.")
        if "\x00" in text:
            raise ValueError(f"Prompt {path} contains a NUL character.")
        try:
            size = len(text.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise ValueError(f"Prompt {path} is not valid UTF-8 text.") from exc
        if size > bounds["max_prompt_bytes"]:
            raise ValueError(f"Prompt {path} contains {size} UTF-8 bytes; "
                             f"configured limit is {bounds['max_prompt_bytes']} bytes.")
        sizes[path] = size
    total = sum(sizes.values())
    if total > bounds["max_collection_bytes"]:
        raise ValueError(f"Prompt collection contains {total} UTF-8 bytes; "
                         f"configured limit is {bounds['max_collection_bytes']} bytes.")
    errors, rows = [], []
    for entry in entries:
        path = entry["path"]
        text = prompts.get(path)
        issues = []
        if text is None:
            issues.append("Required prompt is missing.")
        elif not text.strip():
            issues.append("Required prompt is blank.")
        else:
            markers = entry.get("required_markers", [])
            for marker in markers:
                if text.count(marker) != 1:
                    issues.append(f"Required marker {marker} must occur exactly once.")
            if not issues and markers and [text.index(marker) for marker in markers] != sorted(text.index(marker) for marker in markers):
                issues.append("Required prompt markers must follow the catalog order.")
        for message in issues:
            errors.append({"path": path, "message": message})
        rows.append({"path": path, "bytes": sizes.get(path, 0), "errors": issues,
                     "sha256": sha256(text.encode("utf-8")).hexdigest() if text is not None else None})
    return {"status": "DRAFT" if errors else "READY", "errors": errors,
            "prompts": rows, "total_bytes": total, "limits": bounds}
