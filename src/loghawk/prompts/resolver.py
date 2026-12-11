"""Resolve exact request-scoped prompts, retaining legacy packaged behavior."""
from hashlib import sha256

from loghawk.prompts.promptsetbuiltin.loader import load_prompt as _builtin_prompt
from loghawk.prompts import catalog


def load_prompt(name: str, snapshot: dict | None = None) -> str:
    if snapshot is None:
        return _builtin_prompt(name)
    item = snapshot.get("prompts", {}).get(name)
    if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
        raise ValueError(f"Saved Prompt Set is missing required prompt {name}; no built-in prompt was substituted.")
    if item.get("name") != name or item.get("sha256") != sha256(item["text"].encode("utf-8")).hexdigest():
        raise ValueError(f"Saved Prompt Set integrity check failed for {name}.")
    return item["text"]


def prompt_snapshot(name: str, snapshot: dict | None = None) -> dict:
    text = load_prompt(name, snapshot)
    return {"name": name, "sha256": sha256(text.encode("utf-8")).hexdigest(), "text": text}


def verify_snapshot(snapshot: dict) -> dict:
    """Check saved integrity without applying today's authoring limits/catalog."""
    if not isinstance(snapshot, dict) or snapshot.get("format_version") != 1 or not isinstance(snapshot.get("prompts"), dict):
        raise ValueError("Saved Prompt Set snapshot is invalid.")
    if not snapshot["prompts"]:
        raise ValueError("Saved Prompt Set snapshot is empty.")
    texts = {name: load_prompt(name, snapshot) for name in snapshot["prompts"]}
    if catalog.digest(texts) != snapshot.get("content_sha256"):
        raise ValueError("Saved Prompt Set collection integrity check failed.")
    return snapshot


def metadata(snapshot: dict) -> dict:
    return {key: snapshot[key] for key in (
        "id", "name", "revision_id", "revision_number", "content_sha256",
        "source_request_id", "captured_at", "builtin",
    )}
