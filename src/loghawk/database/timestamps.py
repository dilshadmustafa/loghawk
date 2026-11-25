"""UTC timestamps shared by database writers and incident validation."""

from datetime import UTC, datetime


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def normalize_utc_interval(
    start: object,
    end: object,
    *,
    assume_naive_utc: bool = False,
) -> tuple[str, str]:
    """Validate an incident interval and store both instants in UTC."""

    def parse(value: object, label: str) -> datetime:
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(f"{label} must be a valid ISO-8601 timestamp.") from exc
        else:
            raise ValueError(f"{label} must be a valid ISO-8601 timestamp.")
        if parsed.utcoffset() is None:
            if not assume_naive_utc:
                raise ValueError(f"{label} must include a timezone offset (Z or +00:00).")
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)

    start_utc = parse(start, "Incident start time")
    end_utc = parse(end, "Incident end time")
    if end_utc < start_utc:
        raise ValueError("Incident end time must be at or after its start time.")
    return (
        start_utc.isoformat(timespec="microseconds"),
        end_utc.isoformat(timespec="microseconds"),
    )


def normalize_incident_evidence_window(details: dict) -> dict[str, str | bool]:
    """Normalize an optional half-open evidence interval without inferring one."""
    fields = ("evidence_start_time", "evidence_end_time", "evidence_end_exclusive")
    if not any(field in details for field in fields):
        return {}
    if not all(field in details for field in fields):
        raise ValueError(
            "Incident evidence window requires evidence_start_time, "
            "evidence_end_time, and evidence_end_exclusive."
        )

    exclusive = details["evidence_end_exclusive"]
    if exclusive is not True and not (
        isinstance(exclusive, str) and exclusive.strip().lower() == "true"
    ):
        raise ValueError("Incident evidence_end_exclusive must be true.")

    try:
        evidence_start, evidence_end = normalize_utc_interval(
            details["evidence_start_time"], details["evidence_end_time"]
        )
    except ValueError as exc:
        raise ValueError(f"Invalid incident evidence window: {exc}") from exc
    if evidence_start == evidence_end:
        raise ValueError("Incident evidence end time must be after its start time.")

    incident_start, incident_end = normalize_utc_interval(
        details.get("start_time"), details.get("end_time")
    )
    if evidence_start > incident_start or evidence_end <= incident_end:
        raise ValueError(
            "Incident evidence window must contain its start and end timestamps "
            "within [evidence_start_time, evidence_end_time)."
        )
    return {
        "evidence_start_time": evidence_start,
        "evidence_end_time": evidence_end,
        "evidence_end_exclusive": True,
    }
