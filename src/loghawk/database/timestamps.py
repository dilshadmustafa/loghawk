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
