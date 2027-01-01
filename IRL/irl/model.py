"""Evidence, reasoning records and policy contracts."""
from dataclasses import dataclass, field, asdict
from enum import Enum
from hashlib import sha256
from datetime import datetime, timezone
import json
from typing import Any, Protocol
from .syntax import IRLError

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

def utcnow():
    return datetime.now(timezone.utc).isoformat()

class Status(str, Enum):
    PROPOSED = "PROPOSED"
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INCONCLUSIVE = "INCONCLUSIVE"

class Policy(str, Enum):
    MANUAL = "manual"
    AI_ASSISTED = "ai_assisted"
    AUTO_APPROVED = "auto_approved"

@dataclass(frozen=True)
class Evidence:
    id: str
    source: str
    kind: str
    collected_at: str
    payload_json: str
    sha256: str
    incident: str | None = None
    audit_id: str | None = None
    parents: tuple[str, ...] = ()

    @classmethod
    def make(cls, id, source, value, kind="JSON", incident=None, audit_id=None, parents=()):
        raw = canonical(value)
        return cls(id, source, kind, utcnow(), raw, sha256(raw.encode()).hexdigest(), incident, audit_id, tuple(parents))

    @property
    def payload(self):
        return json.loads(self.payload_json)

    def verify(self):
        return sha256(self.payload_json.encode()).hexdigest() == self.sha256

    def export(self):
        result = asdict(self)
        result["payload"] = self.payload
        del result["payload_json"]
        return result

@dataclass
class Hypothesis:
    name: str
    claim: str
    status: Status = Status.PROPOSED
    supporting: list[str] = field(default_factory=list)
    contradicting: list[str] = field(default_factory=list)
    explanation: str = ""

@dataclass
class Finding:
    claim: str
    evidence_references: list[str] = field(default_factory=list)
    uncertainty: str = ""
    # Derived data is kept separate from original evidence.
    data: Any = None

@dataclass(frozen=True)
class Collector:
    name: str
    policy: Policy
    enabled: bool = True
    approved: bool = True
    description: str = ""

class Backend(Protocol):
    """Host must independently enforce its execution policy."""
    def initial_evidence(self, name: str) -> Any: ...
    def collectors(self) -> list[Collector]: ...
    def collect(self, name: str, args: dict, scope: dict) -> Any: ...
    def skill(self, name: str) -> str: ...

class Reasoner(Protocol):
    """Structured return contracts; reasoner cannot invoke collectors."""
    def propose(self, evidence: list[Evidence], objective: str, skills: dict) -> list[Hypothesis]: ...
    def evaluate(self, hypothesis: Hypothesis, evidence: list[Evidence], skills: dict) -> Hypothesis: ...
    def reason(self, question: str, evidence: list[Evidence], skills: dict) -> Finding: ...

class PolicyError(IRLError):
    pass
