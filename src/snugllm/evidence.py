"""Evidence classification (NN-03, R-16). Every reported value carries one."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum


class Evidence(str, Enum):
    THEORETICAL = "theoretical"   # exact arithmetic from shapes/config or a physical bound
    HEURISTIC = "heuristic"       # rule of thumb / literature prior
    CALIBRATION = "calibration"   # derived from running the model on calibration data
    MEASURED = "measured"         # measured on a disposable experiment with held-out data
    VERIFIED = "verified"         # re-measured on the final exported checkpoint
    UNKNOWN = "unknown"


class Confidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


def confidence_for(evidence: Evidence) -> Confidence:
    return {
        Evidence.VERIFIED: Confidence.HIGH,
        Evidence.MEASURED: Confidence.HIGH,
        Evidence.CALIBRATION: Confidence.MEDIUM,
        Evidence.HEURISTIC: Confidence.LOW,
    }.get(evidence, Confidence.UNKNOWN)


@dataclass
class Labelled:
    value: object
    evidence: Evidence
    note: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["evidence"] = self.evidence.value
        return d


def labelled(value, evidence: Evidence, note: str = "") -> dict:
    if value is None:
        evidence = Evidence.UNKNOWN
    return Labelled(value, evidence, note).to_dict()
