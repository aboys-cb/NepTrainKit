"""Registry of validation protocols.

Adding a property (elastic, phonon, magnetic order ...) means writing one
``ValidationProtocol`` subclass and calling :func:`register` for it.
"""

from __future__ import annotations

from .base import (
    FIXED_GEOMETRY,
    MODEL_RELAXED,
    Evaluation,
    Issue,
    Metric,
    ModelCapabilities,
    ValidationProtocol,
    read_frames,
)
from .efv import EnergyForceVirialProtocol
from .eos import EquationOfStateProtocol
from .diagnostic import DiagnosticProtocol
from .response import ReferenceResponseProtocol

_REGISTRY: dict[str, ValidationProtocol] = {}


def register(protocol: ValidationProtocol) -> ValidationProtocol:
    if not protocol.kind:
        raise ValueError("A protocol needs a kind.")
    _REGISTRY[protocol.kind] = protocol
    return protocol


def get_protocol(kind: str, *, analysis=None) -> ValidationProtocol:
    if kind == 'response':
        return ReferenceResponseProtocol(analysis)
    try:
        return _REGISTRY[kind]
    except KeyError:
        raise ValueError(f"Unknown validation protocol: {kind}") from None


def protocols() -> list[ValidationProtocol]:
    return list(_REGISTRY.values())


def detect_protocol(frames) -> list[tuple[float, ValidationProtocol]]:
    """All protocols ranked by how well ``frames`` match them, best first."""
    ranked = [(protocol.detect(frames), protocol) for protocol in _REGISTRY.values()]
    return sorted((item for item in ranked if item[0] > 0), key=lambda item: -item[0])


register(EnergyForceVirialProtocol())
register(EquationOfStateProtocol())
register(DiagnosticProtocol())
register(ReferenceResponseProtocol())


def protocol_for_set(benchmark):
    return get_protocol(benchmark['protocol'], analysis=(benchmark.get('source_ref') or {}).get('analysis'))


def headline_metrics_for_set(benchmark, protocol=None):
    """Only offer comparisons supported by this reference's labels or EOS fit."""
    protocol = protocol or protocol_for_set(benchmark)
    metrics = protocol.headline_metrics()
    summary = benchmark.get("summary") or {}
    if protocol.kind == "eos" and "v0" not in (summary.get("fit") or {}):
        return tuple(metric for metric in metrics if metric.key == "shape_rmse")
    if protocol.kind == "efv" or (protocol.kind == "response" and protocol.spec.mode == "slices"):
        counts = summary.get("label_counts")
        if counts:
            quantities = {key for key, count in counts.items() if count["components"]}
        else:
            # Legacy accuracy sets required energy; force and virial coverage was recorded separately.
            quantities = {"energy"}
            if summary.get("has_forces"):
                quantities.add("force")
            if summary.get("has_virials"):
                quantities.add("virial")
        available = tuple(metric for metric in metrics if metric.key.removesuffix("_rmse") in quantities)
        return available or metrics
    return metrics

__all__ = [
    "FIXED_GEOMETRY",
    "MODEL_RELAXED",
    "Evaluation",
    "Issue",
    "Metric",
    "ModelCapabilities",
    "ValidationProtocol",
    "detect_protocol",
    "get_protocol",
    "headline_metrics_for_set",
    "protocols",
    "read_frames",
    "register",
]
