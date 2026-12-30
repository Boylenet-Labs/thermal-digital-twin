"""Fail-closed numerical guards, clearance disclaimers, and strict JSON helpers.

Every simulated value produced by this package is strictly offline and MUST carry
``SIMULATED_OFFLINE_NO_LIVE_CLEARANCE``. Simulation outputs NEVER grant live
electrical or thermal clearance, and the 85.0 C hardware stop ceiling can NEVER
be weakened.
"""

from __future__ import annotations

import json
import math
from typing import Any

SIMULATION_LABEL: str = "SIMULATED_OFFLINE_NO_LIVE_CLEARANCE"
HARD_STOP_CEILING_C: float = 85.0
FRESHNESS_ABORT_CEILING_S: float = 240.0
ELECTRICAL_CLEARANCE_STATUS: str = "NOT_GRANTED"
LIVE_MUTATIONS: int = 0


class ThermalSafetyError(ValueError):
    """Raised when an input violates a physical or safety fail-closed guard."""


def require_finite(value: float, name: str) -> float:
    """Validate that ``value`` is a finite real number (rejects bool, NaN, +/-inf, overflow)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ThermalSafetyError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ThermalSafetyError(f"{name} overflows finite float range") from exc
    if not math.isfinite(val):
        raise ThermalSafetyError(f"{name} must be finite, got {value!r}")
    return val


def require_positive(value: float, name: str) -> float:
    """Validate that ``value`` is strictly positive and finite."""
    val = require_finite(value, name)
    if val <= 0.0:
        raise ThermalSafetyError(f"{name} must be strictly positive (> 0), got {val!r}")
    return val


def require_non_negative(value: float, name: str) -> float:
    """Validate that ``value`` is finite and non-negative (>= 0)."""
    val = require_finite(value, name)
    if val < 0.0:
        raise ThermalSafetyError(f"{name} must be non-negative (>= 0), got {val!r}")
    return val


def require_rpm(rpm: float, name: str = "rpm") -> float:
    """Validate fan speed RPM fail-closed: zero, negative, or non-finite RPM raises.

    Zero or negative RPM represents a stalled/failed fan or corrupted tachometer
    reading and must fail closed rather than silently clamping.
    """
    val = require_finite(rpm, name)
    if val <= 0.0:
        raise ThermalSafetyError(
            f"{name} must be strictly positive (zero/negative RPM indicates fan stall fault; "
            f"fail-closed), got {val!r}"
        )
    return val


def require_hard_stop_ceiling(hard_stop_c: float) -> float:
    """Enforce that no gate configuration may weaken the 85.0 C hard thermal ceiling."""
    val = require_positive(hard_stop_c, "hard_stop_c")
    if val > HARD_STOP_CEILING_C:
        raise ThermalSafetyError(
            f"hard_stop_c={val:.2f} C exceeds immutable hardware ceiling "
            f"{HARD_STOP_CEILING_C:.1f} C; weakening the 85 C ceiling is forbidden"
        )
    return val


def require_freshness_abort_ceiling(freshness_abort_s: float) -> float:
    """Enforce that no configuration may weaken the 240.0 s telemetry freshness abort ceiling."""
    val = require_positive(freshness_abort_s, "freshness_abort_s")
    if val > FRESHNESS_ABORT_CEILING_S:
        raise ThermalSafetyError(
            f"freshness_abort_s={val:.2f} s exceeds immutable freshness ceiling "
            f"{FRESHNESS_ABORT_CEILING_S:.1f} s; weakening the 240 s freshness abort is forbidden"
        )
    return val


def tag_simulated(payload: dict[str, Any]) -> dict[str, Any]:
    """Attach mandatory offline-simulation non-clearance provenance tag to a dict."""
    tagged = dict(payload)
    tagged["simulation_provenance"] = SIMULATION_LABEL
    tagged["live_clearance_granted"] = False
    return tagged


def dumps_strict_json(obj: Any, *, indent: int = 2) -> str:
    """Serialize to deterministic strict JSON (rejects NaN/Infinity fail-closed)."""
    return json.dumps(obj, indent=indent, allow_nan=False) + "\n"
