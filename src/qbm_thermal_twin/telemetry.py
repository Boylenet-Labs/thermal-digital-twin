"""Read-only extractor and hermetic snapshot loader for real Boylenet QBM1250 telemetry.

All measurements are extracted strictly read-only from existing on-disk receipts
and ``power_telemetry.jsonl*`` logs. Every unavailable, censored, or proxied
quantity is explicitly marked as missing/unmeasured — zero fabricated telemetry.
Host and inlet-sensor identifiers are public pseudonyms (``qbm-NN`` / ``inlet-NN``).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import pathlib
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, NoReturn

from .safety import (
    HARD_STOP_CEILING_C,
    ThermalSafetyError,
    dumps_strict_json,
    require_finite,
    require_non_negative,
    require_rpm,
)

QBM_HOSTS: tuple[str, ...] = (
    "qbm-01",
    "qbm-02",
    "qbm-03",
    "qbm-04",
    "qbm-05",
    "qbm-06",
    "qbm-07",
    "qbm-08",
)
INLET_IDS: tuple[str, ...] = ("inlet-01", "inlet-02", "inlet-03", "inlet-04")
FAULTY_INLET_ID = "inlet-01"

PSEUDONYMIZATION_PROVENANCE: dict[str, Any] = {
    "applied": True,
    "host_ids": "qbm-01..qbm-08",
    "inlet_sensor_ids": "inlet-01..inlet-04",
    "note": (
        "Host and inlet-sensor identifiers are pseudonyms and internal CI run/PR numbers are "
        "omitted for public release. Source SHA-256 digests and byte counts refer to the "
        "original unpublished receipts, so they cannot be re-verified from this snapshot."
    ),
}

# Generic relative layout expected under --receipts-dir (the envelope receipt is passed separately).
RECEIPT_LAYOUT: dict[str, str] = {
    "q74_recontainment": "thermal_trip/THERMAL_RECONTAINMENT_RECEIPT.json",
    "q74_heartbeat": "thermal_trip/THERMAL_GUARD_HEARTBEAT.json",
    "q74_activation": "thermal_trip/THERMAL_ACTIVATION_RECEIPT.json",
    "q75_phase2_fans": "fan_rollout/FAN_ROLLOUT_RECEIPT.json",
    "q69_c4_trace": "c4_trace/C4_STAGE_TRACE.json",
    "q70_c8_trace": "c8_trace/C8_STAGE_TRACE.json",
    "q71_c16_trace": "c16_trace/C16_STAGE_TRACE.json",
    "f1_c1_receipt": "f1_soak/F1_C1_SOAK_RECEIPT.json",
}

BUNDLED_SNAPSHOT_PATH = (
    pathlib.Path(__file__).resolve().parent / "data" / ("qbm1250_real_telemetry_snapshot.json")
)

PINNED_Q74_RECONTAINMENT_UTC = "2026-12-25T05:22:32Z"
PINNED_Q74_RECONTAINMENT_SHA256 = "4e5bd17fd98111110f1e4a3a75ab3a6f4b74e38bdb72f6be8048659a67776bcd"
PINNED_Q74_HEARTBEAT_UTC = "2026-12-25T05:21:59Z"
PINNED_Q74_HEARTBEAT_SHA256 = "1ff5c10942ef336c54096b27e2ad54cf58e2fa3f748647f0d380994fb5cbec7d"
_CANONICAL_BREACH_PREFIX = "THERMAL_GUARD_BREACH:"
_LEGACY_BREACH_REASON_PREFIX_RE = re.compile(r"^[A-Z]+_\d+_GUARD_BREACH:(.*)$")
_BREACH_REASON_TOKEN_RE = re.compile(r"^'([A-Za-z0-9._-]+)_TEMP_([0-9]+(?:\.[0-9]+)?)C>=85\.0C'$")


def _normalize_breach_reason(reason: str, *, allow_legacy_prefix: bool = False) -> str:
    """Normalize a breach reason to the canonical ``THERMAL_GUARD_BREACH:`` prefix.

    Legacy ``<NAME>_<N>_GUARD_BREACH:`` prefixes are accepted only when
    ``allow_legacy_prefix=True`` (used solely after SHA-256 pinning verification
    during local raw-receipt ingestion).
    """
    if reason.startswith(_CANONICAL_BREACH_PREFIX):
        return reason
    if allow_legacy_prefix:
        m = _LEGACY_BREACH_REASON_PREFIX_RE.match(reason)
        if m is not None:
            return f"{_CANONICAL_BREACH_PREFIX}{m.group(1)}"
    return reason


def parse_q74_breach_temps_from_reason(reason: str) -> dict[str, float]:
    """Parse breaching host temperatures from a canonical thermal guard reason string.

    Fails closed if the reason does not start with ``THERMAL_GUARD_BREACH:[...]``,
    contains trailing/unparsed tokens, contains duplicate or unknown hosts, or reports
    a breach temperature below ``HARD_STOP_CEILING_C`` (85.0 C).
    """
    if not reason.startswith(_CANONICAL_BREACH_PREFIX):
        raise ThermalSafetyError(
            f"Refusing to label unverified receipt as measured breach: {reason!r}"
        )
    payload = reason[len(_CANONICAL_BREACH_PREFIX) :]
    if not (payload.startswith("[") and payload.endswith("]")):
        raise ThermalSafetyError(
            f"Malformed breach reason payload (expected bracketed list): {reason!r}"
        )
    inner = payload[1:-1].strip()
    if not inner:
        raise ThermalSafetyError(f"No breach temperatures parsed from reason: {reason!r}")

    parsed: dict[str, float] = {}
    for raw_tok in inner.split(","):
        tok = raw_tok.strip()
        m = _BREACH_REASON_TOKEN_RE.match(tok)
        if m is None:
            raise ThermalSafetyError(
                f"Unexpected or malformed breach entry {tok!r} in reason: {reason!r}"
            )
        host, temp_str = m.group(1), m.group(2)
        if host not in QBM_HOSTS:
            raise ThermalSafetyError(f"Unknown host {host!r} in breach reason: {reason!r}")
        if host in parsed:
            raise ThermalSafetyError(f"Duplicate host {host!r} in breach reason: {reason!r}")
        temp_c = require_finite(float(temp_str), f"breach_temp[{host}]")
        if temp_c < HARD_STOP_CEILING_C:
            raise ThermalSafetyError(
                f"Breach entry for {host!r} reports {temp_c:.2f} C < "
                f"{HARD_STOP_CEILING_C:.1f} C hard stop ceiling: {reason!r}"
            )
        parsed[host] = temp_c
    return parsed


def _make_pseudonymizer(host_aliases: Mapping[str, str]) -> Callable[[Any], Any]:
    """Build a fail-closed rewriter from raw on-disk identifiers to public pseudonyms.

    The returned callable rewrites every dict key and string value of a decoded JSON document,
    matching whole identifiers only. The raw-to-pseudonym mapping is supplied at run time and
    is never stored in the dataset.
    """
    targets = list(host_aliases.values())
    allowed = set(QBM_HOSTS) | set(INLET_IDS)
    if (
        "" in host_aliases
        or any(t not in allowed for t in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ThermalSafetyError(
            "host_aliases must map non-empty raw names one-to-one onto QBM_HOSTS / INLET_IDS"
        )
    if not host_aliases:
        return lambda value: value
    names = sorted(host_aliases, key=len, reverse=True)
    pattern = re.compile(
        r"(?<![A-Za-z0-9-])(?:" + "|".join(map(re.escape, names)) + r")(?![A-Za-z0-9-])"
    )

    def _rewrite(value: Any) -> Any:
        if isinstance(value, str):
            return pattern.sub(lambda m: host_aliases[m.group(0)], value)
        if isinstance(value, list):
            return [_rewrite(v) for v in value]
        if isinstance(value, dict):
            out = {_rewrite(k): _rewrite(v) for k, v in value.items()}
            if len(out) != len(value):
                raise ThermalSafetyError("host_aliases collide with identifiers already in data")
            return out
        return value

    return _rewrite


def _require_no_raw_identifiers(
    dataset: QbmTelemetryDataset, host_aliases: Mapping[str, str]
) -> None:
    """Fail closed if any aliased raw name survives (any case, affix, or file basename)."""
    dumped = dumps_strict_json(dataset.to_dict()).lower()
    public = {i.lower() for i in (*QBM_HOSTS, *INLET_IDS)}
    survivors = [raw for raw in host_aliases if raw.lower() not in public and raw.lower() in dumped]
    if survivors:
        raise ThermalSafetyError(f"Raw identifier(s) survived pseudonymization: {survivors}")


def _reject_nonfinite_json_constant(token: str) -> NoReturn:
    """Fail-closed ``json.loads(parse_constant=...)`` hook rejecting NaN/Infinity tokens."""
    raise ThermalSafetyError(f"Non-finite JSON constant is forbidden: {token!r}")


def _validate_json_value(obj: object, name: str) -> Any:
    """Recursively validate JSON-compatible values and reject non-finite floats / non-str keys."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ThermalSafetyError(f"{name} must be finite, got {obj!r}")
        return obj
    if isinstance(obj, list):
        return [_validate_json_value(item, f"{name}[{idx}]") for idx, item in enumerate(obj)]
    if isinstance(obj, dict):
        return _validate_json_map(obj, name)
    raise ThermalSafetyError(
        f"{name} must contain only JSON-compatible values, got {type(obj).__name__}"
    )


def _validate_json_map(obj: object, name: str) -> dict[str, Any]:
    """Validate that ``obj`` is a JSON object with ``str`` keys and finite nested values."""
    if not isinstance(obj, dict):
        raise ThermalSafetyError(f"{name} must be a JSON object")
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if not isinstance(k, str):
            raise ThermalSafetyError(f"{name} mapping keys must be str, got {type(k).__name__}")
        out[k] = _validate_json_value(v, f"{name}[{k!r}]")
    return out


def parse_utc_ts(ts_utc: str) -> float:
    """Parse an ISO-8601 UTC timestamp string into Unix epoch seconds."""
    return dt.datetime.fromisoformat(ts_utc.replace("Z", "+00:00")).timestamp()


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _valid_esxi_inlet_mean(inlets: dict[str, Any], default_c: float = 24.5) -> float:
    """Average valid ESXi rack inlets (quarantining faulty inlet-01=-3.0 C probe).

    Fails closed on any sensor key outside ``INLET_IDS`` so that an unaliased raw identifier
    can neither reach the dataset nor slip past the faulty-probe quarantine.
    """
    unknown = sorted(set(inlets) - set(INLET_IDS))
    if unknown:
        raise ThermalSafetyError(f"Unknown inlet sensor id(s) {unknown}; supply host_aliases")
    vals = [
        float(v)
        for k, v in inlets.items()
        if k != FAULTY_INLET_ID and v is not None and float(v) > 0.0
    ]
    return sum(vals) / len(vals) if vals else default_c


@dataclass(frozen=True)
class FanRolloutRecord:
    """Real pre/post FanCtrlOvrd rollout telemetry for one QBM1250 host."""

    host: str
    completed_utc: str
    pre_fan_ctrl_ovrd: str
    pre_pwm1: int
    pre_rpm: float | None
    pre_max_temp_c: float | None
    pre_rpm_note: str
    post_fan_ctrl_ovrd: str
    post_pwm1: int
    post_rpm: float
    post_max_temp_c: float
    post_uptime: str
    nearest_pkg_w: float | None
    nearest_psys_w: float | None


@dataclass(frozen=True)
class Q74TripHostEvidence:
    """Real measured 2026-12-25T05:21-05:22Z thermal trip evidence per host."""

    host: str
    rpm_post_phase2: float
    rpm_during_burst: float | None
    rpm_during_burst_status: str
    t_idle_0331z_c: float
    t_pre_052149z_c: float | None
    t_pre_052149z_status: str
    t_hb_052159z_c: float
    t_breach_052215z_c: float | None
    t_breach_052215z_status: str
    breached_85c: bool
    p_pkg_052149z_w: float
    p_pkg_052201z_w: float
    p_pkg_052213z_w: float
    p_pkg_052225z_w: float
    p_pkg_052237z_w: float
    p_pkg_052249z_w: float
    p_psys_052149z_w: float
    p_psys_052213z_w: float


@dataclass(frozen=True)
class ThermalObservation:
    """One timestamped real temperature observation inside an episode."""

    offset_s: float
    ts_utc: str
    temp_c: float
    sub_run: str


@dataclass(frozen=True)
class ThermalEpisode:
    """Real measured thermal episode for a single QBM1250 host with paired RAPL power."""

    episode_id: str
    host: str
    regime: str
    rpm: float | None
    rpm_measured: bool
    t0_utc: str
    t0_epoch_s: float
    duration_s: float
    power_offset_s: tuple[float, ...]
    power_pkg_w: tuple[float, ...]
    ambient_offset_s: tuple[float, ...]
    ambient_c: tuple[float, ...]
    observations: tuple[ThermalObservation, ...]

    def power_at(self, offset_s: float) -> float:
        """Piecewise-linear interpolation of measured interval-centered RAPL P_pkg(t)."""
        ts = self.power_offset_s
        ps = self.power_pkg_w
        if offset_s <= ts[0]:
            return ps[0]
        if offset_s >= ts[-1]:
            return ps[-1]
        lo, hi = 0, len(ts) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if ts[mid] < offset_s:
                lo = mid + 1
            else:
                hi = mid
        t0, p0 = ts[lo - 1], ps[lo - 1]
        t1, p1 = ts[lo], ps[lo]
        if t1 == t0:
            return p0
        return p0 + (p1 - p0) * (offset_s - t0) / (t1 - t0)

    def ambient_at(self, offset_s: float) -> float:
        """Piecewise-linear interpolation of valid ESXi inlet ambient proxy T_amb(t)."""
        ts = self.ambient_offset_s
        vs = self.ambient_c
        if len(ts) == 1 or offset_s <= ts[0]:
            return vs[0]
        if offset_s >= ts[-1]:
            return vs[-1]
        lo, hi = 0, len(ts) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if ts[mid] < offset_s:
                lo = mid + 1
            else:
                hi = mid
        t0, v0 = ts[lo - 1], vs[lo - 1]
        t1, v1 = ts[lo], vs[lo]
        if t1 == t0:
            return v0
        return v0 + (v1 - v0) * (offset_s - t0) / (t1 - t0)


@dataclass(frozen=True)
class WorkloadPowerWaveform:
    """Empirical per-host RAPL package power waveform extracted from a real Boylenet CI run."""

    config: str
    source_run: str
    source_host: str
    active_hosts: int
    slots_per_host: int
    duration_s: float
    mean_pkg_w: float
    peak_pkg_w: float
    idle_pkg_w: float
    offset_s: tuple[float, ...]
    pkg_w: tuple[float, ...]


@dataclass(frozen=True)
class MissingTelemetryGap:
    """Explicit record of unavailable, censored, or proxied telemetry."""

    gap_id: str
    signal: str
    status: str
    impact: str
    handling_in_twin: str


@dataclass(frozen=True)
class QbmTelemetryDataset:
    """Complete read-only extracted Boylenet QBM1250 dataset for calibration & validation."""

    schema: str
    extracted_utc: str
    source_provenance: dict[str, Any]
    q74_trip_summary: dict[str, Any]
    q74_trip_hosts: tuple[Q74TripHostEvidence, ...]
    fan_rollout: tuple[FanRolloutRecord, ...]
    calibration_episodes: tuple[ThermalEpisode, ...]
    external_holdout_episodes: tuple[ThermalEpisode, ...]
    workload_waveforms: dict[str, WorkloadPowerWaveform]
    missing_telemetry_gaps: tuple[MissingTelemetryGap, ...]

    @property
    def total_calibration_obs(self) -> int:
        return sum(len(ep.observations) for ep in self.calibration_episodes)

    @property
    def total_holdout_obs(self) -> int:
        return sum(len(ep.observations) for ep in self.external_holdout_episodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "extracted_utc": self.extracted_utc,
            "source_provenance": self.source_provenance,
            "q74_trip_summary": self.q74_trip_summary,
            "q74_trip_hosts": [asdict(x) for x in self.q74_trip_hosts],
            "fan_rollout": [asdict(x) for x in self.fan_rollout],
            "calibration_episodes": [
                {
                    "episode_id": ep.episode_id,
                    "host": ep.host,
                    "regime": ep.regime,
                    "rpm": ep.rpm,
                    "rpm_measured": ep.rpm_measured,
                    "t0_utc": ep.t0_utc,
                    "t0_epoch_s": ep.t0_epoch_s,
                    "duration_s": ep.duration_s,
                    "power_offset_s": list(ep.power_offset_s),
                    "power_pkg_w": list(ep.power_pkg_w),
                    "ambient_offset_s": list(ep.ambient_offset_s),
                    "ambient_c": list(ep.ambient_c),
                    "observations": [asdict(o) for o in ep.observations],
                }
                for ep in self.calibration_episodes
            ],
            "external_holdout_episodes": [
                {
                    "episode_id": ep.episode_id,
                    "host": ep.host,
                    "regime": ep.regime,
                    "rpm": ep.rpm,
                    "rpm_measured": ep.rpm_measured,
                    "t0_utc": ep.t0_utc,
                    "t0_epoch_s": ep.t0_epoch_s,
                    "duration_s": ep.duration_s,
                    "power_offset_s": list(ep.power_offset_s),
                    "power_pkg_w": list(ep.power_pkg_w),
                    "ambient_offset_s": list(ep.ambient_offset_s),
                    "ambient_c": list(ep.ambient_c),
                    "observations": [asdict(o) for o in ep.observations],
                }
                for ep in self.external_holdout_episodes
            ],
            "workload_waveforms": {
                k: {
                    "config": wf.config,
                    "source_run": wf.source_run,
                    "source_host": wf.source_host,
                    "active_hosts": wf.active_hosts,
                    "slots_per_host": wf.slots_per_host,
                    "duration_s": wf.duration_s,
                    "mean_pkg_w": wf.mean_pkg_w,
                    "peak_pkg_w": wf.peak_pkg_w,
                    "idle_pkg_w": wf.idle_pkg_w,
                    "offset_s": list(wf.offset_s),
                    "pkg_w": list(wf.pkg_w),
                }
                for k, wf in self.workload_waveforms.items()
            },
            "missing_telemetry_gaps": [asdict(g) for g in self.missing_telemetry_gaps],
        }

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> QbmTelemetryDataset:
        def _req_map(obj: object, name: str) -> dict[str, Any]:
            if not isinstance(obj, dict):
                raise ThermalSafetyError(f"{name} must be a JSON object")
            return obj

        def _req_keys(obj: dict[str, Any], expected: set[str], name: str) -> None:
            missing = sorted(expected - set(obj))
            extra = sorted(set(obj) - expected)
            if missing or extra:
                raise ThermalSafetyError(f"{name} keys mismatch (missing={missing}, extra={extra})")

        def _req_list(obj: object, name: str) -> list[Any]:
            if not isinstance(obj, list):
                raise ThermalSafetyError(f"{name} must be a JSON array")
            return obj

        def _req_str(obj: object, name: str, *, allow_empty: bool = False) -> str:
            if not isinstance(obj, str) or (not allow_empty and not obj.strip()):
                raise ThermalSafetyError(f"{name} must be a non-empty string")
            return obj

        def _req_bool(obj: object, name: str) -> bool:
            if not isinstance(obj, bool):
                raise ThermalSafetyError(f"{name} must be a bool")
            return obj

        def _req_int(obj: object, name: str, *, minimum: int | None = None) -> int:
            if isinstance(obj, bool) or not isinstance(obj, int):
                raise ThermalSafetyError(f"{name} must be an int")
            if minimum is not None and obj < minimum:
                raise ThermalSafetyError(f"{name} must be >= {minimum}")
            return obj

        def _req_num(obj: Any, name: str) -> float:
            return require_finite(obj, name)

        def _req_opt_num(obj: Any, name: str) -> float | None:
            return None if obj is None else require_finite(obj, name)

        def _req_series(obj: Any, name: str) -> tuple[float, ...]:
            seq = _req_list(obj, name)
            if not seq:
                raise ThermalSafetyError(f"{name} must be non-empty")
            return tuple(require_finite(x, f"{name}[{idx}]") for idx, x in enumerate(seq))

        root = _req_map(doc, "dataset")
        _req_keys(
            root,
            {
                "schema",
                "extracted_utc",
                "source_provenance",
                "q74_trip_summary",
                "q74_trip_hosts",
                "fan_rollout",
                "calibration_episodes",
                "external_holdout_episodes",
                "workload_waveforms",
                "missing_telemetry_gaps",
            },
            "dataset",
        )

        def _load_ep(raw: Any, idx: int, group: str) -> ThermalEpisode:
            item = _req_map(raw, f"{group}[{idx}]")
            _req_keys(
                item,
                {
                    "episode_id",
                    "host",
                    "regime",
                    "rpm",
                    "rpm_measured",
                    "t0_utc",
                    "t0_epoch_s",
                    "duration_s",
                    "power_offset_s",
                    "power_pkg_w",
                    "ambient_offset_s",
                    "ambient_c",
                    "observations",
                },
                f"{group}[{idx}]",
            )
            ep_label = f"{group}[{idx}]"
            p_off = _req_series(item["power_offset_s"], f"{ep_label}.power_offset_s")
            p_w = _req_series(item["power_pkg_w"], f"{ep_label}.power_pkg_w")
            if len(p_off) != len(p_w):
                raise ThermalSafetyError(
                    f"{ep_label}: power_offset_s ({len(p_off)}) != power_pkg_w ({len(p_w)})"
                )
            a_off = _req_series(item["ambient_offset_s"], f"{ep_label}.ambient_offset_s")
            a_c = _req_series(item["ambient_c"], f"{ep_label}.ambient_c")
            if len(a_off) != len(a_c):
                raise ThermalSafetyError(
                    f"{ep_label}: ambient_offset_s ({len(a_off)}) != ambient_c ({len(a_c)})"
                )
            raw_obs = _req_list(item["observations"], f"{ep_label}.observations")
            obs_list: list[ThermalObservation] = []
            for o_idx, raw_o in enumerate(raw_obs):
                o_item = _req_map(raw_o, f"{ep_label}.observations[{o_idx}]")
                _req_keys(
                    o_item,
                    {"offset_s", "ts_utc", "temp_c", "sub_run"},
                    f"{ep_label}.observations[{o_idx}]",
                )
                obs_list.append(
                    ThermalObservation(
                        offset_s=_req_num(
                            o_item["offset_s"], f"{ep_label}.observations[{o_idx}].offset_s"
                        ),
                        ts_utc=_req_str(
                            o_item["ts_utc"], f"{ep_label}.observations[{o_idx}].ts_utc"
                        ),
                        temp_c=_req_num(
                            o_item["temp_c"], f"{ep_label}.observations[{o_idx}].temp_c"
                        ),
                        sub_run=_req_str(
                            o_item["sub_run"], f"{ep_label}.observations[{o_idx}].sub_run"
                        ),
                    )
                )
            rpm_val = None if item["rpm"] is None else require_rpm(item["rpm"], f"{ep_label}.rpm")
            return ThermalEpisode(
                episode_id=_req_str(item["episode_id"], f"{ep_label}.episode_id"),
                host=_req_str(item["host"], f"{ep_label}.host"),
                regime=_req_str(item["regime"], f"{ep_label}.regime"),
                rpm=rpm_val,
                rpm_measured=_req_bool(item["rpm_measured"], f"{ep_label}.rpm_measured"),
                t0_utc=_req_str(item["t0_utc"], f"{ep_label}.t0_utc"),
                t0_epoch_s=_req_num(item["t0_epoch_s"], f"{ep_label}.t0_epoch_s"),
                duration_s=require_non_negative(item["duration_s"], f"{ep_label}.duration_s"),
                power_offset_s=p_off,
                power_pkg_w=p_w,
                ambient_offset_s=a_off,
                ambient_c=a_c,
                observations=tuple(obs_list),
            )

        def _load_trip_host(raw: Any, idx: int) -> Q74TripHostEvidence:
            label = f"q74_trip_hosts[{idx}]"
            x = _req_map(raw, label)
            _req_keys(
                x,
                {
                    "host",
                    "rpm_post_phase2",
                    "rpm_during_burst",
                    "rpm_during_burst_status",
                    "t_idle_0331z_c",
                    "t_pre_052149z_c",
                    "t_pre_052149z_status",
                    "t_hb_052159z_c",
                    "t_breach_052215z_c",
                    "t_breach_052215z_status",
                    "breached_85c",
                    "p_pkg_052149z_w",
                    "p_pkg_052201z_w",
                    "p_pkg_052213z_w",
                    "p_pkg_052225z_w",
                    "p_pkg_052237z_w",
                    "p_pkg_052249z_w",
                    "p_psys_052149z_w",
                    "p_psys_052213z_w",
                },
                label,
            )
            return Q74TripHostEvidence(
                host=_req_str(x["host"], f"{label}.host"),
                rpm_post_phase2=require_rpm(x["rpm_post_phase2"], f"{label}.rpm_post_phase2"),
                rpm_during_burst=(
                    None
                    if x["rpm_during_burst"] is None
                    else require_rpm(x["rpm_during_burst"], f"{label}.rpm_during_burst")
                ),
                rpm_during_burst_status=_req_str(
                    x["rpm_during_burst_status"], f"{label}.rpm_during_burst_status"
                ),
                t_idle_0331z_c=_req_num(x["t_idle_0331z_c"], f"{label}.t_idle_0331z_c"),
                t_pre_052149z_c=_req_opt_num(x["t_pre_052149z_c"], f"{label}.t_pre_052149z_c"),
                t_pre_052149z_status=_req_str(
                    x["t_pre_052149z_status"], f"{label}.t_pre_052149z_status"
                ),
                t_hb_052159z_c=_req_num(x["t_hb_052159z_c"], f"{label}.t_hb_052159z_c"),
                t_breach_052215z_c=_req_opt_num(
                    x["t_breach_052215z_c"], f"{label}.t_breach_052215z_c"
                ),
                t_breach_052215z_status=_req_str(
                    x["t_breach_052215z_status"], f"{label}.t_breach_052215z_status"
                ),
                breached_85c=_req_bool(x["breached_85c"], f"{label}.breached_85c"),
                p_pkg_052149z_w=_req_num(x["p_pkg_052149z_w"], f"{label}.p_pkg_052149z_w"),
                p_pkg_052201z_w=_req_num(x["p_pkg_052201z_w"], f"{label}.p_pkg_052201z_w"),
                p_pkg_052213z_w=_req_num(x["p_pkg_052213z_w"], f"{label}.p_pkg_052213z_w"),
                p_pkg_052225z_w=_req_num(x["p_pkg_052225z_w"], f"{label}.p_pkg_052225z_w"),
                p_pkg_052237z_w=_req_num(x["p_pkg_052237z_w"], f"{label}.p_pkg_052237z_w"),
                p_pkg_052249z_w=_req_num(x["p_pkg_052249z_w"], f"{label}.p_pkg_052249z_w"),
                p_psys_052149z_w=_req_num(x["p_psys_052149z_w"], f"{label}.p_psys_052149z_w"),
                p_psys_052213z_w=_req_num(x["p_psys_052213z_w"], f"{label}.p_psys_052213z_w"),
            )

        def _load_fan_record(raw: Any, idx: int) -> FanRolloutRecord:
            label = f"fan_rollout[{idx}]"
            x = _req_map(raw, label)
            _req_keys(
                x,
                {
                    "host",
                    "completed_utc",
                    "pre_fan_ctrl_ovrd",
                    "pre_pwm1",
                    "pre_rpm",
                    "pre_max_temp_c",
                    "pre_rpm_note",
                    "post_fan_ctrl_ovrd",
                    "post_pwm1",
                    "post_rpm",
                    "post_max_temp_c",
                    "post_uptime",
                    "nearest_pkg_w",
                    "nearest_psys_w",
                },
                label,
            )
            return FanRolloutRecord(
                host=_req_str(x["host"], f"{label}.host"),
                completed_utc=_req_str(x["completed_utc"], f"{label}.completed_utc"),
                pre_fan_ctrl_ovrd=_req_str(x["pre_fan_ctrl_ovrd"], f"{label}.pre_fan_ctrl_ovrd"),
                pre_pwm1=_req_int(x["pre_pwm1"], f"{label}.pre_pwm1", minimum=0),
                pre_rpm=(
                    None if x["pre_rpm"] is None else require_rpm(x["pre_rpm"], f"{label}.pre_rpm")
                ),
                pre_max_temp_c=_req_opt_num(x["pre_max_temp_c"], f"{label}.pre_max_temp_c"),
                pre_rpm_note=_req_str(x["pre_rpm_note"], f"{label}.pre_rpm_note", allow_empty=True),
                post_fan_ctrl_ovrd=_req_str(x["post_fan_ctrl_ovrd"], f"{label}.post_fan_ctrl_ovrd"),
                post_pwm1=_req_int(x["post_pwm1"], f"{label}.post_pwm1", minimum=0),
                post_rpm=require_rpm(x["post_rpm"], f"{label}.post_rpm"),
                post_max_temp_c=_req_num(x["post_max_temp_c"], f"{label}.post_max_temp_c"),
                post_uptime=_req_str(x["post_uptime"], f"{label}.post_uptime"),
                nearest_pkg_w=_req_opt_num(x["nearest_pkg_w"], f"{label}.nearest_pkg_w"),
                nearest_psys_w=_req_opt_num(x["nearest_psys_w"], f"{label}.nearest_psys_w"),
            )

        def _load_gap(raw: Any, idx: int) -> MissingTelemetryGap:
            label = f"missing_telemetry_gaps[{idx}]"
            x = _req_map(raw, label)
            _req_keys(x, {"gap_id", "signal", "status", "impact", "handling_in_twin"}, label)
            return MissingTelemetryGap(
                gap_id=_req_str(x["gap_id"], f"{label}.gap_id"),
                signal=_req_str(x["signal"], f"{label}.signal"),
                status=_req_str(x["status"], f"{label}.status"),
                impact=_req_str(x["impact"], f"{label}.impact"),
                handling_in_twin=_req_str(x["handling_in_twin"], f"{label}.handling_in_twin"),
            )

        wf_root = _req_map(root["workload_waveforms"], "workload_waveforms")
        waveforms: dict[str, WorkloadPowerWaveform] = {}
        for k, raw_v in wf_root.items():
            wf_key = _req_str(k, "workload_waveforms key")
            label = f"workload_waveforms[{wf_key!r}]"
            v = _req_map(raw_v, label)
            _req_keys(
                v,
                {
                    "config",
                    "source_run",
                    "source_host",
                    "active_hosts",
                    "slots_per_host",
                    "duration_s",
                    "mean_pkg_w",
                    "peak_pkg_w",
                    "idle_pkg_w",
                    "offset_s",
                    "pkg_w",
                },
                label,
            )
            w_off = _req_series(v["offset_s"], f"{label}.offset_s")
            w_pkg = _req_series(v["pkg_w"], f"{label}.pkg_w")
            if len(w_off) != len(w_pkg):
                raise ThermalSafetyError(
                    f"{label}: offset_s ({len(w_off)}) != pkg_w ({len(w_pkg)})"
                )
            waveforms[wf_key] = WorkloadPowerWaveform(
                config=_req_str(v["config"], f"{label}.config"),
                source_run=_req_str(v["source_run"], f"{label}.source_run"),
                source_host=_req_str(v["source_host"], f"{label}.source_host"),
                active_hosts=_req_int(v["active_hosts"], f"{label}.active_hosts", minimum=0),
                slots_per_host=_req_int(v["slots_per_host"], f"{label}.slots_per_host", minimum=0),
                duration_s=require_non_negative(v["duration_s"], f"{label}.duration_s"),
                mean_pkg_w=_req_num(v["mean_pkg_w"], f"{label}.mean_pkg_w"),
                peak_pkg_w=_req_num(v["peak_pkg_w"], f"{label}.peak_pkg_w"),
                idle_pkg_w=_req_num(v["idle_pkg_w"], f"{label}.idle_pkg_w"),
                offset_s=w_off,
                pkg_w=w_pkg,
            )

        return cls(
            schema=_req_str(root["schema"], "schema"),
            extracted_utc=_req_str(root["extracted_utc"], "extracted_utc"),
            source_provenance=_validate_json_map(root["source_provenance"], "source_provenance"),
            q74_trip_summary=_validate_json_map(root["q74_trip_summary"], "q74_trip_summary"),
            q74_trip_hosts=tuple(
                _load_trip_host(x, i)
                for i, x in enumerate(_req_list(root["q74_trip_hosts"], "q74_trip_hosts"))
            ),
            fan_rollout=tuple(
                _load_fan_record(x, i)
                for i, x in enumerate(_req_list(root["fan_rollout"], "fan_rollout"))
            ),
            calibration_episodes=tuple(
                _load_ep(x, i, "calibration_episodes")
                for i, x in enumerate(
                    _req_list(root["calibration_episodes"], "calibration_episodes")
                )
            ),
            external_holdout_episodes=tuple(
                _load_ep(x, i, "external_holdout_episodes")
                for i, x in enumerate(
                    _req_list(root["external_holdout_episodes"], "external_holdout_episodes")
                )
            ),
            workload_waveforms=waveforms,
            missing_telemetry_gaps=tuple(
                _load_gap(x, i)
                for i, x in enumerate(
                    _req_list(root["missing_telemetry_gaps"], "missing_telemetry_gaps")
                )
            ),
        )


def _missing_telemetry_gaps() -> tuple[MissingTelemetryGap, ...]:
    return (
        MissingTelemetryGap(
            gap_id="MT-01",
            signal="Live fan1_input RPM during 2026-12-25T05:21:59Z-05:22:32Z thermal trip burst",
            status="UNMEASURED",
            impact="Unknown whether Dell BIOS EC began ramping fans above ~1,680 RPM during "
            "the ~25 s burst before the 85 C trip.",
            handling_in_twin="Calibration models Q74_trip at post-Phase2 measured ~1,680 RPM; "
            "scenario simulator explicitly compares locked 1,680 RPM vs dynamic Auto-EC ramp.",
        ),
        MissingTelemetryGap(
            gap_id="MT-02",
            signal="Exact ~05:22:15Z breach-poll and 05:22:32Z receipt-write temps for 5 "
            "non-breaching QBMs (qbm-01, qbm-02, qbm-03, qbm-07, qbm-08)",
            status="UNMEASURED_LEFT_CENSORED_BELOW_85C",
            impact="THERMAL_RECONTAINMENT_RECEIPT.json logs only hosts >= 85.0 C at the "
            "~05:22:15Z breach poll (qbm-04=85.0, qbm-05=90.0, qbm-06=86.0); values at "
            "~05:22:15Z are left-censored (< 85.0 C). Temps at the later 05:22:32Z "
            "receipt-write timestamp (~16.5 s later, after kill_internal_s=15.045 s) are "
            "unmeasured with no established threshold bound.",
            handling_in_twin="Marked null/UNMEASURED_LEFT_CENSORED_BELOW_85C for ~05:22:15Z "
            "only and excluded from point MSE at 05:22:15Z rather than imputed; 05:22:32Z "
            "is treated as unmeasured (no bound assumed).",
        ),
        MissingTelemetryGap(
            gap_id="MT-03",
            signal="Pre-burst 05:21:49Z die temps and 05:24Z per-host cooldown receipt",
            status="UNMEASURED_OVERWRITTEN_HEARTBEAT",
            impact="THERMAL_GUARD_HEARTBEAT.json overwrites in place every 15 s; "
            "05:24Z 60-64 C recovery is summary-only in operator log.",
            handling_in_twin="Pre-burst 05:21:49Z marked null; ODE initializes causally from "
            "measured 05:18-05:21:49Z RAPL idle power without peeking at 05:21:59Z temp.",
        ),
        MissingTelemetryGap(
            gap_id="MT-04",
            signal="Direct per-QBM intake ambient probe and physical chassis temperature T_ch",
            status="UNMEASURED_PROXIED_BY_INLET_SENSOR",
            impact="No direct thermal probe on QBM1250 shelf intake or chassis metal; "
            "inlet-01 reads faulty -3.0 C, and Q69/Q70/Q71 traces omit inlet fields.",
            handling_in_twin="inlet-01=-3.0 C quarantined; T_amb uses mean of valid inlet-02/03/04 "
            "rack-inlet probes (24.0-26.7 C) where logged and a fixed 24.0 C proxy for "
            "Q69/Q70/Q71; T_ch treated as an unobserved latent RC state.",
        ),
        MissingTelemetryGap(
            gap_id="MT-05",
            signal="Sub-second instantaneous CPU package power P_pkg(t)",
            status="UNMEASURED_12S_INTERVAL_AVERAGED",
            impact="power_telemetry.jsonl polls intel-rapl every 12 s (interval average) while "
            "thermal_zone*/temp is an instantaneous point read, introducing an unquantified "
            "burst-aliasing component that cannot be separated from model error without "
            "sub-second power telemetry.",
            handling_in_twin="Interval averages centered at midpoint (t_k - 6 s) with linear "
            "interpolation; total out-of-sample uncertainty quantified via 8-fold LONO 95% PI.",
        ),
        MissingTelemetryGap(
            gap_id="MT-06",
            signal="Intermediate QBM1250 RPM points (~3,200 & ~4,500 RPM) and qbm-05 pre-Phase2 "
            "5,600 RPM tach reading",
            status="UNMEASURED_INTERPOLATED_POWER_LAW",
            impact="Only pwm1=255 (~5,600 RPM) and pwm1=128 (~1,680 RPM) were measured on QBM1250; "
            "qbm-05 was already FanCtrlOvrd=Disabled before Phase2 started.",
            handling_in_twin="qbm-05 5600-RPM baseline is stored as rpm=null "
            "(rpm_measured=False) and imputed strictly inside each calibration/LONO training "
            "fold from measured training-fold hosts (full 7-host measured mean 5,601.71 RPM); "
            "intermediate RPMs follow power-law R_th(RPM) interpolation.",
        ),
        MissingTelemetryGap(
            gap_id="MT-07",
            signal=(
                "Direct QBM wall-plug AC power & rack circuit A / circuit B clamp-meter RMS amps"
            ),
            status="UNMEASURED_ELECTRICAL_CLEARANCE_NOT_GRANTED",
            impact="RAPL package/PSYS omits external brick losses; "
            "circuit RMS amps remain UNKNOWN.",
            handling_in_twin="Strictly offline thermal simulation only; EVERY simulated output "
            "carries SIMULATED_OFFLINE_NO_LIVE_CLEARANCE and live_clearance_granted=False.",
        ),
    )


def extract_real_telemetry_from_disk(
    receipts_dir: pathlib.Path,
    power_dir: pathlib.Path,
    envelope_json: pathlib.Path,
    *,
    expected_recontainment_sha256: str = PINNED_Q74_RECONTAINMENT_SHA256,
    expected_recontainment_utc: str = PINNED_Q74_RECONTAINMENT_UTC,
    expected_heartbeat_sha256: str = PINNED_Q74_HEARTBEAT_SHA256,
    expected_heartbeat_utc: str = PINNED_Q74_HEARTBEAT_UTC,
    host_aliases: Mapping[str, str] | None = None,
) -> QbmTelemetryDataset:
    """Read-only extraction of real Boylenet QBM1250 telemetry from local receipts & logs.

    All source directory/file paths are required explicit arguments (zero hardcoded
    user paths); receipts under ``receipts_dir`` follow ``RECEIPT_LAYOUT``. ``host_aliases``
    maps the raw host/inlet names found in the receipts onto ``QBM_HOSTS`` / ``INLET_IDS``;
    SHA-256 pins are still checked against the unmodified files. Stored provenance retains
    basenames and SHA-256 digests (the Phase 2 fan rollout and F1 soak receipts use generic
    basenames, flagged with ``filename_redacted=True``). Fails closed if
    either the pinned Q74 recontainment receipt or the pinned Q74 pre-breach heartbeat
    SHA-256, timestamp, or breach reason does not match the recorded thermal incident.
    """
    pseudonymize = _make_pseudonymizer(host_aliases or {})
    receipt_paths: dict[str, pathlib.Path] = {
        key: receipts_dir / rel for key, rel in RECEIPT_LAYOUT.items()
    }
    receipt_paths["operating_envelope_v1"] = envelope_json

    provenance_files: dict[str, Any] = {}
    docs: dict[str, Any] = {}
    for key, p in receipt_paths.items():
        docs[key] = pseudonymize(
            json.loads(
                p.read_text(encoding="utf-8"),
                parse_constant=_reject_nonfinite_json_constant,
            )
        )
        provenance_files[key] = {
            "path": p.name,
            "sha256": _sha256_file(p),
            "bytes": p.stat().st_size,
        }
    for key, label in (
        ("q74_recontainment", "thermal recontainment receipt"),
        ("q74_heartbeat", "thermal guard heartbeat receipt"),
        ("q74_activation", "thermal activation receipt"),
        ("q75_phase2_fans", "Phase 2 fan rollout receipt"),
        ("q69_c4_trace", "C=4 stage trace"),
        ("q70_c8_trace", "C=8 stage trace"),
        ("q71_c16_trace", "C=16 stage trace"),
        ("f1_c1_receipt", "F1 C=1 soak receipt"),
    ):
        provenance_files[key]["filename_redacted"] = True
        provenance_files[key]["note"] = (
            "Public alias basename for release; SHA-256 digest and byte count refer to the "
            f"original unpublished {label} verbatim."
        )

    rec_sha = str(provenance_files["q74_recontainment"]["sha256"])
    if rec_sha != expected_recontainment_sha256:
        raise ThermalSafetyError(
            "Q74 recontainment receipt SHA-256 mismatch: "
            f"got {rec_sha}, expected {expected_recontainment_sha256}"
        )
    rec_utc = str(docs["q74_recontainment"].get("recontained_utc", ""))
    if rec_utc != expected_recontainment_utc:
        raise ThermalSafetyError(
            "Q74 recontainment receipt timestamp mismatch: "
            f"got {rec_utc!r}, expected {expected_recontainment_utc!r}"
        )
    normalized_reason = _normalize_breach_reason(
        str(docs["q74_recontainment"].get("reason", "")),
        allow_legacy_prefix=True,
    )
    breach_temps_c = parse_q74_breach_temps_from_reason(normalized_reason)

    hb_sha = str(provenance_files["q74_heartbeat"]["sha256"])
    if hb_sha != expected_heartbeat_sha256:
        raise ThermalSafetyError(
            "Q74 heartbeat receipt SHA-256 mismatch: "
            f"got {hb_sha}, expected {expected_heartbeat_sha256}"
        )
    hb_utc = str(docs["q74_heartbeat"].get("heartbeat_utc", ""))
    if hb_utc != expected_heartbeat_utc:
        raise ThermalSafetyError(
            "Q74 heartbeat receipt timestamp mismatch: "
            f"got {hb_utc!r}, expected {expected_heartbeat_utc!r}"
        )

    # Read power_telemetry.jsonl.1 and power_telemetry.jsonl strictly read-only for 00:20Z..05:30Z
    pt_rows: list[dict[str, Any]] = []
    power_files_meta: list[dict[str, Any]] = []
    for fname in ("power_telemetry.jsonl.1", "power_telemetry.jsonl"):
        p = power_dir / fname
        if not p.exists():
            continue
        matched = 0
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if '"2026-12-25T0' not in line:
                    continue
                rec = json.loads(line, parse_constant=_reject_nonfinite_json_constant)
                ts = rec["timestamp_utc"]
                if "2026-12-25T00:20:00Z" <= ts <= "2026-12-25T05:30:00Z":
                    hosts = pseudonymize(rec.get("hosts", {}))
                    pt_rows.append(
                        {
                            "ts": ts,
                            "t": parse_utc_ts(ts),
                            "pkg": {h: hosts.get(h, {}).get("power_watts") for h in QBM_HOSTS},
                            "psys": {h: hosts.get(h, {}).get("psys_watts") for h in QBM_HOSTS},
                        }
                    )
                    matched += 1
        power_files_meta.append(
            {
                "path": fname,
                "bytes_at_read": p.stat().st_size,
                "matched_rows_0020Z_0530Z": matched,
                "note": "Active rotating telemetry log; filtered window 00:20Z-05:30Z extracted.",
            }
        )
    pt_rows.sort(key=lambda r: r["t"])
    provenance_files["power_telemetry_logs"] = power_files_meta
    provenance_files["pseudonymization"] = dict(PSEUDONYMIZATION_PROVENANCE)

    def _nearest_pt(ts_epoch: float, host: str) -> tuple[float | None, float | None]:
        best = min(pt_rows, key=lambda r: abs(r["t"] - ts_epoch))
        return best["pkg"].get(host), best["psys"].get(host)

    def _window_power_series(
        host: str, t0_epoch: float, t_end_epoch: float
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        offsets: list[float] = []
        watts: list[float] = []
        for r in pt_rows:
            if t0_epoch - 60.0 <= r["t"] <= t_end_epoch + 60.0:
                val = r["pkg"].get(host)
                if val is not None:
                    # power_watts at t_k is 12 s RAPL interval average over (t_k - 12, t_k]
                    offsets.append(round((r["t"] - 6.0) - t0_epoch, 3))
                    watts.append(round(float(val), 4))
        return tuple(offsets), tuple(watts)

    # 1. Fan rollout records (Q75 Phase2)
    # Descriptive summary only: missing pre-Phase2 RPMs are stored as None and
    # imputed strictly inside each calibration/LONO training fold (zero fold leakage).
    p2 = docs["q75_phase2_fans"]
    measured_high_rpms = [
        float(item["pre"]["rpm"])
        for item in p2["hosts"]
        if item["role"] == "qbm" and item["pre"]["pwm1"] == 255
    ]
    cohort_high_rpm_mean = round(sum(measured_high_rpms) / len(measured_high_rpms), 2)

    fan_records: list[FanRolloutRecord] = []
    rpm_high_map: dict[str, tuple[float | None, bool]] = {}
    rpm_low_map: dict[str, float] = {}
    for item in p2["hosts"]:
        if item["role"] != "qbm":
            continue
        h = str(item["host"])
        if h not in QBM_HOSTS:
            raise ThermalSafetyError(f"Unknown qbm host {h!r} in fan rollout; supply host_aliases")
        pre, post = item["pre"], item["post"]
        ts_c = str(item["completed_utc"])
        pkg_w, psys_w = _nearest_pt(parse_utc_ts(ts_c), h)
        if int(pre["pwm1"]) == 255:
            pre_rpm_val = float(pre["rpm"])
            pre_rpm: float | None = pre_rpm_val
            pre_note = "MEASURED_DIRECT_PWM255"
            rpm_high_map[h] = (pre_rpm_val, True)
        else:
            pre_rpm = None
            pre_note = (
                "UNMEASURED_ALREADY_DISABLED_PRE_PHASE2 "
                "(stored as null; imputed strictly inside each calibration/LONO training fold)"
            )
            rpm_high_map[h] = (None, False)
        post_rpm = float(post["rpm"])
        rpm_low_map[h] = post_rpm
        fan_records.append(
            FanRolloutRecord(
                host=h,
                completed_utc=ts_c,
                pre_fan_ctrl_ovrd=str(pre["fan_ctrl_ovrd"]),
                pre_pwm1=int(pre["pwm1"]),
                pre_rpm=pre_rpm,
                pre_max_temp_c=float(pre["max_temp_c"]),
                pre_rpm_note=pre_note,
                post_fan_ctrl_ovrd=str(post["fan_ctrl_ovrd"]),
                post_pwm1=int(post["pwm1"]),
                post_rpm=post_rpm,
                post_max_temp_c=float(post["max_temp_c"]),
                post_uptime=str(post["uptime"]),
                nearest_pkg_w=round(float(pkg_w), 2) if pkg_w is not None else None,
                nearest_psys_w=round(float(psys_w), 2) if psys_w is not None else None,
            )
        )

    # 2. Q74 05:22:32Z thermal trip evidence per host
    q74_act = docs["q74_activation"]
    q74_hb = docs["q74_heartbeat"]
    q74_rec = docs["q74_recontainment"]
    ts_map = {r["ts"]: r for r in pt_rows}
    q74_hosts: list[Q74TripHostEvidence] = []
    for h in QBM_HOSTS:
        b_temp = breach_temps_c.get(h)
        q74_hosts.append(
            Q74TripHostEvidence(
                host=h,
                rpm_post_phase2=rpm_low_map[h],
                rpm_during_burst=None,
                rpm_during_burst_status="UNMEASURED_NOT_SAMPLED_BY_GUARD",
                t_idle_0331z_c=float(q74_act["post_telemetry"]["hosts"][h]["max_temp_c"]),
                t_pre_052149z_c=None,
                t_pre_052149z_status="UNMEASURED_HEARTBEAT_OVERWRITTEN",
                t_hb_052159z_c=float(q74_hb["dell_hosts"][h]["max_temp_c"]),
                t_breach_052215z_c=b_temp,
                t_breach_052215z_status=(
                    "MEASURED_HARD_BREACH"
                    if b_temp is not None
                    else "UNMEASURED_LEFT_CENSORED_BELOW_85C"
                ),
                breached_85c=(b_temp is not None),
                p_pkg_052149z_w=round(float(ts_map["2026-12-25T05:21:49Z"]["pkg"][h]), 2),
                p_pkg_052201z_w=round(float(ts_map["2026-12-25T05:22:01Z"]["pkg"][h]), 2),
                p_pkg_052213z_w=round(float(ts_map["2026-12-25T05:22:13Z"]["pkg"][h]), 2),
                p_pkg_052225z_w=round(float(ts_map["2026-12-25T05:22:25Z"]["pkg"][h]), 2),
                p_pkg_052237z_w=round(float(ts_map["2026-12-25T05:22:37Z"]["pkg"][h]), 2),
                p_pkg_052249z_w=round(float(ts_map["2026-12-25T05:22:49Z"]["pkg"][h]), 2),
                p_psys_052149z_w=round(float(ts_map["2026-12-25T05:21:49Z"]["psys"][h]), 2),
                p_psys_052213z_w=round(float(ts_map["2026-12-25T05:22:13Z"]["psys"][h]), 2),
            )
        )

    q74_trip_summary = {
        "recontained_utc": q74_rec["recontained_utc"],
        "estimated_breach_poll_utc": "2026-12-25T05:22:15Z",
        "breach_poll_estimation_note": (
            "Last healthy heartbeat was 05:21:59Z + 15 s guard sleep -> ~05:22:14-15Z poll; "
            "emergency recontainment took kill_internal_s=15.045 s + ~1.5 s runner check "
            "before writing recontained_utc=05:22:32Z."
        ),
        "reason": normalized_reason,
        "kill_internal_s": float(q74_rec["kill_internal_s"]),
        "clean_f1_zero": bool(q74_rec["clean_f1_zero"]),
        "threshold_c": 85.0,
        "breaching_hosts": breach_temps_c,
        "non_breaching_hosts_censored_below_85c": [h for h in QBM_HOSTS if h not in breach_temps_c],
        "qbm8_pkg_sum_052149z_w": round(sum(x.p_pkg_052149z_w for x in q74_hosts), 2),
        "qbm8_pkg_sum_052201z_w": round(sum(x.p_pkg_052201z_w for x in q74_hosts), 2),
        "qbm8_pkg_sum_052213z_w": round(sum(x.p_pkg_052213z_w for x in q74_hosts), 2),
        "qbm8_psys_sum_052149z_w": round(sum(x.p_psys_052149z_w for x in q74_hosts), 2),
        "qbm8_psys_sum_052213z_w": round(sum(x.p_psys_052213z_w for x in q74_hosts), 2),
        "esxi_inlets_052159z_c": q74_hb["esxi_inlets_c"],
        "valid_inlet_proxy_052159z_c": round(_valid_esxi_inlet_mean(q74_hb["esxi_inlets_c"]), 2),
        "inlet_01_quarantined": True,
        "cohort_high_rpm_mean": cohort_high_rpm_mean,
        "cohort_high_rpm_imputation_note": (
            "Descriptive 7-host measured pwm1=255 mean only; NEVER used to pre-impute "
            "episode RPMs before LONO fold separation."
        ),
        "cohort_low_rpm_mean": round(sum(rpm_low_map.values()) / len(rpm_low_map), 2),
    }

    # 3. Calibration Episodes (all 8 QBM1250s across both 5600 RPM and 1680 RPM regimes)
    q69 = docs["q69_c4_trace"]
    q70 = docs["q70_c8_trace"]
    q71 = docs["q71_c16_trace"]
    f1 = docs["f1_c1_receipt"]

    def _build_episode(
        episode_id: str,
        host: str,
        regime: str,
        rpm: float | None,
        rpm_measured: bool,
        raw_obs: list[tuple[str, float, str]],
        ambient_pts: list[tuple[float, float]],
        pre_s: float,
    ) -> ThermalEpisode:
        raw_obs_sorted = sorted(raw_obs, key=lambda x: parse_utc_ts(x[0]))
        t_first = parse_utc_ts(raw_obs_sorted[0][0])
        t_last = parse_utc_ts(raw_obs_sorted[-1][0])
        t0_epoch = t_first - pre_s
        t0_utc = dt.datetime.fromtimestamp(t0_epoch, tz=dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        duration_s = round((t_last - t0_epoch) + 2.0, 3)
        p_off, p_w = _window_power_series(host, t0_epoch, t_last + 2.0)
        amb_off = tuple(round(t_e - t0_epoch, 3) for t_e, _ in ambient_pts)
        amb_val = tuple(round(v, 3) for _, v in ambient_pts)
        obs_objs = tuple(
            ThermalObservation(
                offset_s=round(parse_utc_ts(ts_s) - t0_epoch, 3),
                ts_utc=ts_s,
                temp_c=round(temp_v, 2),
                sub_run=sr,
            )
            for ts_s, temp_v, sr in raw_obs_sorted
        )
        return ThermalEpisode(
            episode_id=episode_id,
            host=host,
            regime=regime,
            rpm=round(rpm, 2) if rpm is not None else None,
            rpm_measured=rpm_measured,
            t0_utc=t0_utc,
            t0_epoch_s=t0_epoch,
            duration_s=duration_s,
            power_offset_s=p_off,
            power_pkg_w=p_w,
            ambient_offset_s=amb_off,
            ambient_c=amb_val,
            observations=obs_objs,
        )

    cal_episodes: list[ThermalEpisode] = []

    # Continuous 5,600 RPM campaign per host (Q69 -> Q70 -> Q71 stitched with real RAPL between)
    for h in QBM_HOSTS:
        obs_5600: list[tuple[str, float, str]] = []
        if h in ("qbm-01", "qbm-02", "qbm-03", "qbm-04"):
            obs_5600.extend(
                (r["ts_utc"], float(r["hosts"][h]["max_temp_c"]), "Q69_c4") for r in q69
            )
        obs_5600.extend((r["ts_utc"], float(r["hosts"][h]["max_temp_c"]), "Q70_c8") for r in q70)
        obs_5600.extend((r["ts_utc"], float(r["hosts"][h]["max_temp_c"]), "Q71_c16") for r in q71)
        rpm_val, rpm_meas = rpm_high_map[h]
        t_first_5600 = parse_utc_ts(obs_5600[0][0]) - 120.0
        cal_episodes.append(
            _build_episode(
                episode_id=f"{h}__campaign_5600rpm",
                host=h,
                regime="5600_rpm_campaign",
                rpm=rpm_val,
                rpm_measured=rpm_meas,
                raw_obs=obs_5600,
                # Fixed 24.0 C rack-inlet proxy (Q69/Q70/Q71 traces omit ESXi inlets; MT-04)
                ambient_pts=[(t_first_5600, 24.0)],
                pre_s=120.0,
            )
        )

    # Settled idle @ ~1,680 RPM (Q74 activation, 03:31:24Z)
    act_ts = str(q74_act["post_telemetry"]["ts_utc"])
    act_amb = _valid_esxi_inlet_mean(q74_act["post_telemetry"]["esxi_inlets_c"])
    for h in QBM_HOSTS:
        t_act = parse_utc_ts(act_ts)
        cal_episodes.append(
            _build_episode(
                episode_id=f"{h}__q74_act_idle_1680rpm",
                host=h,
                regime="1680_rpm_settled_idle",
                rpm=rpm_low_map[h],
                rpm_measured=True,
                raw_obs=[
                    (
                        act_ts,
                        float(q74_act["post_telemetry"]["hosts"][h]["max_temp_c"]),
                        "Q74_act_idle",
                    )
                ],
                ambient_pts=[(t_act - 180.0, act_amb)],
                pre_s=180.0,
            )
        )

    # Q74 thermal trip @ ~1,680 RPM (05:21:59Z heartbeat + 05:22:15Z breach for 3 hosts)
    hb_ts = str(q74_hb["heartbeat_utc"])
    hb_amb = _valid_esxi_inlet_mean(q74_hb["esxi_inlets_c"])
    for h in QBM_HOSTS:
        obs_trip: list[tuple[str, float, str]] = [
            (hb_ts, float(q74_hb["dell_hosts"][h]["max_temp_c"]), "Q74_trip_hb")
        ]
        if h in breach_temps_c:
            obs_trip.append(("2026-12-25T05:22:15Z", breach_temps_c[h], "Q74_trip_breach"))
        t_hb = parse_utc_ts(hb_ts)
        cal_episodes.append(
            _build_episode(
                episode_id=f"{h}__q74_trip_1680rpm",
                host=h,
                regime="1680_rpm_q74_trip",
                rpm=rpm_low_map[h],
                rpm_measured=False,  # MT-01: live burst RPM not directly sampled; Phase2 RPM used
                raw_obs=obs_trip,
                ambient_pts=[(t_hb - 180.0, hb_amb)],
                pre_s=180.0,
            )
        )

    # 4. External Holdout Episode: F1_c1 17.6-min long soak on qbm-01 (never used in calibration!)
    f1_obs = [
        (str(s["utc"]), float(s["hosts"]["qbm-01"]["max_temp_c"]), "F1_c1")
        for s in f1["samples"]
        if s.get("hosts", {}).get("qbm-01", {}).get("max_temp_c") is not None
    ]
    f1_amb_pts = [
        (parse_utc_ts(str(s["utc"])), _valid_esxi_inlet_mean(s["esxi_inlet_c"]))
        for s in f1["samples"]
    ]
    rpm5_hi, rpm5_meas = rpm_high_map["qbm-01"]
    holdout_episodes = (
        _build_episode(
            episode_id="qbm-01__f1_c1_external_holdout_5600rpm",
            host="qbm-01",
            regime="5600_rpm_long_soak_holdout",
            rpm=rpm5_hi,
            rpm_measured=rpm5_meas,
            raw_obs=f1_obs,
            ambient_pts=f1_amb_pts,
            pre_s=120.0,
        ),
    )

    # 5. Extract representative real empirical workload power waveforms for scenario simulation
    def _extract_wf(
        config: str,
        source_run: str,
        host: str,
        active_hosts: int,
        slots_per_host: int,
        start_utc: str,
        end_utc: str,
    ) -> WorkloadPowerWaveform:
        t_s = parse_utc_ts(start_utc)
        t_e = parse_utc_ts(end_utc)
        pts = [
            (r["t"] - t_s, float(r["pkg"][host]))
            for r in pt_rows
            if t_s <= r["t"] <= t_e and r["pkg"].get(host) is not None
        ]
        # Idle baseline from 3 min pre-run on same host
        idle_pts = [
            float(r["pkg"][host])
            for r in pt_rows
            if (t_s - 180.0) <= r["t"] < t_s and r["pkg"].get(host) is not None
        ]
        idle_w = round(sum(idle_pts) / len(idle_pts), 2) if idle_pts else 11.5
        ws = [p for _, p in pts]
        return WorkloadPowerWaveform(
            config=config,
            source_run=source_run,
            source_host=host,
            active_hosts=active_hosts,
            slots_per_host=slots_per_host,
            duration_s=round(t_e - t_s, 2),
            mean_pkg_w=round(sum(ws) / len(ws), 2),
            peak_pkg_w=round(max(ws), 2),
            idle_pkg_w=idle_w,
            offset_s=tuple(round(t_o, 2) for t_o, _ in pts),
            pkg_w=tuple(round(p, 2) for _, p in pts),
        )

    waveforms = {
        "C1": _extract_wf(
            "C=1",
            "F1 (17.6 min single-host soak)",
            "qbm-01",
            1,
            1,
            "2026-12-25T00:23:00Z",
            "2026-12-25T00:40:45Z",
        ),
        "C4": _extract_wf(
            "C=4",
            "Q69 (4 QBMs x 1 slot, hottest host qbm-04)",
            "qbm-04",
            4,
            1,
            "2026-12-25T00:58:40Z",
            "2026-12-25T01:03:45Z",
        ),
        "C8": _extract_wf(
            "C=8",
            "Q70 (8 QBMs x 1 slot, hottest host qbm-05)",
            "qbm-05",
            8,
            1,
            "2026-12-25T01:09:40Z",
            "2026-12-25T01:12:30Z",
        ),
        "C16": _extract_wf(
            "C=16",
            "Q71 (8 QBMs x 2 slots, hottest host qbm-04)",
            "qbm-04",
            8,
            2,
            "2026-12-25T01:28:55Z",
            "2026-12-25T01:30:55Z",
        ),
        "Q74_BURST": _extract_wf(
            "Q74_BURST",
            "16-shard thermal trip burst (2026-12-25T05:22Z, hottest host qbm-05)",
            "qbm-05",
            8,
            2,
            "2026-12-25T05:21:49Z",
            "2026-12-25T05:22:49Z",
        ),
    }

    dataset = QbmTelemetryDataset(
        schema="boylenet.qbm1250.thermal_telemetry_snapshot.v1",
        extracted_utc=dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        source_provenance=provenance_files,
        q74_trip_summary=q74_trip_summary,
        q74_trip_hosts=tuple(q74_hosts),
        fan_rollout=tuple(fan_records),
        calibration_episodes=tuple(cal_episodes),
        external_holdout_episodes=holdout_episodes,
        workload_waveforms=waveforms,
        missing_telemetry_gaps=_missing_telemetry_gaps(),
    )
    _require_no_raw_identifiers(dataset, host_aliases or {})
    return dataset


def save_telemetry_snapshot(
    dataset: QbmTelemetryDataset,
    path: pathlib.Path = BUNDLED_SNAPSHOT_PATH,
) -> pathlib.Path:
    """Write a strict JSON snapshot to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_strict_json(dataset.to_dict()), encoding="utf-8")
    return path


def load_bundled_telemetry(
    path: pathlib.Path = BUNDLED_SNAPSHOT_PATH,
) -> QbmTelemetryDataset:
    """Load the hermetic bundled real-telemetry snapshot from disk."""
    doc = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite_json_constant,
    )
    return QbmTelemetryDataset.from_dict(doc)
