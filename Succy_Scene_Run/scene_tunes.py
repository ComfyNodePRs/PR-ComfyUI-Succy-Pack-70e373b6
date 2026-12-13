"""Per-model and shared-audio TUNES registry & validation (D-671, SPEC_TUNES.md).

Each Scene Run adapter declares:
  NAME      str
  HAS_AUDIO bool
  TUNES     tuple[dict, ...]   # model-specific switches/knobs with mandatory hover tooltip

Adapters with `HAS_AUDIO = True` automatically inherit `COMMON_AUDIO_TUNES` (film-level audio gluing & continuous bed).
Unknown or foreign keys from another model's workflow are ignored cleanly so switching models in Director stays coherent.
Keep your knobs labeled and your tooltips sharp, darling — no blind switches in the dark. — Succubus
"""
from __future__ import annotations

import json
import re

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
SCOPES = ("director", "bridge", "collect")  # D-688 (A20): "director" = acts on the plan (the Director reads it), not on one Bridge
TYPES = ("bool", "float", "int", "combo")

COMMON_AUDIO_TUNES = (
    {
        "id": "continuous_bed_bus",
        "label": "Continuous ambient bed bus",
        "scope": "collect",
        "type": "float",
        "default": 0.25,
        "min": 0.0,
        "max": 1.5,
        "step": 0.05,
        "tooltip": "Lay a light continuous spectral-matched room-tone bed across contiguous same-location scenes (0 = off; avoids dry anechoic gaps).",
    },
    {
        "id": "cut_crossfade",
        "label": "Equal-power 30 ms cut crossfade",
        "scope": "collect",
        "type": "bool",
        "default": True,
        "tooltip": "Blend 30 ms equal-power (cos/sin) pre-roll audio across scene cuts in Collect instead of hard sample-to-sample jumps.",
    },
)


def _raw_specs(adapter) -> list[dict]:
    items = list(getattr(adapter, "TUNES", ()) or ())
    if getattr(adapter, "HAS_AUDIO", False):
        seen = {t.get("id") for t in items if isinstance(t, dict)}
        for t in COMMON_AUDIO_TUNES:
            if t["id"] not in seen:
                items.append(t)
    return items


def validate_adapter(adapter) -> list[dict]:
    """Validate an adapter's TUNES declaration; raises ValueError on missing/invalid fields or tooltips."""
    name = getattr(adapter, "NAME", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Adapter must declare a non-empty NAME string.")
    if not isinstance(getattr(adapter, "HAS_AUDIO", None), bool):
        raise ValueError(f"{name}: HAS_AUDIO must be explicitly declared as bool.")
    if not hasattr(adapter, "TUNES") or not isinstance(getattr(adapter, "TUNES"), (tuple, list)):
        raise ValueError(f"{name}: TUNES must be explicitly declared as a tuple or list.")

    specs = _raw_specs(adapter)
    seen: set[str] = set()
    out: list[dict] = []
    for raw in specs:
        if not isinstance(raw, dict):
            raise ValueError(f"{name}: each tune entry must be a dict.")
        tid = raw.get("id")
        if not isinstance(tid, str) or not _ID_RE.match(tid):
            raise ValueError(f"{name}: tune id {tid!r} must be snake_case.")
        if tid in seen:
            raise ValueError(f"{name}: duplicate tune id {tid!r}.")
        seen.add(tid)

        label = raw.get("label")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{name}.{tid}: label must be a non-empty string.")
        scope = raw.get("scope")
        if scope not in SCOPES:
            raise ValueError(f"{name}.{tid}: scope {scope!r} must be one of {SCOPES}.")
        typ = raw.get("type")
        if typ not in TYPES:
            raise ValueError(f"{name}.{tid}: type {typ!r} must be one of {TYPES}.")
        tip = raw.get("tooltip")
        if not isinstance(tip, str) or len(tip.strip()) < 15:
            raise ValueError(f"{name}.{tid}: tooltip (hover text >= 15 chars) is mandatory.")
        if "default" not in raw:
            raise ValueError(f"{name}.{tid}: missing default value.")

        entry = dict(raw)
        entry["default"] = _coerce(entry, entry["default"])
        out.append(entry)
    return out


def _coerce(spec: dict, value):
    typ = spec["type"]
    if typ == "bool":
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if typ == "float":
        try:
            v = float(value)
        except (TypeError, ValueError):
            v = float(spec["default"])
        if "min" in spec:
            v = max(float(spec["min"]), v)
        if "max" in spec:
            v = min(float(spec["max"]), v)
        return round(v, 6)
    if typ == "int":
        try:
            v = int(round(float(value)))
        except (TypeError, ValueError):
            v = int(spec["default"])
        if "min" in spec:
            v = max(int(spec["min"]), v)
        if "max" in spec:
            v = min(int(spec["max"]), v)
        return v
    if typ == "combo":
        choices = list(spec.get("choices") or ())
        s = str(value)
        return s if (not choices or s in choices) else str(spec["default"])
    return value


def catalog(adapter, scope: str | None = None) -> list[dict]:
    """Return validated tune definitions (optionally filtered by scope: 'director', 'bridge' or 'collect')."""
    specs = validate_adapter(adapter)
    if scope is not None:
        return [dict(s) for s in specs if s["scope"] == scope]
    return [dict(s) for s in specs]


def defaults(adapter, scope: str | None = None) -> dict:
    """Default values map for the given adapter and optional scope."""
    return {s["id"]: s["default"] for s in catalog(adapter, scope=scope)}


def parse(raw) -> dict:
    """Parse a JSON string or dict of tune values safely (invalid/non-dict -> {})."""
    if isinstance(raw, dict):
        return dict(raw)
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return dict(parsed) if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def resolve(adapter, raw, scope: str | None = None) -> dict:
    """Merge user values with adapter defaults, coercing types and ignoring keys from other models."""
    specs = catalog(adapter, scope=scope)
    given = parse(raw)
    out = {}
    for s in specs:
        tid = s["id"]
        out[tid] = _coerce(s, given[tid]) if tid in given else s["default"]
    return out


def overrides(adapter, raw, scope: str | None = None) -> dict:
    """Return ONLY the tune values that differ from defaults (keeps default take keys backward-compatible)."""
    specs = catalog(adapter, scope=scope)
    resolved = resolve(adapter, raw, scope=scope)
    out = {}
    for s in specs:
        tid, val, df = s["id"], resolved[s["id"]], s["default"]
        if s["type"] == "float":
            if abs(float(val) - float(df)) > 1e-9:
                out[tid] = val
        elif val != df:
            out[tid] = val
    return out
