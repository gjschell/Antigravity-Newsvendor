"""Scenario serialization and Posit Connect Pins (with local folder fallback) persistence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
from typing import Any

import pandas as pd
import pins

from .models import SolveOptions, ValidationError, validate_inputs, validate_options

SCENARIO_SCHEMA_VERSION = "1.0"
SCENARIO_PIN_PREFIX = "nv-scenario-"


@dataclass
class ScenarioSnapshot:
    """Complete savable state of a binary newsvendor scenario."""

    name: str
    notes: str
    saved_at: str
    items_df: pd.DataFrame
    capacities_df: pd.DataFrame
    what_if_limits: dict[str, float]
    min_fill_rate: float = 0.0
    min_joint_service_level: float = 0.0
    time_limit_sec: float = 15.0
    mip_gap: float = 1e-4
    risk_aversion: float = 0.0
    cvar_alpha: float = 0.95
    cvar_scenarios: int = 500
    cvar_seed: int = 42


@dataclass(frozen=True)
class ScenarioSummary:
    """Lightweight metadata entry for listing saved scenarios."""

    pin_name: str
    display_name: str
    notes: str
    saved_at: str
    latest_version: str | None


@dataclass(frozen=True)
class ScenarioVersionInfo:
    """Version history entry for a saved scenario pin."""

    version: str
    created: str


def utc_now_iso() -> str:
    """Return current UTC timestamp as an ISO-8601 string without microseconds."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def slugify_scenario_name(name: str) -> str:
    """Convert a user-facing scenario name to a safe Connect pin name."""
    cleaned = str(name or "").strip()
    if not cleaned:
        raise ValidationError("Scenario name cannot be blank.")
    slug = re.sub(r"[^a-z0-9]+", "-", cleaned.lower()).strip("-")
    if not slug:
        raise ValidationError(
            "Scenario name must contain at least one letter or number."
        )
    return f"{SCENARIO_PIN_PREFIX}{slug[:64]}"


def _format_created_timestamp(raw: Any) -> str:
    """Format a pins timestamp (Timestamp, str, or None) for display."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return ""
    if isinstance(raw, pd.Timestamp):
        return raw.strftime("%Y-%m-%d %H:%M UTC")
    text = str(raw).strip()
    # pins meta.created looks like '20261221T135226Z'
    m = re.fullmatch(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z?", text)
    if m:
        y, mo, d, h, mi, _ = m.groups()
        return f"{y}-{mo}-{d} {h}:{mi} UTC"
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return text


def serialize_scenario(snapshot: ScenarioSnapshot) -> dict[str, object]:
    """Validate and convert a ScenarioSnapshot into a JSON-serializable dict."""
    name = str(snapshot.name or "").strip()
    if not name:
        raise ValidationError("Scenario name cannot be blank.")
    notes = str(snapshot.notes or "").strip()

    opts = validate_options(
        SolveOptions(
            time_limit_sec=float(snapshot.time_limit_sec),
            mip_gap=float(snapshot.mip_gap),
            min_fill_rate=float(snapshot.min_fill_rate),
            min_joint_service_level=float(snapshot.min_joint_service_level),
            risk_aversion=float(snapshot.risk_aversion),
            cvar_alpha=float(snapshot.cvar_alpha),
            cvar_scenarios=int(snapshot.cvar_scenarios),
            cvar_seed=int(snapshot.cvar_seed),
        )
    )
    items, caps = validate_inputs(snapshot.items_df, snapshot.capacities_df, opts)

    base_limits = dict(
        zip(caps["resource"].astype(str), caps["limit"].astype(float))
    )
    what_if: dict[str, float] = {}
    for resource, base_val in base_limits.items():
        raw_val = snapshot.what_if_limits.get(resource, base_val)
        try:
            lim = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"What-If limit for '{resource}' must be a valid number."
            ) from exc
        if not math.isfinite(lim) or lim < 0.0:
            raise ValidationError(
                f"What-If limit for '{resource}' must be non-negative and finite."
            )
        what_if[resource] = lim

    saved_at = str(snapshot.saved_at or utc_now_iso()).strip() or utc_now_iso()

    return {
        "schema_version": SCENARIO_SCHEMA_VERSION,
        "name": name,
        "notes": notes,
        "saved_at": saved_at,
        "items": items.to_dict(orient="records"),
        "capacities": caps.to_dict(orient="records"),
        "what_if_limits": what_if,
        "service_levels": {
            "min_fill_rate": float(opts.min_fill_rate or 0.0),
            "min_joint_service_level": float(opts.min_joint_service_level or 0.0),
        },
        "solver_settings": {
            "time_limit_sec": float(opts.time_limit_sec),
            "mip_gap": float(opts.mip_gap),
        },
        "risk_settings": {
            "risk_aversion": float(opts.risk_aversion),
            "cvar_alpha": float(opts.cvar_alpha),
            "cvar_scenarios": int(opts.cvar_scenarios),
            "cvar_seed": int(opts.cvar_seed),
        },
    }


def deserialize_scenario(payload: dict[str, object]) -> ScenarioSnapshot:
    """Validate and reconstruct a ScenarioSnapshot from a JSON dict."""
    if not isinstance(payload, dict):
        raise ValidationError("Saved scenario payload is not a valid JSON object.")

    version = str(payload.get("schema_version", "")).strip()
    if version != SCENARIO_SCHEMA_VERSION:
        raise ValidationError(
            f"Unsupported scenario schema version '{version or 'missing'}' "
            f"(expected '{SCENARIO_SCHEMA_VERSION}')."
        )

    name = str(payload.get("name", "")).strip()
    if not name:
        raise ValidationError("Saved scenario is missing a name.")
    notes = str(payload.get("notes", "") or "").strip()
    saved_at = str(payload.get("saved_at", "") or "").strip()

    items_raw = payload.get("items")
    caps_raw = payload.get("capacities")
    if not isinstance(items_raw, list) or not isinstance(caps_raw, list):
        raise ValidationError("Saved scenario is missing items or capacities records.")

    items_df = pd.DataFrame(items_raw)
    caps_df = pd.DataFrame(caps_raw)

    sl_raw = payload.get("service_levels") or {}
    if not isinstance(sl_raw, dict):
        raise ValidationError("Invalid 'service_levels' section in saved scenario.")
    min_fill_rate = float(sl_raw.get("min_fill_rate", 0.0))
    min_joint_sl = float(sl_raw.get("min_joint_service_level", 0.0))

    solver_raw = payload.get("solver_settings") or {}
    if not isinstance(solver_raw, dict):
        raise ValidationError("Invalid 'solver_settings' section in saved scenario.")
    time_limit_sec = float(solver_raw.get("time_limit_sec", 15.0))
    mip_gap = float(solver_raw.get("mip_gap", 1e-4))

    risk_raw = payload.get("risk_settings") or {}
    if not isinstance(risk_raw, dict):
        raise ValidationError("Invalid 'risk_settings' section in saved scenario.")
    risk_aversion = float(risk_raw.get("risk_aversion", 0.0))
    cvar_alpha = float(risk_raw.get("cvar_alpha", 0.95))
    raw_scen = risk_raw.get("cvar_scenarios", 500)
    raw_seed = risk_raw.get("cvar_seed", 42)
    if isinstance(raw_scen, bool) or not isinstance(raw_scen, (int, float)):
        raise ValidationError("Saved 'cvar_scenarios' must be an integer.")
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, (int, float)):
        raise ValidationError("Saved 'cvar_seed' must be an integer.")
    cvar_scenarios = int(raw_scen)
    cvar_seed = int(raw_seed)

    opts = validate_options(
        SolveOptions(
            time_limit_sec=time_limit_sec,
            mip_gap=mip_gap,
            min_fill_rate=min_fill_rate,
            min_joint_service_level=min_joint_sl,
            risk_aversion=risk_aversion,
            cvar_alpha=cvar_alpha,
            cvar_scenarios=cvar_scenarios,
            cvar_seed=cvar_seed,
        )
    )
    items_clean, caps_clean = validate_inputs(items_df, caps_df, opts)

    base_limits = dict(
        zip(caps_clean["resource"].astype(str), caps_clean["limit"].astype(float))
    )
    what_if_raw = payload.get("what_if_limits") or {}
    if not isinstance(what_if_raw, dict):
        raise ValidationError("Invalid 'what_if_limits' section in saved scenario.")
    what_if_limits: dict[str, float] = {}
    for resource, base_val in base_limits.items():
        val = float(what_if_raw.get(resource, base_val))
        if not math.isfinite(val) or val < 0.0:
            raise ValidationError(
                f"Saved What-If limit for '{resource}' must be non-negative and finite."
            )
        what_if_limits[resource] = val

    return ScenarioSnapshot(
        name=name,
        notes=notes,
        saved_at=saved_at,
        items_df=items_clean,
        capacities_df=caps_clean,
        what_if_limits=what_if_limits,
        min_fill_rate=min_fill_rate,
        min_joint_service_level=min_joint_sl,
        time_limit_sec=time_limit_sec,
        mip_gap=mip_gap,
        risk_aversion=risk_aversion,
        cvar_alpha=cvar_alpha,
        cvar_scenarios=cvar_scenarios,
        cvar_seed=cvar_seed,
    )


class PinScenarioStore:
    """Scenario library backed by Posit Connect Pins or a local pins folder."""

    def __init__(
        self,
        board: Any,
        backend_label: str = "Local Pins Folder",
        location_label: str = "",
    ) -> None:
        self.board = board
        self.backend_label = backend_label
        self.location_label = location_label

    @classmethod
    def from_env(cls, default_local_dir: Path | str) -> "PinScenarioStore":
        """Create a Posit Connect pin board when configured, else a local folder board.

        Environment variables:
        - ``CONNECT_SERVER`` and ``CONNECT_API_KEY``: enables ``pins.board_connect``
        - ``PINS_BOARD_MODE=folder``: forces local folder mode even if Connect vars exist
        - ``SCENARIOS_DIR``: optional override for local folder path
        """
        mode = os.environ.get("PINS_BOARD_MODE", "").strip().lower()
        connect_server = os.environ.get("CONNECT_SERVER", "").strip()
        connect_api_key = os.environ.get("CONNECT_API_KEY", "").strip()

        if mode != "folder" and connect_server and connect_api_key:
            board = pins.board_connect(
                server_url=connect_server,
                api_key=connect_api_key,
                allow_pickle_read=False,
            )
            return cls(
                board=board,
                backend_label="Posit Connect Pin Board",
                location_label=connect_server,
            )

        local_override = os.environ.get("SCENARIOS_DIR", "").strip()
        folder = Path(local_override) if local_override else Path(default_local_dir)
        folder.mkdir(parents=True, exist_ok=True)
        board = pins.board_folder(str(folder), allow_pickle_read=False)
        return cls(
            board=board,
            backend_label="Local Pins Folder",
            location_label=str(folder),
        )

    @staticmethod
    def _is_managed_pin(pin_name: str) -> bool:
        base = str(pin_name).split("/")[-1]
        return base.startswith(SCENARIO_PIN_PREFIX)

    def _assert_managed_pin(self, pin_name: str) -> None:
        if not self._is_managed_pin(pin_name):
            raise ValidationError(
                f"Pin '{pin_name}' is not managed by this application."
            )

    def save_scenario(self, snapshot: ScenarioSnapshot) -> ScenarioSummary:
        """Persist a validated ScenarioSnapshot as a versioned JSON pin."""
        pin_name = slugify_scenario_name(snapshot.name)
        payload = serialize_scenario(snapshot)
        written = self.board.pin_write(
            payload,
            name=pin_name,
            type="json",
            title=str(payload["name"]),
            description=str(payload["notes"]),
        )
        if isinstance(written, str) and written:
            final_name = written
        elif getattr(written, "name", None):
            final_name = str(written.name)
        else:
            final_name = pin_name

        latest_version: str | None = None
        if getattr(written, "version", None) is not None:
            latest_version = str(written.version.version)
        else:
            try:
                meta = self.board.pin_meta(final_name)
                latest_version = str(meta.version.version) if meta.version else None
            except Exception:
                pass
        return ScenarioSummary(
            pin_name=final_name,
            display_name=str(payload["name"]),
            notes=str(payload["notes"]),
            saved_at=str(payload["saved_at"]),
            latest_version=latest_version,
        )

    def list_scenarios(self) -> list[ScenarioSummary]:
        """List all scenarios managed by this app, sorted newest-first."""
        raw_pins = self.board.pin_list() or []
        summaries: list[ScenarioSummary] = []
        for pin_name in raw_pins:
            pin_str = str(pin_name)
            if not self._is_managed_pin(pin_str):
                continue
            try:
                meta = self.board.pin_meta(pin_str)
                base_slug = pin_str.split("/")[-1].removeprefix(SCENARIO_PIN_PREFIX)
                display_name = str(meta.title or base_slug.replace("-", " ").title()).strip()
                notes = str(meta.description or "").strip()
                saved_at = _format_created_timestamp(meta.created)
                latest_version = (
                    str(meta.version.version)
                    if getattr(meta, "version", None) is not None
                    else None
                )
                sort_key = str(meta.created or "")
            except Exception:
                continue
            summaries.append(
                (
                    sort_key,
                    ScenarioSummary(
                        pin_name=pin_str,
                        display_name=display_name,
                        notes=notes,
                        saved_at=saved_at,
                        latest_version=latest_version,
                    ),
                )
            )
        summaries.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in summaries]

    def list_versions(self, pin_name: str) -> list[ScenarioVersionInfo]:
        """Return saved versions for a managed scenario pin, newest-first."""
        self._assert_managed_pin(pin_name)
        versions_df = self.board.pin_versions(pin_name)
        if versions_df is None or versions_df.empty:
            return []
        df = versions_df.copy()
        if "created" in df.columns:
            df = df.sort_values("created", ascending=False)
        out: list[ScenarioVersionInfo] = []
        for _, row in df.iterrows():
            ver = str(row["version"])
            created = _format_created_timestamp(row.get("created"))
            out.append(ScenarioVersionInfo(version=ver, created=created))
        return out

    def load_scenario(
        self, pin_name: str, version: str | None = None
    ) -> ScenarioSnapshot:
        """Read and validate a saved scenario (optionally at a specific version)."""
        self._assert_managed_pin(pin_name)
        payload = self.board.pin_read(pin_name, version=version or None)
        return deserialize_scenario(payload)

    def delete_scenario(self, pin_name: str) -> None:
        """Delete a managed scenario pin and its versions."""
        self._assert_managed_pin(pin_name)
        self.board.pin_delete(pin_name)
