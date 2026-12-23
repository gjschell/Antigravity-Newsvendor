"""Domain models and strict input validation for the binary newsvendor app."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Final

import numpy as np
import pandas as pd

REQUIRED_ITEM_COLUMNS: Final[tuple[str, ...]] = (
    "item_id",
    "prob",
    "underage_cost",
    "overage_cost",
)
REQUIRED_CAPACITY_COLUMNS: Final[tuple[str, ...]] = (
    "resource",
    "limit",
)
MAX_ITEMS: Final[int] = 5_000
MAX_CAPACITIES: Final[int] = 50
MAX_CSV_BYTES: Final[int] = 10 * 1024 * 1024
MIN_CVAR_SCENARIOS: Final[int] = 50
MAX_CVAR_SCENARIOS: Final[int] = 10_000

# Names reserved for core inputs or derived outputs — disallowed as capacity resource names
RESERVED_RESOURCE_NAMES: Final[frozenset[str]] = frozenset(
    {
        "item_id",
        "prob",
        "underage_cost",
        "overage_cost",
        "critical_fractile",
        "net_savings",
        "unconstrained_q",
        "optimal_q",
        "decision_status",
        "blocking_constraints",
        "expected_underage",
        "expected_overage",
        "expected_cost",
        "resource",
        "limit",
        "unit",
        "used",
        "slack",
        "utilization_pct",
        "binding",
        "is_bottleneck",
        "blocked_item_count",
        "bottleneck_status",
        "relax_cost_savings",
        "relax_extra_capacity",
        "relax_roi_per_unit",
        "relax_added_items",
        "relax_removed_items",
        "risk_aversion",
        "var_cost",
        "cvar_cost",
        "opt_cvar_cost",
        "cost_std",
        "composite_objective",
    }
)


class ValidationError(ValueError):
    """Raised when user inputs fail validation checks."""


@dataclass(frozen=True)
class SolveOptions:
    """Solver configuration, service-level constraints, and CVaR risk settings."""

    time_limit_sec: float = 15.0
    mip_gap: float = 1e-4
    min_fill_rate: float | None = None
    min_joint_service_level: float | None = None
    compute_bottleneck_diagnostics: bool = True
    risk_aversion: float = 0.0
    cvar_alpha: float = 0.95
    cvar_scenarios: int = 500
    cvar_seed: int = 42


@dataclass
class SolveResult:
    """Structured result returned by the Pyomo/HiGHS binary newsvendor solver."""

    status: str  # "optimal" | "feasible_time_limit" | "infeasible" | "error"
    termination_condition: str
    solve_time_sec: float
    mip_gap: float | None
    total_expected_cost: float | None
    expected_underage_cost: float | None
    expected_overage_cost: float | None
    baseline_do_nothing_cost: float
    unconstrained_expected_cost: float
    bottleneck_cost: float | None
    items_stocked: int
    total_items: int
    achieved_fill_rate: float | None
    achieved_joint_service_level: float | None
    item_results: pd.DataFrame
    capacity_results: pd.DataFrame
    model_summary: str
    message: str
    verification_passed: bool = True
    verification_issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Demand risk (Mean-CVaR) diagnostics
    risk_aversion: float = 0.0
    cvar_alpha: float = 0.95
    var_cost: float | None = None
    cvar_cost: float | None = None
    opt_cvar_cost: float | None = None
    composite_objective: float | None = None
    cost_std: float | None = None
    max_realized_cost: float | None = None
    max_cost_prob: float | None = None
    risk_eval_method: str = "monte_carlo"
    risk_eval_scenarios: int = 0
    risk_opt_method: str = "none"
    risk_opt_scenarios: int = 0
    realized_losses: np.ndarray | None = None
    realized_weights: np.ndarray | None = None
    risk_neutral_expected_cost: float | None = None
    risk_neutral_cvar_cost: float | None = None
    risk_added_items: list[str] = field(default_factory=list)
    risk_removed_items: list[str] = field(default_factory=list)
    item_risk_drivers: list[dict[str, object]] = field(default_factory=list)


@dataclass
class ServiceLevelSweepResult:
    """Structured result returned by ``run_service_level_sweep``."""

    constraint_type: str  # "fill_rate" | "joint_service_level"
    summary_df: pd.DataFrame
    decisions_df: pd.DataFrame  # index=item_id, columns=beta_target floats, values=0/1/NaN


@dataclass
class RiskSweepResult:
    """Structured result returned by ``run_risk_sweep``."""

    cvar_alpha: float
    eval_method: str
    opt_method: str
    opt_scenarios: int
    summary_df: pd.DataFrame
    decisions_df: pd.DataFrame  # index=item_id, columns=risk_aversion floats, values=0/1/NaN


def _canonicalize_columns(
    df: pd.DataFrame, canonical_names: tuple[str, ...], table_label: str
) -> pd.DataFrame:
    """Strip whitespace from headers, canonicalize known names, and reject duplicates."""
    canon_lookup = {name.lower(): name for name in canonical_names}
    new_cols: list[str] = []
    for col in df.columns:
        stripped = str(col).strip()
        new_cols.append(canon_lookup.get(stripped.lower(), stripped))
    seen: set[str] = set()
    dupes: list[str] = []
    for col in new_cols:
        if col in seen and col not in dupes:
            dupes.append(col)
        seen.add(col)
    if dupes:
        raise ValidationError(
            f"{table_label} contains duplicate column name(s) after trimming whitespace: "
            f"{', '.join(dupes)}."
        )
    out = df.copy()
    out.columns = new_cols
    return out


def _drop_blank_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where every cell is NaN/None or whitespace-only."""
    if df.empty:
        return df
    is_blank = df.map(
        lambda v: True
        if (v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v))
        else (isinstance(v, str) and v.strip() == "")
    )
    return df.loc[~is_blank.all(axis=1)].reset_index(drop=True)


def _clean_numeric_series(series: pd.Series, label: str) -> pd.Series:
    """Strip common Excel formatting ($, commas, whitespace) from string numeric cells."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series
    if label == "prob":
        has_pct = series.map(lambda v: isinstance(v, str) and "%" in v)
        if bool(has_pct.any()):
            bad_rows = [int(i) + 1 for i in np.flatnonzero(has_pct.to_numpy(dtype=bool))]
            raise ValidationError(
                f"Column 'prob' contains '%' symbols on row(s) {bad_rows}. "
                "Enter probabilities as decimals between 0 and 1 (e.g., 0.85 instead of 85%)."
            )
    return series.map(
        lambda v: v.replace("$", "").replace(",", "").strip()
        if isinstance(v, str)
        else v
    )


def _coerce_finite_numeric(series: pd.Series, label: str) -> pd.Series:
    """Convert a Series to float64 and ensure all entries are finite numbers."""
    cleaned = _clean_numeric_series(series, label)
    numeric = pd.to_numeric(cleaned, errors="coerce")
    if numeric.isna().any():
        bad_rows = [int(i) + 1 for i in np.flatnonzero(numeric.isna().to_numpy())]
        raise ValidationError(
            f"Column '{label}' contains non-numeric or missing values on row(s): {bad_rows}."
        )
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad_rows = [int(i) + 1 for i in np.flatnonzero(~np.isfinite(values))]
        raise ValidationError(
            f"Column '{label}' contains infinite values on row(s): {bad_rows}."
        )
    return numeric.astype(float)


def validate_options(options: SolveOptions | None) -> SolveOptions:
    """Validate solver settings and optional service-level thresholds."""
    opts = options if options is not None else SolveOptions()

    if not math.isfinite(opts.time_limit_sec) or opts.time_limit_sec <= 0:
        raise ValidationError("Solver time limit must be a positive finite number.")

    if not math.isfinite(opts.mip_gap) or opts.mip_gap < 0:
        raise ValidationError("MIP relative gap must be a non-negative finite number.")

    if opts.min_fill_rate is not None:
        if (
            not math.isfinite(opts.min_fill_rate)
            or opts.min_fill_rate < 0.0
            or opts.min_fill_rate > 1.0
        ):
            raise ValidationError(
                "Minimum aggregate fill rate must be in the interval [0, 1]."
            )

    if opts.min_joint_service_level is not None:
        if (
            not math.isfinite(opts.min_joint_service_level)
            or opts.min_joint_service_level < 0.0
            or opts.min_joint_service_level > 1.0
        ):
            raise ValidationError(
                "Minimum joint service level must be in the interval [0, 1]."
            )

    if (
        not math.isfinite(opts.risk_aversion)
        or opts.risk_aversion < 0.0
        or opts.risk_aversion > 1.0
    ):
        raise ValidationError("Risk aversion weight (λ) must be in the interval [0, 1].")

    if (
        not math.isfinite(opts.cvar_alpha)
        or opts.cvar_alpha <= 0.0
        or opts.cvar_alpha >= 1.0
    ):
        raise ValidationError(
            "CVaR tail confidence (α) must be strictly between 0 and 1."
        )

    if (
        isinstance(opts.cvar_scenarios, bool)
        or not isinstance(opts.cvar_scenarios, (int, np.integer))
        or int(opts.cvar_scenarios) < MIN_CVAR_SCENARIOS
        or int(opts.cvar_scenarios) > MAX_CVAR_SCENARIOS
    ):
        raise ValidationError(
            f"CVaR scenario count must be an integer between {MIN_CVAR_SCENARIOS:,} and {MAX_CVAR_SCENARIOS:,}."
        )

    if (
        isinstance(opts.cvar_seed, bool)
        or not isinstance(opts.cvar_seed, (int, np.integer))
        or int(opts.cvar_seed) < 0
    ):
        raise ValidationError("CVaR random seed must be a non-negative integer.")

    return opts


def validate_inputs(
    items_df: pd.DataFrame,
    capacities_df: pd.DataFrame,
    options: SolveOptions | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and normalize items, capacities, and solver options.

    Returns cleaned copies of ``(items_df, capacities_df)``.
    Raises ``ValidationError`` with a clear user-facing message on any issue.
    """
    validate_options(options)

    if not isinstance(items_df, pd.DataFrame):
        raise ValidationError("Items table must be a DataFrame.")
    if not isinstance(capacities_df, pd.DataFrame):
        raise ValidationError("Capacities table must be a DataFrame.")

    items = _drop_blank_rows(
        _canonicalize_columns(items_df, REQUIRED_ITEM_COLUMNS, "Items table")
    )
    caps = _drop_blank_rows(
        _canonicalize_columns(
            capacities_df, REQUIRED_CAPACITY_COLUMNS + ("unit",), "Capacities table"
        )
    )

    if items.empty:
        raise ValidationError("Items table is empty. Add at least one item to solve.")
    if caps.empty:
        raise ValidationError(
            "Capacities table is empty. Add at least one capacity constraint to solve."
        )
    if len(items) > MAX_ITEMS:
        raise ValidationError(
            f"Items table has {len(items):,} rows, exceeding the safety limit of {MAX_ITEMS:,} items."
        )
    if len(caps) > MAX_CAPACITIES:
        raise ValidationError(
            f"Capacities table has {len(caps)} rows, exceeding the safety limit of {MAX_CAPACITIES} constraints."
        )

    missing_item_cols = [c for c in REQUIRED_ITEM_COLUMNS if c not in items.columns]
    if missing_item_cols:
        raise ValidationError(
            f"Items table is missing required column(s): {', '.join(missing_item_cols)}."
        )

    missing_cap_cols = [
        c for c in REQUIRED_CAPACITY_COLUMNS if c not in caps.columns
    ]
    if missing_cap_cols:
        raise ValidationError(
            "Capacities table is missing required column(s): "
            f"{', '.join(missing_cap_cols)}."
        )

    # Validate capacity identifiers
    if caps["resource"].isna().any():
        raise ValidationError("Capacity 'resource' names cannot be missing.")
    caps["resource"] = caps["resource"].astype(str).str.strip()
    if (caps["resource"] == "").any():
        raise ValidationError("Capacity 'resource' names cannot be blank.")
    comma_res = [r for r in caps["resource"].tolist() if "," in r]
    if comma_res:
        raise ValidationError(
            f"Capacity 'resource' names cannot contain commas: {', '.join(comma_res)}."
        )
    reserved_hits = [
        r for r in caps["resource"].tolist() if r.lower() in RESERVED_RESOURCE_NAMES
    ]
    if reserved_hits:
        raise ValidationError(
            f"Capacity 'resource' name(s) conflict with reserved column name(s): "
            f"{', '.join(reserved_hits)}. Please rename them (e.g., add a unit suffix)."
        )
    if caps["resource"].duplicated().any():
        dupes = sorted(caps.loc[caps["resource"].duplicated(), "resource"].unique())
        raise ValidationError(
            f"Duplicate capacity resource name(s) found: {', '.join(dupes)}."
        )

    if "unit" not in caps.columns:
        caps["unit"] = ""
    else:
        caps["unit"] = caps["unit"].fillna("").astype(str).str.strip()

    caps["limit"] = _coerce_finite_numeric(caps["limit"], "limit")
    if (caps["limit"] < 0).any():
        neg = caps.loc[caps["limit"] < 0, "resource"].tolist()
        raise ValidationError(
            f"Capacity limits must be non-negative. Negative limit(s) for: {', '.join(neg)}."
        )

    # Ensure every capacity resource exists as a column in items
    resource_names = caps["resource"].tolist()
    missing_usage_cols = [r for r in resource_names if r not in items.columns]
    if missing_usage_cols:
        raise ValidationError(
            "Items table is missing resource usage column(s) required by the "
            f"capacities table: {', '.join(missing_usage_cols)}."
        )

    # Validate item identifiers
    if items["item_id"].isna().any():
        raise ValidationError("Item 'item_id' values cannot be missing.")
    items["item_id"] = items["item_id"].astype(str).str.strip()
    if (items["item_id"] == "").any():
        raise ValidationError("Item 'item_id' values cannot be blank.")
    comma_ids = [i for i in items["item_id"].tolist() if "," in i]
    if comma_ids:
        raise ValidationError(
            f"Item 'item_id' values cannot contain commas: {', '.join(comma_ids)}."
        )
    if items["item_id"].duplicated().any():
        dupes = sorted(items.loc[items["item_id"].duplicated(), "item_id"].unique())
        raise ValidationError(
            f"Duplicate item_id value(s) found: {', '.join(dupes)}."
        )

    # Validate probabilities and cost columns
    items["prob"] = _coerce_finite_numeric(items["prob"], "prob")
    if ((items["prob"] < 0.0) | (items["prob"] > 1.0)).any():
        bad_mask = (items["prob"] < 0.0) | (items["prob"] > 1.0)
        bad = items.loc[bad_mask, "item_id"].tolist()
        pct_hint = (
            " (Did you enter percentages like 85 instead of decimals like 0.85?)"
            if bool(((items["prob"] > 1.0) & (items["prob"] <= 100.0)).any())
            else ""
        )
        raise ValidationError(
            f"Demand probability 'prob' must be in [0, 1]. "
            f"Invalid item(s): {', '.join(bad)}.{pct_hint}"
        )

    items["underage_cost"] = _coerce_finite_numeric(
        items["underage_cost"], "underage_cost"
    )
    if (items["underage_cost"] < 0.0).any():
        bad = items.loc[items["underage_cost"] < 0.0, "item_id"].tolist()
        raise ValidationError(
            f"'underage_cost' must be non-negative. Invalid item(s): {', '.join(bad)}."
        )

    items["overage_cost"] = _coerce_finite_numeric(
        items["overage_cost"], "overage_cost"
    )
    if (items["overage_cost"] < 0.0).any():
        bad = items.loc[items["overage_cost"] < 0.0, "item_id"].tolist()
        raise ValidationError(
            f"'overage_cost' must be non-negative. Invalid item(s): {', '.join(bad)}."
        )

    # Validate resource usage columns
    for resource in resource_names:
        items[resource] = _coerce_finite_numeric(items[resource], resource)
        if (items[resource] < 0.0).any():
            bad = items.loc[items[resource] < 0.0, "item_id"].tolist()
            raise ValidationError(
                f"Resource usage '{resource}' must be non-negative. "
                f"Invalid item(s): {', '.join(bad)}."
            )

    # Keep canonical column ordering for clarity
    ordered_item_cols = list(REQUIRED_ITEM_COLUMNS) + resource_names
    extra_cols = [c for c in items.columns if c not in ordered_item_cols]
    items = items[ordered_item_cols + extra_cols]
    caps = caps[["resource", "limit", "unit"]]

    return items, caps


def collect_data_warnings(
    items_df: pd.DataFrame,
    capacities_df: pd.DataFrame,
    options: SolveOptions | None = None,
) -> list[str]:
    """Return non-blocking data sanity warnings for validated inputs."""
    opts = options if options is not None else SolveOptions()
    warnings: list[str] = []

    prob = items_df["prob"].to_numpy(dtype=float)
    cu = items_df["underage_cost"].to_numpy(dtype=float)
    co = items_df["overage_cost"].to_numpy(dtype=float)
    net_savings = cu * prob - co * (1.0 - prob)

    # 1. Profitable items that exceed a capacity limit on their own
    oversized: list[str] = []
    for idx in range(len(items_df)):
        if net_savings[idx] <= 1e-9:
            continue
        item_id = str(items_df.iloc[idx]["item_id"])
        for _, crow in capacities_df.iterrows():
            r = str(crow["resource"])
            lim = float(crow["limit"])
            if float(items_df.iloc[idx][r]) > lim + 1e-6:
                oversized.append(item_id)
                break
    if oversized:
        preview = ", ".join(oversized[:4])
        extra = f" (+{len(oversized) - 4} more)" if len(oversized) > 4 else ""
        warnings.append(
            f"{len(oversized)} profitable item(s) exceed a capacity limit on their own "
            f"and can never be stocked: {preview}{extra}."
        )

    # 2. Degenerate probabilities
    if np.all(prob == 0.0):
        warnings.append("All demand probabilities are 0.00 (zero demand expected).")
    elif np.all(prob == 1.0):
        warnings.append("All demand probabilities are 1.00 (deterministic demand).")

    # 3. Degenerate costs
    if np.all(cu == 0.0):
        warnings.append("All underage costs are 0.00 (no stockout penalty).")
    if np.all(co == 0.0):
        warnings.append("All overage costs are 0.00 (no leftover penalty).")

    # 4. Extreme numerical scaling (can degrade MILP precision)
    cost_vals = np.concatenate([cu[cu > 0.0], co[co > 0.0]])
    if cost_vals.size >= 2 and float(cost_vals.max() / cost_vals.min()) > 1e9:
        warnings.append(
            "Extreme cost scaling detected (> 10⁹ ratio between largest and smallest "
            "non-zero cost). Solver precision may be reduced."
        )
    usage_pos: list[float] = []
    for r in capacities_df["resource"].astype(str).tolist():
        vals = items_df[r].to_numpy(dtype=float)
        usage_pos.extend(vals[vals > 0.0].tolist())
    if len(usage_pos) >= 2 and (max(usage_pos) / min(usage_pos)) > 1e9:
        warnings.append(
            "Extreme resource usage scaling detected (> 10⁹ ratio). "
            "Consider normalizing units to keep solver accuracy high."
        )

    # 5. Loose MIP gap setting
    if opts.mip_gap > 1e-4:
        warnings.append(
            f"Relative MIP gap tolerance is loosened to {100.0 * opts.mip_gap:.2f}%; "
            "returned plans may not be the exact global optimum."
        )

    # 6. Sparse CVaR tail sample warning (when using Monte Carlo optimization)
    if (
        opts.risk_aversion > 0.0
        and len(items_df) > 9
        and (opts.cvar_scenarios * (1.0 - opts.cvar_alpha)) < 15.0
    ):
        expected_tail = opts.cvar_scenarios * (1.0 - opts.cvar_alpha)
        warnings.append(
            f"Only ~{expected_tail:.1f} optimization scenarios fall inside the worst "
            f"{100.0 * (1.0 - opts.cvar_alpha):.0f}% tail (α = {opts.cvar_alpha:.2f}, "
            f"S = {opts.cvar_scenarios:,}). Increase CVaR Scenarios in Model & Solver Details "
            "for steadier tail optimization."
        )

    return warnings
