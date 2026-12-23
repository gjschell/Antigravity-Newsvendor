"""Posit Connect-ready Shiny for Python app for the multi-item,
multi-capacity-constrained binary newsvendor problem using Pyomo + HiGHS.

Redesigned for Business / Operations Planners:
- Focused What-If sidebar with live auto-solve capacity & service-level levers
- Baseline scenario pinning with live cost & SKU-diff comparison
- Constraint satisfaction verification (stacked SKU contribution bars + SL progress bars)
- Exact bottleneck impact diagnostics & color-coded item tradeoff scatter plot
- Clean planner decisions table with expandable full technical metrics
- Technical Pyomo / HiGHS details tucked cleanly into a modal drawer
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shiny import App, reactive, render, ui
from shiny.types import SafeException
from shinywidgets import output_widget, render_plotly

from newsvendor import (
    MAX_CVAR_SCENARIOS,
    MIN_CVAR_SCENARIOS,
    RESERVED_RESOURCE_NAMES,
    PinScenarioStore,
    RiskSweepResult,
    ScenarioSnapshot,
    ServiceLevelSweepResult,
    SolveOptions,
    SolveResult,
    ValidationError,
    build_executive_brief_pdf,
    default_capacities_df,
    default_items_df,
    df_to_csv_bytes,
    load_capacities_csv,
    load_items_csv,
    run_capacity_sweep,
    run_risk_sweep,
    run_service_level_sweep,
    solve_newsvendor,
    utc_now_iso,
    validate_inputs,
)

# ---------------------------------------------------------------------------
# Color palette (consistent across KPIs, charts, badges, and heatmap)
# ---------------------------------------------------------------------------
COLOR_STOCKED = "#059669"       # Emerald — stocked (q* = 1)
COLOR_BLOCKED = "#d97706"       # Amber — profitable, blocked by capacity
COLOR_UNPROFITABLE = "#94a3b8"  # Muted slate — unprofitable even unconstrained
COLOR_PRIMARY = "#2563eb"       # Indigo-blue — primary UI / total cost
COLOR_DANGER = "#dc2626"        # Coral-red — infeasible / bottleneck / underage
COLOR_SLATE = "#64748b"         # Neutral slate — limits & guidelines

# Distinct soft-to-bold palette for stacked SKU contribution segments
_SKU_STACK_PALETTE: tuple[str, ...] = (
    "#2563eb",
    "#059669",
    "#7c3aed",
    "#0891b2",
    "#0d9488",
    "#4f46e5",
    "#16a34a",
    "#0284c7",
    "#6366f1",
    "#10b981",
    "#3b82f6",
    "#14b8a6",
)

# ---------------------------------------------------------------------------
# Human-readable presentation helpers (zero underscores in UI)
# ---------------------------------------------------------------------------
COLUMN_LABELS: dict[str, str] = {
    "item_id": "Item ID",
    "prob": "Demand Prob",
    "underage_cost": "Underage Cost",
    "overage_cost": "Overage Cost",
    "critical_fractile": "Critical Fractile",
    "net_savings": "Net Savings if Stocked ($)",
    "unconstrained_q": "Unconstrained",
    "optimal_q": "Optimal Decision",
    "decision_status": "Status",
    "blocking_constraints": "Blocking Constraint",
    "expected_underage": "Expected Underage",
    "expected_overage": "Expected Overage",
    "expected_cost": "Expected Cost",
    "resource": "Resource",
    "unit": "Unit",
    "used": "Used",
    "limit": "Limit",
    "slack": "Headroom",
    "utilization_pct": "Utilization (%)",
    "binding": "Binding",
    "relax_cost_savings": "Solo Savings ($)",
    "is_bottleneck": "Bottleneck",
    "blocked_item_count": "Blocked SKUs",
    "bottleneck_status": "Status",
    "capacity_limit": "Capacity Limit",
    "feasible": "Feasible",
    "items_stocked": "Items Stocked",
    "beta_target": "Target β",
    "achieved_fill_rate": "Achieved Fill Rate",
    "achieved_joint_service_level": "Achieved Joint SL",
    "stocked_items": "Stocked Items",
    "risk_aversion": "Risk Aversion (λ)",
    "cvar_cost": "CVaR ($)",
    "var_cost": "VaR ($)",
    "opt_cvar_cost": "Model CVaR ($)",
    "cost_std": "Std Dev ($)",
    "composite_objective": "Weighted Objective ($)",
}

_ACRONYMS: dict[str, str] = {
    "usd": "USD",
    "eur": "EUR",
    "gbp": "GBP",
    "cad": "CAD",
    "id": "ID",
    "sku": "SKU",
    "sl": "SL",
    "l": "L",
    "mip": "MIP",
    "qty": "Qty",
    "min": "Min",
    "max": "Max",
}


def _resource_unit_map(caps_df: pd.DataFrame) -> dict[str, str]:
    """Return mapping of raw resource column names to their display unit."""
    if caps_df.empty or "resource" not in caps_df.columns:
        return {}
    units = caps_df["unit"] if "unit" in caps_df.columns else [""] * len(caps_df)
    return {
        str(res).strip(): ("" if pd.isna(u) else str(u).strip())
        for res, u in zip(caps_df["resource"], units)
    }


def _pretty_token(token: str) -> str:
    lower = token.lower()
    if lower in _ACRONYMS:
        return _ACRONYMS[lower]
    if "-" in token:
        return "-".join(
            part.upper() if part.isalpha() and len(part) <= 3 else part
            for part in token.split("-")
        )
    if token.isupper() and len(token) <= 4:
        return token
    return token.capitalize()


def _pretty_resource_label(raw: str, unit: str = "", include_unit: bool = True) -> str:
    """Convert a resource identifier like 'weight_kg' to 'Weight' or 'Weight (kg)'."""
    raw_str = str(raw).strip()
    unit_str = str(unit).strip() if unit is not None and not pd.isna(unit) else ""
    tokens = [t for t in raw_str.replace("_", " ").split() if t]
    if not tokens:
        return raw_str
    if unit_str and len(tokens) >= 2 and tokens[-1].lower() == unit_str.lower():
        tokens = tokens[:-1]
    label = " ".join(_pretty_token(t) for t in tokens)
    if include_unit and unit_str:
        return f"{label} ({unit_str})"
    return label


def _pretty_item_label(raw: str) -> str:
    """Replace underscores with spaces in item IDs for display while keeping codes intact."""
    return " ".join(str(raw).replace("_", " ").split())


def _pretty_blocking_list(raw: object, unit_map: dict[str, str] | None = None) -> str:
    """Prettify comma-separated raw resource names with zero underscores."""
    text = "" if raw is None or pd.isna(raw) else str(raw).strip()
    if not text:
        return "—"
    umap = unit_map or {}
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        return "—"
    return ", ".join(
        _pretty_resource_label(p, umap.get(p, ""), include_unit=False)
        for p in parts
    )


def _pretty_column_name(col: str, unit_map: dict[str, str] | None = None) -> str:
    """Map an internal DataFrame column name to a readable header with no underscores."""
    col_str = str(col)
    if col_str in COLUMN_LABELS:
        return COLUMN_LABELS[col_str]
    unit = unit_map.get(col_str, "") if unit_map else ""
    return _pretty_resource_label(col_str, unit=unit, include_unit=True)


def _rename_unique_columns(
    cols: list[str], unit_map: dict[str, str] | None = None
) -> list[str]:
    """Generate unique human-readable column headers preserving column order."""
    result: list[str] = []
    seen: dict[str, int] = {}
    for col in cols:
        base = _pretty_column_name(col, unit_map)
        count = seen.get(base, 0) + 1
        seen[base] = count
        result.append(base if count == 1 else f"{base} {count}")
    return result


def _fmt_currency(value: float | None) -> str:
    if value is None or pd.isna(value) or not math.isfinite(float(value)):
        return "—"
    v = float(value)
    if v < 0:
        return f"−${abs(v):,.2f}"
    return f"${v:,.2f}"


def _fmt_signed_currency(value: float) -> str:
    if not math.isfinite(value):
        return "—"
    if abs(value) < 0.005:
        return "$0.00"
    sign = "+" if value > 0 else "−"
    return f"{sign}${abs(value):,.2f}"


def _fmt_pct(value: float | None, decimals: int = 1) -> str:
    if value is None or pd.isna(value):
        return "—"
    v = float(value)
    if math.isinf(v):
        return "∞%"
    if not math.isfinite(v):
        return "—"
    return f"{v:.{decimals}f}%"


def _format_decision_value(val: object) -> str:
    if pd.isna(val):
        return "—"
    return "Stock" if int(round(float(val))) == 1 else "Skip"


def _format_bool_value(val: object) -> str:
    if pd.isna(val):
        return "—"
    return "Yes" if bool(val) else "No"


def _format_display_df(
    df: pd.DataFrame,
    unit_map: dict[str, str] | None = None,
    *,
    resource_col_include_unit: bool = False,
    format_decisions: bool = False,
    format_booleans: bool = True,
    format_item_ids: bool = True,
) -> pd.DataFrame:
    """Return a display-only copy of ``df`` with zero underscores in headers or row labels."""
    if df.empty:
        return df.copy()
    out = df.copy()
    umap = unit_map or {}
    if "resource" in out.columns:
        out["resource"] = [
            _pretty_resource_label(
                str(r),
                umap.get(str(r).strip(), ""),
                include_unit=resource_col_include_unit,
            )
            for r in out["resource"]
        ]
    if format_item_ids and "item_id" in out.columns:
        out["item_id"] = [_pretty_item_label(v) for v in out["item_id"]]
    if "blocking_constraints" in out.columns:
        out["blocking_constraints"] = [
            _pretty_blocking_list(v, umap) for v in out["blocking_constraints"]
        ]
    if format_item_ids and "stocked_items" in out.columns:
        out["stocked_items"] = [
            ", ".join(
                _pretty_item_label(part) for part in str(v).split(",") if part.strip()
            )
            if str(v).strip()
            else "None"
            for v in out["stocked_items"]
        ]
    if format_booleans:
        for bcol in ("binding", "feasible", "is_bottleneck"):
            if bcol in out.columns:
                out[bcol] = [_format_bool_value(v) for v in out[bcol]]
    if format_decisions:
        for dcol in ("unconstrained_q", "optimal_q"):
            if dcol in out.columns:
                out[dcol] = [_format_decision_value(v) for v in out[dcol]]
    out.columns = _rename_unique_columns([str(c) for c in out.columns], umap)
    return out


def _format_planner_solution_df(
    item_results: pd.DataFrame,
    unit_map: dict[str, str],
    *,
    show_all: bool,
    tail_exposure_map: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Format the Dashboard decisions table with true numeric columns and zero underscores."""
    if item_results.empty:
        return pd.DataFrame()
    df = item_results.copy()

    # Default sort: Stocked -> Capacity-Blocked -> Unprofitable, then Net Savings descending
    status_order = {"Stocked": 0, "Capacity-Blocked": 1, "Unprofitable": 2}
    if "decision_status" in df.columns:
        df["_sort_status"] = df["decision_status"].map(status_order).fillna(3)
        df = df.sort_values(
            by=["_sort_status", "net_savings"],
            ascending=[True, False],
            na_position="last",
        ).drop(columns=["_sort_status"])
    else:
        df = df.sort_values(by=["net_savings"], ascending=[False], na_position="last")
    df = df.reset_index(drop=True)

    exp_map = tail_exposure_map or {}
    tail_vals = (
        pd.Series(
            [exp_map.get(str(iid), np.nan) for iid in df["item_id"]],
            index=df.index,
            dtype=float,
        ).round(2)
        if exp_map
        else None
    )

    if not show_all:
        out = pd.DataFrame(index=df.index)
        out["Item ID"] = [_pretty_item_label(v) for v in df["item_id"]]
        if "decision_status" in df.columns:
            out["Status"] = df["decision_status"].astype(str)
        if "blocking_constraints" in df.columns:
            out["Blocking Constraint"] = [
                _pretty_blocking_list(v, unit_map) for v in df["blocking_constraints"]
            ]
        out["Demand Prob (%)"] = (pd.to_numeric(df["prob"], errors="coerce") * 100.0).round(1)
        out["Expected Cost ($)"] = pd.to_numeric(df["expected_cost"], errors="coerce").round(2)
        out["Net Savings if Stocked ($)"] = pd.to_numeric(df["net_savings"], errors="coerce").round(2)
        if tail_vals is not None:
            out["Tail Exposure ($)"] = tail_vals
        return out

    # Full technical view with true numeric dtypes (units in headers) and zero underscores
    out = pd.DataFrame(index=df.index)
    out["Item ID"] = [_pretty_item_label(v) for v in df["item_id"]]
    if "decision_status" in df.columns:
        out["Status"] = df["decision_status"].astype(str)
    if "blocking_constraints" in df.columns:
        out["Blocking Constraint"] = [
            _pretty_blocking_list(v, unit_map) for v in df["blocking_constraints"]
        ]
    out["Demand Prob (%)"] = (pd.to_numeric(df["prob"], errors="coerce") * 100.0).round(1)
    out["Underage Cost ($)"] = pd.to_numeric(df["underage_cost"], errors="coerce").round(2)
    out["Overage Cost ($)"] = pd.to_numeric(df["overage_cost"], errors="coerce").round(2)
    out["Critical Fractile (%)"] = (pd.to_numeric(df["critical_fractile"], errors="coerce") * 100.0).round(1)
    out["Net Savings if Stocked ($)"] = pd.to_numeric(df["net_savings"], errors="coerce").round(2)
    out["Unconstrained"] = [_format_decision_value(v) for v in df["unconstrained_q"]]
    out["Expected Underage ($)"] = pd.to_numeric(df["expected_underage"], errors="coerce").round(2)
    out["Expected Overage ($)"] = pd.to_numeric(df["expected_overage"], errors="coerce").round(2)
    out["Expected Cost ($)"] = pd.to_numeric(df["expected_cost"], errors="coerce").round(2)
    if tail_vals is not None:
        out["Tail Exposure ($)"] = tail_vals

    known = {
        "item_id",
        "decision_status",
        "blocking_constraints",
        "prob",
        "underage_cost",
        "overage_cost",
        "critical_fractile",
        "net_savings",
        "unconstrained_q",
        "optimal_q",
        "expected_underage",
        "expected_overage",
        "expected_cost",
    }
    extra_cols = [c for c in df.columns if c not in known]
    for col in extra_cols:
        header = _pretty_column_name(col, unit_map)
        if header in out.columns:
            header = f"{header} (Usage)"
        out[header] = pd.to_numeric(df[col], errors="coerce").round(2)
    return out


def _format_capacity_summary_df(capacity_results: pd.DataFrame) -> pd.DataFrame:
    """Format the Bottleneck Impact & Headroom table with true numeric columns and zero underscores."""
    if capacity_results.empty:
        return pd.DataFrame()
    umap = _resource_unit_map(capacity_results)
    out = pd.DataFrame(index=capacity_results.index)
    out["Resource"] = [
        _pretty_resource_label(str(r), umap.get(str(r).strip(), ""), include_unit=False)
        for r in capacity_results["resource"]
    ]
    out["Unit"] = capacity_results["unit"].fillna("").astype(str)
    out["Used"] = pd.to_numeric(capacity_results["used"], errors="coerce").round(2)
    out["Limit"] = pd.to_numeric(capacity_results["limit"], errors="coerce").round(2)
    out["Headroom"] = pd.to_numeric(capacity_results["slack"], errors="coerce").round(2)
    out["Utilization (%)"] = pd.to_numeric(capacity_results["utilization_pct"], errors="coerce").round(1)
    if "blocked_item_count" in capacity_results.columns:
        out["Blocked SKUs"] = pd.to_numeric(
            capacity_results["blocked_item_count"], errors="coerce"
        ).fillna(0).astype(int)
    if "bottleneck_status" in capacity_results.columns:
        out["Status"] = capacity_results["bottleneck_status"].astype(str)
    if "relax_cost_savings" in capacity_results.columns:
        raw_sav = pd.to_numeric(capacity_results["relax_cost_savings"], errors="coerce")
        out["Solo Savings ($)"] = raw_sav.where(raw_sav.isna() | (raw_sav > 1e-6), 0.0).round(2)
    return out


def _infer_column_decimals(
    series: pd.Series, min_dec: int = 1, max_dec: int = 2
) -> int:
    """Choose a uniform decimal count for a numeric column without truncating digits."""
    numeric = pd.to_numeric(series, errors="coerce")
    vals = numeric.to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return min_dec
    for dec in range(min_dec, max_dec):
        if not np.all(
            np.abs(vals - np.round(vals, dec)) <= 1e-6 * np.maximum(1.0, np.abs(vals))
        ):
            continue
        return dec
    return max_dec


def _fmt_fixed(val: object, decimals: int, *, thousands: bool = False) -> str:
    """Format a number to a fixed decimal count with no '-0.00' artifacts."""
    if val is None or pd.isna(val):
        return "—"
    v = float(val)
    if math.isinf(v):
        return "∞" if v > 0 else "−∞"
    if not math.isfinite(v):
        return "—"
    if abs(v) < 0.5 * (10.0 ** (-decimals)):
        v = 0.0
    if decimals == 0:
        return f"{int(round(v)):,}" if thousands else f"{int(round(v))}"
    return f"{v:,.{decimals}f}" if thousands else f"{v:.{decimals}f}"


def _badge_class_for_value(text: str) -> str | None:
    """Return CSS pill class for status/boolean badge text."""
    return {
        "Stocked": "tbl-pill tbl-pill-success",
        "Capacity-Blocked": "tbl-pill tbl-pill-warning",
        "Unprofitable": "tbl-pill tbl-pill-muted",
        "Active Bottleneck": "tbl-pill tbl-pill-danger",
        "Co-Limiting": "tbl-pill tbl-pill-warning",
        "Not Limiting": "tbl-pill tbl-pill-success",
        "Yes": "tbl-pill tbl-pill-success",
        "No": "tbl-pill tbl-pill-danger",
    }.get(text)


def _render_sortable_table(
    df: pd.DataFrame,
    col_specs: dict[str, dict[str, object]],
    *,
    max_height: str = "370px",
    empty_message: str = "No rows to display.",
    item_tags: dict[str, tuple[str, str]] | None = None,
):
    """Render a clean scrollable HTML table with fixed decimals and numeric sorting."""
    if df.empty:
        return ui.div(empty_message, class_="text-muted small py-3 px-2")

    cols = [str(c) for c in df.columns]
    tags_map = item_tags or {}
    header_cells = []
    for idx, col in enumerate(cols):
        spec = col_specs.get(col, {})
        is_num = bool(spec.get("is_numeric", False))
        sort_type = "num" if is_num else "str"
        th_cls = "sortable-th num-col" if is_num else "sortable-th"
        header_cells.append(
            ui.tags.th(
                col,
                ui.tags.span("", class_="sort-indicator"),
                class_=th_cls,
                data_col_idx=str(idx),
                data_sort_type=sort_type,
            )
        )

    body_rows = []
    for _, row in df.iterrows():
        cells = []
        for col in cols:
            raw = row[col]
            spec = col_specs.get(col, {})
            is_num = bool(spec.get("is_numeric", False))
            if is_num:
                dec = int(spec.get("decimals", 2))
                use_thousands = bool(spec.get("thousands", False))
                txt = _fmt_fixed(raw, dec, thousands=use_thousands)
                sort_val = (
                    ""
                    if (raw is None or pd.isna(raw) or not math.isfinite(float(raw)))
                    else f"{float(raw):.12g}"
                )
                cells.append(
                    ui.tags.td(txt, class_="num-cell", data_sort_val=sort_val)
                )
            else:
                txt = "—" if (raw is None or pd.isna(raw)) else str(raw)
                is_badge = bool(spec.get("is_badge", False))
                badge_cls = _badge_class_for_value(txt) if is_badge else None
                if badge_cls:
                    content: object = ui.tags.span(txt, class_=badge_cls)
                elif col == "Item ID" and txt in tags_map:
                    tag_lbl, tag_cls = tags_map[txt]
                    content = ui.span(
                        txt,
                        ui.tags.span(tag_lbl, class_=f"diff-tag {tag_cls}"),
                        class_="d-inline-flex align-items-center gap-1",
                    )
                else:
                    content = txt
                cells.append(
                    ui.tags.td(content, data_sort_val=txt.lower())
                )
        body_rows.append(ui.tags.tr(*cells))

    return ui.div(
        ui.tags.table(
            ui.tags.thead(ui.tags.tr(*header_cells)),
            ui.tags.tbody(*body_rows),
            class_="fmt-table",
        ),
        class_="fmt-table-wrap",
        style=f"max-height: {max_height};",
    )


def _format_editable_items_display(
    items_df: pd.DataFrame, unit_map: dict[str, str]
) -> tuple[pd.DataFrame, dict[str, int], list[int]]:
    """Format editable Items DataGrid with uniform decimals per numeric column."""
    out = _format_display_df(
        items_df, unit_map=unit_map, format_booleans=False, format_decisions=False
    )
    dec_map: dict[str, int] = {}
    num_col_indices: list[int] = []
    for idx, raw_col in enumerate(items_df.columns):
        raw_name = str(raw_col)
        if raw_name == "item_id":
            continue
        disp_col = str(out.columns[idx])
        if raw_name == "prob":
            dec = _infer_column_decimals(items_df[raw_col], min_dec=2, max_dec=3)
        elif raw_name in ("underage_cost", "overage_cost"):
            dec = 2
        else:
            dec = _infer_column_decimals(items_df[raw_col], min_dec=1, max_dec=2)
        dec_map[raw_name] = dec
        out[disp_col] = [_fmt_fixed(v, dec) for v in items_df[raw_col]]
        num_col_indices.append(idx)
    return out, dec_map, num_col_indices


def _format_editable_caps_display(
    caps_df: pd.DataFrame, unit_map: dict[str, str]
) -> tuple[pd.DataFrame, int, list[int]]:
    """Format editable Capacities DataGrid with uniform decimals on Limit."""
    out = _format_display_df(
        caps_df,
        unit_map=unit_map,
        resource_col_include_unit=False,
        format_booleans=False,
        format_decisions=False,
    )
    limit_dec = (
        _infer_column_decimals(caps_df["limit"], min_dec=1, max_dec=2)
        if "limit" in caps_df.columns
        else 1
    )
    num_col_indices: list[int] = []
    for idx, raw_col in enumerate(caps_df.columns):
        if str(raw_col) == "limit":
            disp_col = str(out.columns[idx])
            out[disp_col] = [_fmt_fixed(v, limit_dec) for v in caps_df[raw_col]]
            num_col_indices.append(idx)
    return out, limit_dec, num_col_indices


def _filter_solution_df(
    item_results: pd.DataFrame,
    status_filter: str = "all",
    blocker_filter: str = "all",
    search_text: str = "",
) -> pd.DataFrame:
    """Filter optimal stocking decisions by status, blocking constraint, and Item ID search."""
    if item_results.empty:
        return item_results.copy()
    df = item_results.copy()

    if status_filter and status_filter != "all" and "decision_status" in df.columns:
        df = df.loc[df["decision_status"].astype(str) == str(status_filter)]

    if blocker_filter and blocker_filter != "all" and "blocking_constraints" in df.columns:
        target = str(blocker_filter).strip()
        mask = [
            target in [p.strip() for p in str(val or "").split(",") if p.strip()]
            for val in df["blocking_constraints"]
        ]
        df = df.loc[mask]

    query = str(search_text or "").strip().lower()
    if query and "item_id" in df.columns:
        mask = [
            query in str(raw_id).lower() or query in _pretty_item_label(raw_id).lower()
            for raw_id in df["item_id"]
        ]
        df = df.loc[mask]

    return df.reset_index(drop=True)


def _build_tradeoff_resource_lines(
    item_row: pd.Series,
    capacity_results: pd.DataFrame,
    status_name: str,
    max_lines: int = 8,
) -> str:
    """Build an HTML '<br>'-joined breakdown of all resource usages for a scatter hover tooltip."""
    entries: list[tuple[bool, str]] = []
    for _, crow in capacity_results.iterrows():
        r_raw = str(crow["resource"])
        if r_raw not in item_row.index:
            continue
        unit = str(crow["unit"]) if pd.notna(crow["unit"]) else ""
        r_label = _pretty_resource_label(r_raw, unit, include_unit=False)
        usage = float(item_row[r_raw])
        usage_txt = f"{usage:.1f} {unit}".strip()
        limit = float(crow["limit"]) if pd.notna(crow["limit"]) else 0.0
        slack = float(crow["slack"]) if pd.notna(crow["slack"]) else 0.0

        is_blocker = False
        if status_name == "Capacity-Blocked":
            headroom_txt = f"{slack:.1f} {unit}".strip()
            if usage > slack + 1e-6:
                is_blocker = True
                line = (
                    f"<b>• {r_label}: {usage_txt} "
                    f"(exceeds {headroom_txt} headroom — Blocking)</b>"
                )
            else:
                line = f"• {r_label}: {usage_txt} (fits in {headroom_txt} headroom)"
        elif status_name == "Stocked":
            if limit > 0.0:
                pct = 100.0 * usage / limit
                line = f"• {r_label}: {usage_txt} ({pct:.1f}% of limit)"
            else:
                line = f"• {r_label}: {usage_txt} (limit 0)"
        else:
            line = f"• {r_label}: {usage_txt}"
        entries.append((is_blocker, line))

    if status_name == "Capacity-Blocked":
        # Sort blocking constraints to the top while preserving order within groups
        entries.sort(key=lambda pair: (0 if pair[0] else 1))

    lines = [line for _, line in entries]
    if len(lines) > max_lines:
        overflow = len(lines) - max_lines
        lines = lines[:max_lines] + [f"• + {overflow} more resource(s)"]
    return "<br>".join(lines)


def _resource_choices(caps_df: pd.DataFrame) -> dict[str, str]:
    """Return {raw_resource: pretty_label} dict for Shiny select inputs."""
    if caps_df.empty or "resource" not in caps_df.columns:
        return {}
    umap = _resource_unit_map(caps_df)
    choices: dict[str, str] = {}
    for res in caps_df["resource"].astype(str).tolist():
        choices[res] = _pretty_resource_label(res, umap.get(res, ""), include_unit=True)
    return choices


def _slider_bounds_and_step(
    total_possible: float,
) -> tuple[float, float, float]:
    """Compute (min, max, step) for a capacity slider capped at the sum over all items."""
    slider_max = round(max(0.0, float(total_possible)), 4)
    if slider_max == 0.0:
        return 0.0, 0.0, 1.0
    if slider_max >= 500.0 and math.isclose(slider_max % 10.0, 0.0, abs_tol=1e-6):
        step = 10.0
    elif slider_max >= 200.0 and math.isclose(slider_max % 5.0, 0.0, abs_tol=1e-6):
        step = 5.0
    elif slider_max >= 20.0 and math.isclose(slider_max % 1.0, 0.0, abs_tol=1e-6):
        step = 1.0
    elif math.isclose((slider_max * 2.0) % 1.0, 0.0, abs_tol=1e-6):
        step = 0.5
    else:
        step = 0.1
    return 0.0, float(slider_max), float(step)


def _total_resource_usage_map(items_df: pd.DataFrame, caps_df: pd.DataFrame) -> dict[str, float]:
    """Compute each resource's total usage if all items in items_df were stocked."""
    if items_df.empty or caps_df.empty:
        return {}
    try:
        items, caps = validate_inputs(items_df, caps_df)
    except ValidationError:
        return {}
    return {
        str(r): float(np.sum(items[r].to_numpy(dtype=float)))
        for r in caps["resource"].tolist()
    }


def _format_plan_swap(added_raw: object, removed_raw: object) -> str:
    """Format SKU additions/removals into a concise zero-underscore planner string."""
    added = [
        _pretty_item_label(p)
        for p in str(added_raw or "").split(",")
        if p.strip()
    ]
    removed = [
        _pretty_item_label(p)
        for p in str(removed_raw or "").split(",")
        if p.strip()
    ]
    if added and removed:
        return f"Swap {', '.join(removed)} → {', '.join(added)}"
    if added:
        return f"Add {', '.join(added)}"
    if removed:
        return f"Drop {', '.join(removed)}"
    return "No plan change"


def _build_cost_bridge_figure(res: SolveResult | None) -> go.Figure:
    """Build the 5-step Executive Cost Bridge waterfall chart."""
    if res is None or res.total_expected_cost is None:
        return _empty_figure(
            "Resolve a feasible scenario to view the Executive Cost Bridge.",
            height=265,
        )

    do_nothing = float(res.baseline_do_nothing_cost)
    optimal = float(res.total_expected_cost)
    unconstrained = float(res.unconstrained_expected_cost)
    savings_captured = optimal - do_nothing          # negative bar = cost reduction
    constraint_gap = unconstrained - optimal         # negative bar when constrained > ideal

    gap_label = "Limits & Risk Gap" if res.risk_aversion > 0.0 else "Constraint Gap"
    labels = [
        "Do-Nothing Cost",
        "Savings from Plan",
        "Optimal Plan Cost",
        gap_label,
        "Unconstrained Ideal",
    ]
    measures = ["absolute", "relative", "total", "relative", "total"]
    values = [do_nothing, savings_captured, 0.0, constraint_gap, 0.0]
    texts = [
        _fmt_currency(do_nothing),
        _fmt_signed_currency(savings_captured),
        _fmt_currency(optimal),
        _fmt_signed_currency(constraint_gap),
        _fmt_currency(unconstrained),
    ]
    hover_details = [
        f"Expected cost if nothing is stocked: {_fmt_currency(do_nothing)}",
        f"Expected cost avoided by stocking {res.items_stocked} item(s): {_fmt_currency(max(0.0, do_nothing - optimal))}",
        f"Actual expected cost under active constraints: {_fmt_currency(optimal)}",
        f"Additional expected cost above unconstrained ideal: {_fmt_currency(max(0.0, optimal - unconstrained))}",
        f"Theoretical minimum expected cost with unlimited capacity: {_fmt_currency(unconstrained)}",
    ]

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=texts,
            textposition="outside",
            textfont={"size": 11, "color": "#1e293b"},
            connector={"line": {"color": "#cbd5e1", "width": 1.5, "dash": "dot"}},
            increasing={"marker": {"color": COLOR_DANGER}},
            decreasing={"marker": {"color": COLOR_STOCKED}},
            totals={"marker": {"color": COLOR_PRIMARY}},
            customdata=hover_details,
            hovertemplate="<b>%{x}</b><br>%{customdata}<extra></extra>",
        )
    )
    y_max = max(do_nothing, optimal, unconstrained, 1.0) * 1.18
    fig.update_layout(
        yaxis_title="Expected Cost ($)",
        yaxis_range=[0, y_max],
        margin={"l": 18, "r": 18, "t": 22, "b": 38},
        height=265,
        template="plotly_white",
        showlegend=False,
    )
    return fig


def _empty_figure(message: str = "No feasible solution to display.", height: int = 280) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 13, "color": COLOR_SLATE},
    )
    fig.update_layout(
        xaxis={"visible": False},
        yaxis={"visible": False},
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        height=height,
        template="plotly_white",
    )
    return fig


TYPE2_BETA_TOOLTIP = (
    "The minimum share of total expected customer demand that your "
    "stocked items must cover. For example, β = 0.80 means your stocking plan must "
    "cover at least 80% of expected demand across all items combined. "
    "Set to 0.00 to turn off this minimum."
)

TYPE1_BETA_TOOLTIP = (
    "The minimum chance of having zero stockouts across EVERY item "
    "at the same time (assuming item demands are independent). This is much stricter "
    "than Fill Rate — even β = 0.25 can require stocking most likely-to-sell items. "
    "Set to 0.00 to turn off this minimum."
)

SOLO_SAVINGS_TOOLTIP = (
    "Expected cost reduction unlocked by expanding ONLY this constraint while all "
    "other limits stay fixed. Co-Limiting constraints show $0.00 solo savings because "
    "another tight constraint still blocks the same profitable items — check Blocked SKUs "
    "to see how many items each constraint is holding back."
)

RISK_AVERSION_TOOLTIP = (
    "Controls how much weight to place on avoiding worst-case demand outcomes versus "
    "minimizing average cost. At 0.00 the model optimizes purely for expected cost "
    "(risk-neutral). Higher values penalize tail losses (CVaR), accepting a small "
    "increase in average cost to reduce severe downside exposure."
)

CVAR_ALPHA_TOOLTIP = (
    "Defines the worst tail of demand outcomes that CVaR protects against. For example, "
    "α = 0.95 focuses on the worst 5% of realized cost outcomes (1 − 0.95 = 5%). "
    "Higher α targets rarer, more extreme cost spikes."
)

CVAR_CARD_TOOLTIP = (
    "Summarizes the distribution of total realized cost across demand outcomes. "
    "Typical Period is the expected cost across all outcomes. Bad Period Avg (CVaR) "
    "is the average realized cost within the worst (1 − α) fraction of outcomes. "
    "Expand Technical Risk Statistics below the chart for VaR, standard deviation, "
    "and the theoretical worst-case ceiling with its probability."
)

RISK_POSTURE_PRESETS: dict[str, float] = {
    "cost_focused": 0.00,
    "balanced": 0.35,
    "protective": 0.70,
    "max_protection": 1.00,
}

RISK_POSTURE_LABELS: dict[str, str] = {
    "cost_focused": "Cost-Focused",
    "balanced": "Balanced",
    "protective": "Protective",
    "max_protection": "Max Protection",
}


def _posture_key_for_lambda(lam: float) -> str | None:
    for key, val in RISK_POSTURE_PRESETS.items():
        if abs(float(lam) - val) < 1e-6:
            return key
    return None


def _posture_display_name(lam: float) -> str:
    key = _posture_key_for_lambda(lam)
    if key is not None:
        return RISK_POSTURE_LABELS[key]
    return f"Custom (λ = {float(lam):.2f})"


def _tail_frequency_phrase(alpha: float) -> str:
    tail_p = max(1e-6, 1.0 - float(alpha))
    tail_pct = 100.0 * tail_p
    if abs(float(alpha) - 0.50) < 1e-6:
        return "worse-than-typical period (worst 50%)"
    one_in = 1.0 / tail_p
    if abs(one_in - round(one_in)) < 0.05:
        n_int = int(round(one_in))
        prefix = "extreme" if n_int >= 50 else "bad"
        return f"{prefix} 1-in-{n_int} period (worst {tail_pct:.0f}%)"
    return f"bad period (worst {tail_pct:.0f}%)"


def _tail_short_label(alpha: float) -> str:
    tail_p = max(1e-6, 1.0 - float(alpha))
    tail_pct = 100.0 * tail_p
    if abs(float(alpha) - 0.50) < 1e-6:
        return "Worst 50% Avg"
    one_in = 1.0 / tail_p
    if one_in > 2.05 and abs(one_in - round(one_in)) < 0.05:
        return f"Worst 1-in-{int(round(one_in))} Avg"
    return f"Worst {tail_pct:.0f}% Avg"


def _format_odds(prob: float | None, eval_method: str) -> str:
    if prob is None or not math.isfinite(prob) or prob <= 0.0:
        return ""
    if eval_method != "exact":
        return f"~{100.0 * prob:.2f}% in sample" if prob >= 1e-4 else "< 0.01% in sample"
    if prob >= 0.01:
        return f"{100.0 * prob:.1f}% chance"
    one_in = 1.0 / prob
    if one_in >= 1e9:
        return f"1 in {one_in / 1e9:.1f}B chance"
    if one_in >= 1e6:
        return f"1 in {one_in / 1e6:.1f}M chance"
    if one_in >= 1e3:
        return f"1 in {one_in / 1e3:.1f}K chance"
    return f"1 in {one_in:,.0f} chance"


def _find_frontier_knee(feas_df: pd.DataFrame) -> dict[str, object] | None:
    """Identify the best tradeoff (knee) point on the Mean-CVaR frontier.

    Compares each feasible point with lambda > 0 against the lambda = 0 baseline
    and returns the point achieving the highest bad-period CVaR reduction per $1
    of extra expected cost (or strictly dominating with zero extra expected cost).
    """
    if feas_df.empty or len(feas_df) < 2:
        return None
    ordered = feas_df.sort_values("risk_aversion", ascending=True).reset_index(drop=True)
    base = ordered.iloc[0]
    base_exp = float(base["expected_cost"])
    base_cvar = float(base["cvar_cost"])
    if not (math.isfinite(base_exp) and math.isfinite(base_cvar)):
        return None

    best: dict[str, object] | None = None
    best_score = -1.0
    for idx in range(1, len(ordered)):
        row = ordered.iloc[idx]
        lam = float(row["risk_aversion"])
        exp_val = float(row["expected_cost"])
        cvar_val = float(row["cvar_cost"])
        if not (math.isfinite(exp_val) and math.isfinite(cvar_val)):
            continue
        cvar_red = base_cvar - cvar_val
        if cvar_red <= 0.01:
            continue
        extra_exp = exp_val - base_exp
        if extra_exp <= 0.01:
            score = float("inf")
            ratio = float("inf")
        else:
            ratio = cvar_red / extra_exp
            score = ratio
        if score > best_score or (
            math.isinf(score)
            and math.isinf(best_score)
            and best is not None
            and cvar_red > float(best["cvar_reduction"])
        ):
            best_score = score
            best = {
                "risk_aversion": lam,
                "expected_cost": exp_val,
                "cvar_cost": cvar_val,
                "extra_expected": max(0.0, extra_exp),
                "cvar_reduction": cvar_red,
                "ratio": ratio,
                "stocked_items": str(row.get("stocked_items", "")),
            }
    return best


def _build_executive_brief_text(
    res: SolveResult | None,
    base_res: SolveResult | None = None,
    options: SolveOptions | None = None,
) -> str:
    """Generate a concise, copy-ready Markdown executive brief for planners."""
    if res is None or res.total_expected_cost is None:
        return "No feasible stocking plan is available under the current constraints."

    posture = _posture_display_name(res.risk_aversion)
    freq = _tail_frequency_phrase(res.cvar_alpha)
    short_tail = _tail_short_label(res.cvar_alpha)
    exp_val = float(res.total_expected_cost)
    cvar_val = float(res.cvar_cost) if res.cvar_cost is not None else exp_val
    exposure = cvar_val - exp_val
    exp_pct = (100.0 * exposure / exp_val) if exp_val > 1e-6 else 0.0

    lines: list[str] = [
        "# Stocking Decision Executive Brief",
        "",
        f"- **Risk Posture:** {posture} (tail focus: {freq})",
        f"- **Plan Coverage:** {res.items_stocked} of {res.total_items} SKUs stocked "
        f"({100.0 * res.items_stocked / max(res.total_items, 1):.0f}% of catalog)",
        f"- **Typical Period (Expected Cost):** {_fmt_currency(exp_val)} "
        f"(Underage {_fmt_currency(res.expected_underage_cost)}, "
        f"Overage {_fmt_currency(res.expected_overage_cost)})",
        f"- **Bad Period ({short_tail}):** {_fmt_currency(cvar_val)} "
        f"(+{_fmt_currency(exposure)} / +{exp_pct:.0f}% tail cost exposure)",
    ]

    if options is not None:
        sl_parts: list[str] = []
        if options.min_fill_rate is not None and options.min_fill_rate > 0.0:
            sl_parts.append(f"Fill Rate ≥ {100.0 * options.min_fill_rate:.0f}%")
        if options.min_joint_service_level is not None and options.min_joint_service_level > 0.0:
            sl_parts.append(f"Joint SL ≥ {100.0 * options.min_joint_service_level:.0f}%")
        if sl_parts:
            lines.append(f"- **Active Service-Level Targets:** {', '.join(sl_parts)}")

    if base_res is not None and base_res.total_expected_cost is not None:
        d_exp = exp_val - float(base_res.total_expected_cost)
        diff_parts = [f"Expected Cost {_fmt_signed_currency(d_exp)}"]
        if (
            res.cvar_cost is not None
            and base_res.cvar_cost is not None
            and abs(res.cvar_alpha - base_res.cvar_alpha) < 1e-6
        ):
            diff_parts.append(
                f"Bad-Period Cost {_fmt_signed_currency(cvar_val - float(base_res.cvar_cost))}"
            )
        lines.append(f"- **vs. Pinned Baseline:** {' · '.join(diff_parts)}")

    # Top Capacity Opportunity
    lines.extend(["", "## System Improvement Opportunity"])
    cap_df = res.capacity_results
    primary = cap_df.loc[cap_df["bottleneck_status"] == "Active Bottleneck"] if not cap_df.empty else pd.DataFrame()
    if not primary.empty:
        best = primary.sort_values(
            by=["relax_cost_savings", "relax_roi_per_unit"],
            ascending=[False, False],
            na_position="last",
        ).iloc[0]
        pretty_r = _pretty_resource_label(str(best["resource"]), str(best["unit"]), include_unit=False)
        unit = str(best["unit"]) if pd.notna(best["unit"]) else ""
        extra = float(best["relax_extra_capacity"]) if pd.notna(best["relax_extra_capacity"]) else 0.0
        new_lim = float(best["limit"]) + extra
        sav = float(best["relax_cost_savings"])
        roi = float(best["relax_roi_per_unit"]) if pd.notna(best["relax_roi_per_unit"]) else float("nan")
        swap_txt = _format_plan_swap(best.get("relax_added_items", ""), best.get("relax_removed_items", ""))
        metric_lbl = "Mean–CVaR objective" if res.risk_aversion > 0.0 else "expected cost"
        roi_str = (
            f" ({_fmt_currency(roi)}/{unit})" if (math.isfinite(roi) and unit) else ""
        )
        lines.append(
            f"- **Top Move:** Expand {pretty_r} by +{extra:,.1f} {unit} (to {new_lim:,.1f} {unit}) "
            f"to improve {metric_lbl} by {_fmt_currency(sav)}{roi_str}."
        )
        lines.append(f"- **Resulting Plan Change:** {swap_txt}")
    elif not cap_df.empty and bool(cap_df["is_bottleneck"].any()):
        joint = cap_df.loc[cap_df["is_bottleneck"]]
        names = ", ".join(
            _pretty_resource_label(str(r), str(u), include_unit=False)
            for r, u in zip(joint["resource"], joint["unit"])
        )
        lines.append(
            f"- **Joint Bottleneck:** Expand {names} together to unlock up to "
            f"{_fmt_currency(res.bottleneck_cost)} in expected cost reduction."
        )
    else:
        lines.append("- Current capacity limits are not blocking any profitable items.")

    # Top Tail-Risk Exposure Drivers
    if exposure > 0.01 and res.item_risk_drivers:
        ranked = sorted(
            res.item_risk_drivers,
            key=lambda d: float(d.get("tail_exposure_contrib", 0.0)),
            reverse=True,
        )
        top = [d for d in ranked if float(d.get("tail_exposure_contrib", 0.0)) > 0.01][:3]
        if top:
            top_pct = min(100.0, 100.0 * sum(float(d["tail_exposure_contrib"]) for d in top) / exposure)
            lines.extend(["", f"## Top Tail-Risk Exposure Drivers ({top_pct:.0f}% of +{_fmt_currency(exposure)} exposure)"])
            for d in top:
                lbl = _pretty_item_label(str(d["item_id"]))
                note = "stockout risk, skipped" if d["risk_type"] == "underage" else "overage risk, stocked"
                lines.append(f"- **{lbl}:** +{_fmt_currency(float(d['tail_exposure_contrib']))} ({note})")

    # Stocking Plan Lists
    stocked = [
        _pretty_item_label(i)
        for i in res.item_results.loc[res.item_results["optimal_q"] == 1, "item_id"].tolist()
    ]
    blocked = [
        _pretty_item_label(i)
        for i in res.item_results.loc[
            res.item_results["decision_status"] == "Capacity-Blocked", "item_id"
        ].tolist()
    ]
    lines.extend(["", "## Stocking Decisions"])
    lines.append(f"- **Stock ({len(stocked)}):** {', '.join(stocked) if stocked else 'None'}")
    lines.append(f"- **Capacity-Blocked ({len(blocked)}):** {', '.join(blocked) if blocked else 'None'}")
    return "\n".join(lines)


def _build_executive_brief_preview_ui(
    res: SolveResult | None,
    base_res: SolveResult | None = None,
    options: SolveOptions | None = None,
) -> ui.TagChild:
    """Build a structured HTML preview for the Executive Brief modal alongside PDF download."""
    brief_md = _build_executive_brief_text(res, base_res=base_res, options=options)
    plain_text_drawer = ui.tags.details(
        ui.tags.summary(
            "Show plain-text summary (for Copy Text)",
            class_="small text-muted brief-details-summary",
        ),
        ui.tags.textarea(
            brief_md,
            id="exec_brief_text",
            readonly=True,
            class_="brief-textarea brief-textarea-compact mt-2",
        ),
        class_="mt-2",
    )

    if res is None or res.total_expected_cost is None:
        msg = (
            res.message
            if (res is not None and res.message)
            else "No feasible stocking plan is available under the current constraints."
        )
        return ui.div(
            ui.div(
                ui.tags.strong("No Feasible Stocking Plan"),
                ui.p(msg, class_="mb-0 small mt-1"),
                class_="alert alert-danger py-2 px-3 mb-2",
            ),
            ui.p(
                "Download PDF will still produce a one-page diagnostic brief summarizing the active settings and constraints.",
                class_="small text-muted mb-1",
            ),
            plain_text_drawer,
        )

    posture = _posture_display_name(res.risk_aversion)
    freq = _tail_frequency_phrase(res.cvar_alpha)
    short_tail = _tail_short_label(res.cvar_alpha)
    exp_val = float(res.total_expected_cost)
    cvar_val = float(res.cvar_cost) if res.cvar_cost is not None else exp_val
    exposure = cvar_val - exp_val
    exp_pct = (100.0 * exposure / exp_val) if exp_val > 1e-6 else 0.0
    cov_pct = 100.0 * res.items_stocked / max(res.total_items, 1)
    fill_str = _fmt_pct(100.0 * res.achieved_fill_rate) if res.achieved_fill_rate is not None else "—"
    jsl_str = (
        _fmt_pct(100.0 * res.achieved_joint_service_level)
        if res.achieved_joint_service_level is not None
        else "—"
    )

    # Stocking summary
    status_counts = (
        res.item_results["decision_status"].value_counts().to_dict()
        if not res.item_results.empty
        else {}
    )
    blocked_cnt = int(status_counts.get("Capacity-Blocked", 0))
    unprof_cnt = int(status_counts.get("Unprofitable", 0))
    stocking_body = (
        f"Stocks {res.items_stocked} of {res.total_items} SKUs ({cov_pct:.0f}%), "
        f"with {blocked_cnt} capacity-blocked and {unprof_cnt} unprofitable. "
        f"Fill Rate: {fill_str} · Joint SL: {jsl_str}."
    )

    # Bottleneck summary
    cap_df = res.capacity_results
    primary = (
        cap_df.loc[cap_df["bottleneck_status"] == "Active Bottleneck"]
        if not cap_df.empty and "bottleneck_status" in cap_df.columns
        else pd.DataFrame()
    )
    if not primary.empty:
        best = primary.sort_values(
            by=["relax_cost_savings", "relax_roi_per_unit"],
            ascending=[False, False],
            na_position="last",
        ).iloc[0]
        pretty_r = _pretty_resource_label(str(best["resource"]), str(best["unit"]), include_unit=False)
        unit = str(best["unit"]) if pd.notna(best["unit"]) else ""
        extra = float(best["relax_extra_capacity"]) if pd.notna(best["relax_extra_capacity"]) else 0.0
        sav = float(best["relax_cost_savings"]) if pd.notna(best["relax_cost_savings"]) else 0.0
        swap_txt = _format_plan_swap(best.get("relax_added_items", ""), best.get("relax_removed_items", ""))
        bottleneck_body = (
            f"Top move: expand {pretty_r} by +{extra:,.1f} {unit} "
            f"for {_fmt_currency(sav)} savings ({swap_txt})."
        )
    elif not cap_df.empty and bool(cap_df["is_bottleneck"].any()):
        joint = cap_df.loc[cap_df["is_bottleneck"]]
        names = ", ".join(
            _pretty_resource_label(str(r), str(u), include_unit=False)
            for r, u in zip(joint["resource"], joint["unit"])
        )
        bottleneck_body = (
            f"Joint bottleneck: expand {names} together to unlock up to "
            f"{_fmt_currency(res.bottleneck_cost)} in expected cost reduction."
        )
    else:
        bottleneck_body = "Current capacity limits are not blocking any profitable items."

    # Risk summary
    top_drv_txt = ""
    if exposure > 0.01 and res.item_risk_drivers:
        ranked = sorted(
            res.item_risk_drivers,
            key=lambda d: float(d.get("tail_exposure_contrib", 0.0)),
            reverse=True,
        )
        top = [d for d in ranked if float(d.get("tail_exposure_contrib", 0.0)) > 0.01][:2]
        if top:
            bits = ", ".join(
                f"{_pretty_item_label(str(d['item_id']))} (+{_fmt_currency(float(d['tail_exposure_contrib']))})"
                for d in top
            )
            top_drv_txt = f" Top drivers: {bits}."
    risk_body = (
        f"{posture} posture ({freq}). "
        f"{short_tail} is {_fmt_currency(cvar_val)} (+{_fmt_currency(exposure)} / +{exp_pct:.0f}% exposure)."
        f"{top_drv_txt}"
    )

    # Optional baseline diff pill
    baseline_note = None
    if base_res is not None and base_res.total_expected_cost is not None:
        d_exp = exp_val - float(base_res.total_expected_cost)
        diff_parts = [f"Expected Cost {_fmt_signed_currency(d_exp)}"]
        if (
            res.cvar_cost is not None
            and base_res.cvar_cost is not None
            and abs(res.cvar_alpha - base_res.cvar_alpha) < 1e-6
        ):
            diff_parts.append(
                f"Bad-Period Cost {_fmt_signed_currency(cvar_val - float(base_res.cvar_cost))}"
            )
        baseline_note = ui.div(
            ui.tags.strong("vs. Pinned Baseline: "),
            ui.span(" · ".join(diff_parts)),
            class_="brief-baseline-pill",
        )

    return ui.div(
        ui.p(
            "Download a boardroom-ready PDF report containing the KPI snapshot, cost bridge chart, "
            "prioritized stocking plan table, capacity utilization chart & bottleneck diagnostics, "
            "realized cost distribution histogram, and tail-risk exposure drivers.",
            class_="small text-muted mb-2",
        ),
        ui.div(
            ui.div(
                ui.div("Expected Cost", class_="brief-kpi-label"),
                ui.div(_fmt_currency(exp_val), class_="brief-kpi-value text-primary"),
                class_="brief-kpi-item",
            ),
            ui.div(
                ui.div(short_tail, class_="brief-kpi-label"),
                ui.div(_fmt_currency(cvar_val), class_="brief-kpi-value text-danger"),
                class_="brief-kpi-item",
            ),
            ui.div(
                ui.div("Plan Coverage", class_="brief-kpi-label"),
                ui.div(f"{res.items_stocked} / {res.total_items} SKUs", class_="brief-kpi-value text-success"),
                class_="brief-kpi-item",
            ),
            ui.div(
                ui.div("Fill Rate", class_="brief-kpi-label"),
                ui.div(fill_str, class_="brief-kpi-value"),
                class_="brief-kpi-item",
            ),
            class_="brief-kpi-strip",
        ),
        baseline_note,
        ui.div(
            ui.div(
                ui.div("1. Stocking Plan", class_="brief-preview-title"),
                ui.div(stocking_body, class_="brief-preview-body"),
                class_="brief-preview-card",
            ),
            ui.div(
                ui.div("2. Bottlenecks & Next Action", class_="brief-preview-title"),
                ui.div(bottleneck_body, class_="brief-preview-body"),
                class_="brief-preview-card",
            ),
            ui.div(
                ui.div("3. Demand Risk Analysis", class_="brief-preview-title"),
                ui.div(risk_body, class_="brief-preview-body"),
                class_="brief-preview-card",
            ),
            class_="brief-preview-grid",
        ),
        plain_text_drawer,
    )


def _build_cost_distribution_figure(
    res: SolveResult | None,
    base_res: SolveResult | None = None,
) -> go.Figure:
    """Build weighted realized cost histogram with tail shading and VaR/CVaR markers."""
    if (
        res is None
        or res.realized_losses is None
        or res.realized_weights is None
        or len(res.realized_losses) == 0
    ):
        return _empty_figure(
            "Resolve a feasible plan to view the realized cost distribution.",
            height=330,
        )

    losses = np.asarray(res.realized_losses, dtype=float)
    weights = np.asarray(res.realized_weights, dtype=float)
    weights = weights / float(weights.sum())

    all_losses = losses
    has_base = (
        base_res is not None
        and base_res.realized_losses is not None
        and base_res.realized_weights is not None
        and len(base_res.realized_losses) > 0
    )
    if has_base:
        b_losses = np.asarray(base_res.realized_losses, dtype=float)  # type: ignore[union-attr]
        b_weights = np.asarray(base_res.realized_weights, dtype=float)  # type: ignore[union-attr]
        b_weights = b_weights / float(b_weights.sum())
        all_losses = np.concatenate([losses, b_losses])

    lo = float(np.min(all_losses))
    hi = float(np.max(all_losses))
    if hi - lo <= 1e-6:
        lo = max(0.0, lo - 25.0)
        hi = hi + 25.0

    # Choose crisp binning that avoids tiny gaps on discrete catalogs
    n_bins = min(28, max(12, int(round(math.sqrt(len(np.unique(np.round(all_losses, 2)))) * 2.2))))
    edges = np.linspace(lo, hi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = edges[1:] - edges[:-1]
    cur_hist, _ = np.histogram(losses, bins=edges, weights=weights)
    cur_pct = 100.0 * cur_hist

    alpha = float(res.cvar_alpha)
    tail_pct = int(round(100.0 * (1.0 - alpha)))
    var_val = float(res.var_cost) if res.var_cost is not None else float("nan")
    cvar_val = float(res.cvar_cost) if res.cvar_cost is not None else float("nan")
    exp_val = float(res.total_expected_cost) if res.total_expected_cost is not None else float("nan")

    is_tail = centers >= (var_val - 1e-6) if math.isfinite(var_val) else np.zeros(n_bins, dtype=bool)
    bar_colors = [
        "rgba(220, 38, 38, 0.78)" if t else "rgba(37, 99, 235, 0.72)"
        for t in is_tail
    ]
    bin_labels = [
        f"${edges[i]:,.0f} – ${edges[i + 1]:,.0f}" for i in range(n_bins)
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=centers,
            y=cur_pct,
            width=widths * 0.92,
            marker_color=bar_colors,
            marker_line_width=0,
            name="Current Plan (Red = Worst Tail)",
            customdata=bin_labels,
            hovertemplate=(
                "<b>Realized Cost: %{customdata}</b><br>"
                "Probability: %{y:.2f}%<extra></extra>"
            ),
        )
    )

    if has_base:
        base_hist, _ = np.histogram(b_losses, bins=edges, weights=b_weights)
        base_pct = 100.0 * base_hist
        fig.add_trace(
            go.Scatter(
                x=centers,
                y=base_pct,
                mode="lines",
                line={"color": "#475569", "width": 2.2, "dash": "dash"},
                name="Pinned Baseline",
                customdata=bin_labels,
                hovertemplate=(
                    "<b>Baseline (%{customdata})</b><br>"
                    "Probability: %{y:.2f}%<extra></extra>"
                ),
            )
        )

    # 2 clean vertical reference lines: Typical (Expected Cost) and Bad-Period Avg (CVaR)
    y_max = float(np.max(cur_pct)) if len(cur_pct) else 10.0
    if has_base:
        y_max = max(y_max, float(np.max(base_pct)) if len(base_pct) else 10.0)
    y_headroom = max(y_max * 1.24, 5.0)

    short_lbl = _tail_short_label(alpha)
    markers: list[tuple[float, str, str, str]] = []
    if math.isfinite(exp_val):
        markers.append(
            (exp_val, f"Typical (Expected)<br>{_fmt_currency(exp_val)}", COLOR_PRIMARY, "solid")
        )
    if math.isfinite(cvar_val):
        markers.append(
            (cvar_val, f"{short_lbl}<br>{_fmt_currency(cvar_val)}", COLOR_DANGER, "dot")
        )

    markers.sort(key=lambda t: t[0])
    for idx, (x_pos, label_txt, color, dash_style) in enumerate(markers):
        fig.add_vline(
            x=x_pos,
            line_color=color,
            line_width=2.2,
            line_dash=dash_style,
        )
        y_slot = 0.98 if idx == 0 else 0.84
        fig.add_annotation(
            x=x_pos,
            y=y_slot,
            yref="paper",
            text=label_txt,
            showarrow=False,
            font={"size": 10.5, "color": color},
            bgcolor="rgba(255,255,255,0.94)",
            bordercolor=color,
            borderwidth=1,
            borderpad=4,
        )

    freq_caption = _tail_frequency_phrase(alpha)
    fig.update_layout(
        xaxis_title=f"Total Realized Cost ($)  —  Red bars = {freq_caption}",
        yaxis_title="Outcome Probability (%)",
        yaxis={"range": [0, y_headroom]},
        bargap=0.06,
        margin={"l": 20, "r": 20, "t": 34, "b": 46},
        height=320,
        template="plotly_white",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    return fig


def _label_with_help(text: str, tooltip_text: str, *, placement: str = "right"):
    """Render a label followed by a compact '?' icon with a hover tooltip."""
    return ui.span(
        text,
        ui.tooltip(
            ui.span("?", class_="help-q-icon", role="img", aria_label="Help"),
            tooltip_text,
            placement=placement,
        ),
        class_="d-inline-flex align-items-center",
    )


def _sl_progress_bar(
    title: str,
    achieved: float | None,
    target: float | None,
    enforced: bool,
    feasible: bool,
    tooltip_text: str | None = None,
):
    """Build a visual Achieved vs Target service-level progress bar."""
    ach_pct = None if achieved is None else max(0.0, min(100.0, 100.0 * float(achieved)))
    tgt_pct = None if target is None else max(0.0, min(100.0, 100.0 * float(target)))
    ach_label = f"{ach_pct:.1f}%" if ach_pct is not None else "n/a"

    if enforced and tgt_pct is not None:
        satisfied = feasible and ach_pct is not None and ach_pct >= tgt_pct - 1e-4
        badge_cls = "sl-badge-ok" if satisfied else "sl-badge-fail"
        badge_txt = "Satisfied" if satisfied else "Infeasible"
        bar_color = COLOR_STOCKED if satisfied else COLOR_DANGER
        meta_txt = f"Achieved {ach_label} vs. Target {tgt_pct:.0f}%"
    else:
        badge_cls = "sl-badge-info"
        badge_txt = "Monitoring"
        bar_color = COLOR_PRIMARY
        meta_txt = f"Achieved {ach_label} (no minimum target enforced)"

    width_style = f"width: {ach_pct if ach_pct is not None else 0.0:.1f}%; background-color: {bar_color};"
    marker_el = (
        ui.div(class_="sl-target-marker", style=f"left: {tgt_pct:.1f}%;")
        if (enforced and tgt_pct is not None)
        else None
    )

    title_el = (
        _label_with_help(title, tooltip_text, placement="top")
        if tooltip_text
        else title
    )
    return ui.div(
        ui.div(
            ui.span(title_el, class_="sl-bar-title"),
            ui.div(
                ui.span(meta_txt, class_="sl-bar-meta me-2"),
                ui.span(badge_txt, class_=f"sl-badge {badge_cls}"),
                class_="d-flex align-items-center",
            ),
            class_="d-flex justify-content-between align-items-center mb-1",
        ),
        ui.div(
            ui.div(class_="sl-bar-fill", style=width_style),
            marker_el,
            class_="sl-bar-track",
        ),
        class_="sl-bar-row",
    )


# ---------------------------------------------------------------------------
# Styling (100% offline/on-prem friendly — zero external CDN dependencies)
# ---------------------------------------------------------------------------
APP_CSS = """
:root {
    --app-bg: #f1f5f9;
    --card-border: #e2e8f0;
    --accent: #2563eb;
    --accent-dark: #1d4ed8;
    --ink: #0f172a;
    --muted: #64748b;
    --emerald: #059669;
    --amber: #d97706;
    --danger: #dc2626;
}
body {
    background-color: var(--app-bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, "Helvetica Neue", Arial, sans-serif;
}
.bslib-page-title {
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--ink);
}
.bslib-sidebar-layout > .sidebar {
    background-color: #ffffff;
    border-right: 1px solid var(--card-border);
    box-shadow: 2px 0 12px rgba(15, 23, 42, 0.03);
}
.sidebar-section-title {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.6rem;
}
.sidebar-hint {
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: -4px;
    margin-bottom: 10px;
}
.sidebar-footer-link {
    border: 1px solid var(--card-border);
    background-color: #f8fafc;
    color: #475569;
    border-radius: 8px;
    font-size: 0.82rem;
    font-weight: 500;
    width: 100%;
    padding: 7px 10px;
    transition: background-color 0.15s ease, color 0.15s ease;
}
.sidebar-footer-link:hover {
    background-color: #eff6ff;
    color: var(--accent-dark);
    border-color: #bfdbfe;
}
.card {
    background-color: #ffffff;
    border: 1px solid var(--card-border);
    border-radius: 12px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05), 0 1px 2px rgba(15, 23, 42, 0.03);
}
.card-header {
    background-color: #f8fafc;
    border-bottom: 1px solid var(--card-border);
    border-top-left-radius: 12px;
    border-top-right-radius: 12px;
    font-weight: 600;
    font-size: 0.91rem;
    color: var(--ink);
    padding: 0.7rem 1rem;
}
.bslib-value-box {
    border-radius: 12px;
    border: none;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
    font-variant-numeric: tabular-nums;
}
.bslib-value-box .value-box-value {
    font-weight: 700;
    letter-spacing: -0.02em;
}
.kpi-delta {
    font-size: 0.8rem;
    font-weight: 600;
    margin-top: 2px;
    opacity: 0.95;
}
.kpi-row {
    align-items: stretch;
    flex: 0 0 auto !important;
    height: auto !important;
    margin-bottom: 1.25rem !important;
}
.kpi-row > .bslib-grid-item {
    display: flex;
    flex-direction: column;
    height: 100%;
}
.kpi-row .shiny-html-output {
    display: flex;
    flex-direction: column;
    flex: 1 1 auto;
    height: 100%;
    width: 100%;
}
.kpi-row .bslib-value-box {
    flex: 1 1 auto;
    height: 100%;
    min-height: 148px;
    margin-bottom: 0 !important;
}
.kpi-row .bslib-value-box .card-body {
    margin-top: 0 !important;
    margin-bottom: 0 !important;
    padding: 1rem 1.15rem;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
}
.kpi-row .bslib-value-box .value-box-area {
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    height: 100%;
    font-size: 0.85rem;
    line-height: 1.35;
}
.kpi-row .bslib-value-box .value-box-title p {
    margin-bottom: 0.25rem;
}
.kpi-row .bslib-value-box .value-box-value p {
    margin-bottom: 0.35rem;
    line-height: 1.18;
}
.status-banner {
    padding: 10px 15px;
    border-radius: 10px;
    margin-bottom: 12px;
    font-size: 0.9rem;
    border-width: 1px;
}
.baseline-banner {
    background-color: #eff6ff;
    border: 1px solid #bfdbfe;
    border-left: 4px solid var(--accent);
    color: #1e3a8a;
    border-radius: 10px;
    padding: 10px 15px;
    margin-bottom: 14px;
    font-size: 0.88rem;
    font-variant-numeric: tabular-nums;
}
.sl-section {
    border-top: 1px solid var(--card-border);
    margin-top: 10px;
    padding-top: 12px;
}
.sl-bar-row {
    margin-bottom: 10px;
}
.sl-bar-title {
    font-size: 0.83rem;
    font-weight: 600;
    color: #1e293b;
}
.sl-bar-meta {
    font-size: 0.79rem;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
}
.sl-bar-track {
    position: relative;
    height: 10px;
    background-color: #e2e8f0;
    border-radius: 999px;
    overflow: visible;
}
.sl-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
}
.sl-target-marker {
    position: absolute;
    top: -3px;
    width: 2.5px;
    height: 16px;
    background-color: #0f172a;
    border-radius: 2px;
    transform: translateX(-50%);
}
.sl-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
}
.sl-badge-ok {
    background-color: #dcfce7;
    color: #166534;
}
.sl-badge-fail {
    background-color: #fee2e2;
    color: #991b1b;
}
.sl-badge-info {
    background-color: #e0f2fe;
    color: #075985;
}
.legend-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    border: 1px solid var(--card-border);
    background-color: #ffffff;
    color: #334155;
}
.legend-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
}
.metric-pill-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
}
.metric-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background-color: #f8fafc;
    border: 1px solid var(--card-border);
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.82rem;
    color: #334155;
    font-variant-numeric: tabular-nums;
}
.metric-pill strong {
    color: var(--ink);
    font-weight: 600;
}
.shiny-data-grid {
    font-variant-numeric: tabular-nums;
    font-size: 0.86rem;
}
.btn-primary {
    background-color: var(--accent);
    border-color: var(--accent);
    border-radius: 8px;
    font-weight: 600;
    transition: background-color 0.15s ease, transform 0.1s ease, box-shadow 0.15s ease;
}
.btn-primary:hover {
    background-color: var(--accent-dark);
    border-color: var(--accent-dark);
    transform: translateY(-1px);
    box-shadow: 0 4px 10px rgba(37, 99, 235, 0.25);
}
.nav-underline .nav-link.active {
    color: var(--accent);
    border-bottom-color: var(--accent);
    font-weight: 600;
}
.nav-pills .nav-link {
    border-radius: 8px;
    font-weight: 500;
    color: #475569;
}
.nav-pills .nav-link.active {
    background-color: var(--accent);
    color: #ffffff;
}
.model-pre {
    background-color: #f8fafc;
    border: 1px solid var(--card-border);
    border-radius: 8px;
    padding: 14px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.8rem;
    line-height: 1.48;
    max-height: 360px;
    overflow: auto;
    white-space: pre;
    color: #1e293b;
}
.math-block {
    background-color: #f8fafc;
    border-left: 4px solid var(--accent);
    border-radius: 8px;
    padding: 12px 16px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.83rem;
    line-height: 1.6;
    overflow-x: auto;
    color: #1e293b;
}
.section-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: end;
    margin-bottom: 12px;
}
.tradeoff-select-wrap .shiny-input-container {
    margin-bottom: 0;
    min-width: 190px;
}
.tradeoff-select-wrap label {
    display: none;
}
.switch-inline .shiny-input-container {
    margin-bottom: 0;
}
.switch-inline .form-check {
    margin-bottom: 0;
    min-height: auto;
}
.roi-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    margin-bottom: 10px;
}
.roi-badge-primary {
    background-color: #dbeafe;
    color: #1e40af;
}
.roi-badge-warning {
    background-color: #fef3c7;
    color: #92400e;
}
.roi-badge-success {
    background-color: #dcfce7;
    color: #166534;
}
.roi-badge-danger {
    background-color: #fee2e2;
    color: #991b1b;
}
.roi-headline {
    font-size: 0.96rem;
    font-weight: 600;
    line-height: 1.45;
    color: var(--ink);
    margin-bottom: 12px;
}
.roi-metrics-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 12px;
}
.roi-metric-tile {
    background-color: #f8fafc;
    border: 1px solid var(--card-border);
    border-radius: 8px;
    padding: 8px 10px;
    font-variant-numeric: tabular-nums;
}
.roi-metric-label {
    font-size: 0.71rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
}
.roi-metric-value {
    font-size: 1.0rem;
    font-weight: 700;
    color: var(--ink);
    margin-top: 2px;
}
.roi-plan-line {
    font-size: 0.85rem;
    color: #334155;
    background-color: #f8fafc;
    border-left: 3px solid var(--emerald);
    border-radius: 4px;
    padding: 6px 10px;
    margin-bottom: 8px;
}
.roi-ceiling-note {
    font-size: 0.8rem;
    color: var(--muted);
    line-height: 1.45;
}
.risk-pill-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
}
.risk-pill {
    display: inline-flex;
    align-items: baseline;
    gap: 6px;
    background-color: #f8fafc;
    border: 1px solid var(--card-border);
    border-radius: 10px;
    padding: 6px 12px;
    font-size: 0.83rem;
    color: #334155;
    font-variant-numeric: tabular-nums;
}
.risk-pill strong {
    color: var(--ink);
    font-weight: 700;
}
.risk-pill-cvar {
    background-color: #fef2f2;
    border-color: #fecaca;
    color: #991b1b;
}
.risk-pill-cvar strong {
    color: #991b1b;
}
.risk-delta-good {
    color: #166534;
    font-weight: 600;
    font-size: 0.78rem;
}
.risk-delta-warn {
    color: #b45309;
    font-weight: 600;
    font-size: 0.78rem;
}
.risk-flips-line {
    font-size: 0.84rem;
    color: #1e293b;
    background-color: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 3px solid var(--amber);
    border-radius: 6px;
    padding: 7px 11px;
    margin-bottom: 10px;
}
.risk-posture-pills .shiny-input-container {
    margin-bottom: 8px;
}
.risk-posture-pills .control-label {
    font-size: 0.82rem;
    font-weight: 600;
    color: #334155;
    margin-bottom: 6px;
}
.risk-posture-pills .shiny-options-group {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px;
    margin: 0;
}
.risk-posture-pills .form-check-inline {
    margin: 0;
    padding: 0;
}
.risk-posture-pills .form-check-input {
    position: absolute;
    opacity: 0;
    pointer-events: none;
}
.risk-posture-pills .form-check-label {
    display: block;
    text-align: center;
    padding: 6px 8px;
    border-radius: 8px;
    border: 1px solid #cbd5e1;
    background-color: #f8fafc;
    color: #334155;
    font-size: 0.78rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
    user-select: none;
    line-height: 1.25;
}
.risk-posture-pills .form-check-label:hover {
    border-color: var(--accent);
    color: var(--accent);
    background-color: #eff6ff;
}
.risk-posture-pills .form-check-input:checked + .form-check-label {
    background-color: var(--accent);
    border-color: var(--accent);
    color: #ffffff;
}
.risk-custom-details {
    background-color: #f8fafc;
    border: 1px solid var(--card-border);
    border-radius: 8px;
    padding: 7px 10px;
}
.risk-custom-summary {
    font-size: 0.76rem;
    font-weight: 600;
    color: #475569;
    cursor: pointer;
    user-select: none;
    list-style-position: inside;
}
.risk-custom-summary:hover {
    color: var(--accent-dark);
}
.risk-narrative {
    font-size: 0.94rem;
    line-height: 1.48;
    color: var(--ink);
    background-color: #f8fafc;
    border-left: 4px solid var(--accent);
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 12px;
}
.risk-narrative-protected {
    border-left-color: var(--emerald);
    background-color: #f0fdf4;
}
.risk-tiles-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 10px;
}
@media (max-width: 768px) {
    .risk-tiles-grid {
        grid-template-columns: 1fr;
    }
}
.risk-tile {
    background-color: #ffffff;
    border: 1px solid var(--card-border);
    border-radius: 10px;
    padding: 10px 14px;
    font-variant-numeric: tabular-nums;
}
.risk-tile-cvar {
    background-color: #fef2f2;
    border-color: #fecaca;
}
.risk-tile-label {
    font-size: 0.73rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
}
.risk-tile-cvar .risk-tile-label {
    color: #991b1b;
}
.risk-tile-value {
    font-size: 1.28rem;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.25;
    margin-top: 2px;
}
.risk-tile-cvar .risk-tile-value {
    color: #991b1b;
}
.risk-tile-sub {
    font-size: 0.77rem;
    color: var(--muted);
    margin-top: 2px;
}
.risk-drivers-line {
    font-size: 0.84rem;
    color: #334155;
    background-color: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 3px solid var(--amber);
    border-radius: 6px;
    padding: 7px 12px;
    margin-bottom: 10px;
    font-variant-numeric: tabular-nums;
}
.risk-tech-details {
    margin-top: 8px;
    background-color: #f8fafc;
    border: 1px solid var(--card-border);
    border-radius: 8px;
    padding: 8px 12px;
}
.risk-tech-summary {
    font-size: 0.8rem;
    font-weight: 600;
    color: #475569;
    cursor: pointer;
    user-select: none;
}
.risk-tech-summary:hover {
    color: var(--ink);
}
.risk-tech-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 8px;
}
.help-q-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
    margin-left: 6px;
    border-radius: 50%;
    border: 1px solid #94a3b8;
    background-color: #f8fafc;
    color: #475569;
    font-size: 0.68rem;
    font-weight: 700;
    line-height: 1;
    cursor: help;
    flex-shrink: 0;
    transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}
.help-q-icon:hover {
    background-color: var(--accent);
    border-color: var(--accent);
    color: #ffffff;
}
.table-filter-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px 14px;
    background-color: #f8fafc;
    border: 1px solid var(--card-border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 12px;
}
.status-pills .shiny-input-container {
    margin-bottom: 0;
}
.status-pills .control-label {
    display: none;
}
.status-pills .shiny-options-group {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 0;
}
.status-pills .form-check-inline {
    margin: 0;
    padding: 0;
}
.status-pills .form-check-input {
    position: absolute;
    opacity: 0;
    pointer-events: none;
}
.status-pills .form-check-label {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    border: 1px solid #cbd5e1;
    background-color: #ffffff;
    color: #334155;
    font-size: 0.8rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
    user-select: none;
}
.status-pills .form-check-label:hover {
    border-color: var(--accent);
    color: var(--accent);
}
.status-pills .form-check-input:checked + .form-check-label {
    background-color: var(--accent);
    border-color: var(--accent);
    color: #ffffff;
}
.filter-right-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}
.filter-control .shiny-input-container {
    margin-bottom: 0;
}
.filter-control label {
    display: none;
}
.filter-control .form-select,
.filter-control .form-control {
    font-size: 0.82rem;
    padding: 4px 10px;
    height: 32px;
    border-radius: 8px;
    min-width: 155px;
}
.filter-count-text {
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.fmt-table-wrap {
    overflow: auto;
    border: 1px solid var(--card-border);
    border-radius: 8px;
    background-color: #ffffff;
}
.fmt-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 0.84rem;
    font-variant-numeric: tabular-nums;
    color: #1e293b;
}
.fmt-table thead th {
    position: sticky;
    top: 0;
    z-index: 2;
    background-color: #f8fafc;
    border-bottom: 1.5px solid #cbd5e1;
    padding: 8px 11px;
    font-weight: 600;
    font-size: 0.79rem;
    color: #334155;
    white-space: nowrap;
    text-align: left;
    cursor: pointer;
    user-select: none;
}
.fmt-table thead th.num-col {
    text-align: right;
}
.fmt-table thead th:hover {
    background-color: #eff6ff;
    color: var(--accent-dark);
}
.fmt-table thead th .sort-indicator::after {
    content: "";
    display: inline-block;
    margin-left: 4px;
    font-size: 0.65rem;
    color: var(--accent);
}
.fmt-table thead th[data-sort-dir="asc"] .sort-indicator::after {
    content: "▲";
}
.fmt-table thead th[data-sort-dir="desc"] .sort-indicator::after {
    content: "▼";
}
.fmt-table tbody td {
    padding: 7px 11px;
    border-bottom: 1px solid #f1f5f9;
    white-space: nowrap;
}
.fmt-table tbody tr:last-child td {
    border-bottom: none;
}
.fmt-table tbody tr:hover td {
    background-color: #f8fafc;
}
.fmt-table tbody td.num-cell {
    text-align: right;
    font-variant-numeric: tabular-nums;
}
.tbl-pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
    line-height: 1.3;
}
.tbl-pill-success {
    background-color: #dcfce7;
    color: #166534;
}
.tbl-pill-warning {
    background-color: #fef3c7;
    color: #92400e;
}
.tbl-pill-danger {
    background-color: #fee2e2;
    color: #991b1b;
}
.tbl-pill-muted {
    background-color: #f1f5f9;
    color: #475569;
}
.nav-util-btn {
    padding: 3px 10px;
    font-size: 0.78rem;
    font-weight: 600;
    border-radius: 7px;
    margin-left: 6px;
    line-height: 1.4;
}
.health-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    margin-right: 4px;
    white-space: nowrap;
}
.health-pill-ok {
    background-color: #dcfce7;
    color: #166534;
    border: 1px solid #bbf7d0;
}
.health-pill-warn {
    background-color: #fef3c7;
    color: #92400e;
    border: 1px solid #fde68a;
}
.health-pill-err {
    background-color: #fee2e2;
    color: #991b1b;
    border: 1px solid #fecaca;
}
.health-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}
.diff-tag {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 700;
    line-height: 1.3;
    white-space: nowrap;
}
.diff-tag-add {
    background-color: #dcfce7;
    color: #166534;
    border: 1px solid #86efac;
}
.diff-tag-drop {
    background-color: #fee2e2;
    color: #991b1b;
    border: 1px solid #fca5a5;
}
.modified-sliders-note {
    font-size: 0.75rem;
    color: #1e40af;
    background-color: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 7px;
    padding: 5px 9px;
    margin-top: -2px;
    margin-bottom: 8px;
    line-height: 1.35;
}
.stale-sweep-badge {
    display: inline-block;
    margin-left: 8px;
    padding: 2px 9px;
    border-radius: 999px;
    background-color: #fef3c7;
    border: 1px solid #fde68a;
    color: #92400e;
    font-size: 0.75rem;
    font-weight: 600;
}
.knee-callout {
    margin-top: 6px;
    font-size: 0.83rem;
    color: #14532d;
    background-color: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-left: 3px solid var(--emerald);
    border-radius: 6px;
    padding: 6px 10px;
}
.catalog-summary-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    background-color: #ffffff;
    border: 1px solid var(--card-border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 12px;
}
.brief-textarea {
    width: 100%;
    min-height: 330px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.82rem;
    line-height: 1.5;
    color: #1e293b;
    background-color: #f8fafc;
    border: 1px solid var(--card-border);
    border-radius: 8px;
    padding: 12px;
    resize: vertical;
}
.brief-textarea-compact {
    min-height: 185px;
    font-size: 0.78rem;
}
.brief-kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 10px;
}
.brief-kpi-item {
    background-color: #f8fafc;
    border: 1px solid var(--card-border);
    border-radius: 8px;
    padding: 8px 10px;
}
.brief-kpi-label {
    font-size: 0.7rem;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.brief-kpi-value {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0f172a;
    margin-top: 2px;
}
.brief-baseline-pill {
    font-size: 0.79rem;
    color: #1e40af;
    background-color: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 7px;
    padding: 6px 10px;
    margin-bottom: 10px;
}
.brief-preview-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
}
.brief-preview-card {
    background-color: #ffffff;
    border: 1px solid var(--card-border);
    border-top: 3px solid #2563eb;
    border-radius: 8px;
    padding: 9px 11px;
}
.brief-preview-title {
    font-size: 0.78rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 4px;
}
.brief-preview-body {
    font-size: 0.76rem;
    line-height: 1.42;
    color: #475569;
}
.brief-details-summary {
    cursor: pointer;
    user-select: none;
}
.card-header > .nav-underline {
    align-items: center;
    width: 100%;
}
"""

TABLE_SORT_JS = """
document.addEventListener("click", function (ev) {
    const copyBtn = ev.target.closest("[data-copy-target]");
    if (copyBtn) {
        const targetEl = document.getElementById(copyBtn.dataset.copyTarget);
        if (targetEl) {
            const text = targetEl.value ?? targetEl.textContent ?? "";
            const flash = () => {
                const orig = copyBtn.dataset.origLabel || copyBtn.textContent;
                copyBtn.dataset.origLabel = orig;
                copyBtn.textContent = "Copied!";
                setTimeout(() => { copyBtn.textContent = orig; }, 1600);
            };
            if (navigator.clipboard && navigator.clipboard.writeText) {
                navigator.clipboard.writeText(text).then(flash).catch(() => {
                    targetEl.select();
                    document.execCommand("copy");
                    flash();
                });
            } else {
                targetEl.select();
                document.execCommand("copy");
                flash();
            }
        }
        return;
    }

    const th = ev.target.closest("th.sortable-th");
    if (!th) return;
    const table = th.closest("table.fmt-table");
    if (!table || !table.tBodies.length) return;
    const tbody = table.tBodies[0];
    const colIdx = parseInt(th.dataset.colIdx, 10);
    const sortType = th.dataset.sortType || "str";
    const curDir = th.getAttribute("data-sort-dir");
    const nextDir = curDir === "asc" ? "desc" : "asc";

    table.querySelectorAll("th.sortable-th").forEach((h) => h.removeAttribute("data-sort-dir"));
    th.setAttribute("data-sort-dir", nextDir);

    const rows = Array.from(tbody.querySelectorAll("tr"));
    rows.sort((a, b) => {
        const av = a.children[colIdx]?.dataset?.sortVal ?? "";
        const bv = b.children[colIdx]?.dataset?.sortVal ?? "";
        if (sortType === "num") {
            const an = av === "" ? NaN : parseFloat(av);
            const bn = bv === "" ? NaN : parseFloat(bv);
            const aNan = Number.isNaN(an);
            const bNan = Number.isNaN(bn);
            if (aNan && bNan) return 0;
            if (aNan) return 1;
            if (bNan) return -1;
            return nextDir === "asc" ? an - bn : bn - an;
        }
        const cmp = av.localeCompare(bv);
        return nextDir === "asc" ? cmp : -cmp;
    });
    rows.forEach((r) => tbody.appendChild(r));
});
"""


# ---------------------------------------------------------------------------
# UI Layout — 5 focused planner tabs + slim zero-scroll What-If sidebar
# ---------------------------------------------------------------------------
app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.tags.style(APP_CSS),
        ui.tags.script(TABLE_SORT_JS),
        ui.h6("Capacity Limits", class_="sidebar-section-title"),
        ui.p(
            "Drag any slider to re-optimize instantly.",
            class_="sidebar-hint",
        ),
        ui.output_ui("capacity_sliders_ui"),
        ui.output_ui("modified_sliders_note"),
        ui.tags.details(
            ui.tags.summary(
                ui.output_ui("sl_summary_label", inline=True),
                class_="risk-custom-summary",
            ),
            ui.div(
                ui.p(
                    "Set to 0.00 for no minimum target (always feasible).",
                    class_="sidebar-hint mt-1",
                ),
                ui.input_slider(
                    "min_fill_rate",
                    _label_with_help("Aggregate Fill Rate (Type-2 β)", TYPE2_BETA_TOOLTIP, placement="right"),
                    min=0.00,
                    max=1.00,
                    value=0.00,
                    step=0.01,
                ),
                ui.input_slider(
                    "min_joint_sl",
                    _label_with_help("Joint Service Level (Type-1 β)", TYPE1_BETA_TOOLTIP, placement="right"),
                    min=0.00,
                    max=1.00,
                    value=0.00,
                    step=0.01,
                ),
                class_="pt-1",
            ),
            class_="risk-custom-details mb-2",
        ),
        ui.hr(class_="my-2"),
        ui.h6("Demand Risk", class_="sidebar-section-title"),
        ui.div(
            ui.input_radio_buttons(
                "risk_posture",
                "Risk Posture",
                choices=RISK_POSTURE_LABELS,
                selected="cost_focused",
                inline=True,
            ),
            class_="risk-posture-pills",
        ),
        ui.tags.details(
            ui.tags.summary(
                ui.output_ui("risk_custom_summary", inline=True),
                class_="risk-custom-summary",
            ),
            ui.div(
                ui.input_slider(
                    "risk_aversion",
                    _label_with_help("Risk Aversion (λ)", RISK_AVERSION_TOOLTIP, placement="right"),
                    min=0.00,
                    max=1.00,
                    value=0.00,
                    step=0.05,
                ),
                ui.input_slider(
                    "cvar_alpha",
                    _label_with_help("Tail Confidence (α)", CVAR_ALPHA_TOOLTIP, placement="right"),
                    min=0.50,
                    max=0.99,
                    value=0.95,
                    step=0.01,
                ),
                class_="pt-2",
            ),
            class_="risk-custom-details mb-2",
        ),
        ui.input_action_button(
            "reset_sliders_btn",
            "Reset All Sliders",
            class_="btn-sm btn-outline-secondary w-100 mt-1",
        ),
        ui.hr(class_="my-2"),
        ui.h6("Scenario Comparison", class_="sidebar-section-title"),
        ui.input_action_button(
            "pin_baseline_btn",
            "Pin Current as Baseline",
            class_="btn-primary w-100",
        ),
        ui.output_ui("clear_baseline_ui"),
        width=295,
        title="What-If Levers",
    ),
    ui.output_ui("status_banner"),
    ui.output_ui("warnings_banner"),
    ui.output_ui("baseline_diff_banner"),
    ui.navset_card_underline(
        # ------------------------------------------------------------------
        # Tab 1: Stocking Plan (KPIs + Immediate Action + Stocking List)
        # ------------------------------------------------------------------
        ui.nav_panel(
            "Stocking Plan",
            ui.layout_columns(
                ui.output_ui("kpi_total_cost", fill=True, fillable=True),
                ui.output_ui("kpi_bottleneck_cost", fill=True, fillable=True),
                ui.output_ui("kpi_items_stocked", fill=True, fillable=True),
                ui.output_ui("kpi_top_bottleneck", fill=True, fillable=True),
                col_widths=[3, 3, 3, 3],
                fill=False,
                class_="kpi-row",
            ),
            ui.layout_columns(
                ui.card(
                    ui.card_header("Recommended Next Action (Capacity ROI)"),
                    ui.output_ui("executive_roi_card"),
                ),
                ui.card(
                    ui.card_header(
                        ui.div(
                            ui.span("Executive Cost Bridge"),
                            ui.span(
                                "Expected cost avoided vs. remaining opportunity",
                                class_="small text-muted fw-normal",
                            ),
                            class_="d-flex justify-content-between align-items-center w-100",
                        )
                    ),
                    output_widget("cost_bridge_chart"),
                    full_screen=True,
                ),
                col_widths=[5, 7],
            ),
            ui.card(
                ui.card_header(
                    ui.div(
                        ui.div(
                            ui.span("Optimal Stocking Decisions", class_="me-2"),
                            ui.span(
                                "Click any column header to sort",
                                class_="small text-muted fw-normal",
                            ),
                            class_="d-flex align-items-baseline flex-wrap",
                        ),
                        ui.div(
                            ui.div(
                                ui.input_switch(
                                    "show_all_cols",
                                    "Show All Metrics",
                                    value=False,
                                ),
                                class_="switch-inline me-3",
                            ),
                            ui.download_button(
                                "download_solution",
                                "Download Full CSV",
                                class_="btn-sm btn-outline-primary",
                            ),
                            class_="d-flex align-items-center",
                        ),
                        class_="d-flex justify-content-between align-items-center flex-wrap gap-2 w-100",
                    )
                ),
                ui.div(
                    ui.div(
                        ui.input_radio_buttons(
                            "solution_status_filter",
                            "Status Filter",
                            choices={
                                "all": "All",
                                "Stocked": "Stocked",
                                "Capacity-Blocked": "Capacity-Blocked",
                                "Unprofitable": "Unprofitable",
                            },
                            selected="all",
                            inline=True,
                        ),
                        class_="status-pills",
                    ),
                    ui.div(
                        ui.div(
                            ui.input_select(
                                "solution_blocker_filter",
                                "Blocked By",
                                choices={"all": "All Constraints"},
                                selected="all",
                            ),
                            class_="filter-control",
                        ),
                        ui.div(
                            ui.input_text(
                                "solution_search",
                                "Search Item ID",
                                placeholder="Search Item ID...",
                            ),
                            class_="filter-control",
                        ),
                        ui.output_ui("solution_filter_summary"),
                        ui.input_action_button(
                            "clear_solution_filters_btn",
                            "Clear",
                            class_="btn-sm btn-outline-secondary",
                        ),
                        class_="filter-right-group",
                    ),
                    class_="table-filter-bar",
                ),
                ui.output_ui("solution_grid"),
                full_screen=True,
            ),
        ),
        # ------------------------------------------------------------------
        # Tab 2: Bottlenecks & Tradeoffs (Capacity Verification + Scatter)
        # ------------------------------------------------------------------
        ui.nav_panel(
            "Bottlenecks & Tradeoffs",
            ui.layout_columns(
                ui.card(
                    ui.card_header(
                        ui.div(
                            ui.span("Constraint Satisfaction Verification"),
                            ui.span(
                                "Stacked SKU usage vs. 100% limit",
                                class_="small text-muted fw-normal",
                            ),
                            class_="d-flex justify-content-between align-items-center w-100",
                        )
                    ),
                    output_widget("capacity_chart"),
                    ui.output_ui("service_level_verification_ui"),
                    full_screen=True,
                ),
                ui.card(
                    ui.card_header(
                        ui.div(
                            _label_with_help(
                                "Bottleneck Impact & Headroom",
                                SOLO_SAVINGS_TOOLTIP,
                                placement="top",
                            ),
                            ui.span(
                                "Solo savings if relaxed alone",
                                class_="small text-muted fw-normal",
                            ),
                            class_="d-flex justify-content-between align-items-center w-100",
                        )
                    ),
                    ui.output_ui("capacity_summary_grid"),
                ),
                col_widths=[7, 5],
            ),
            ui.card(
                ui.card_header(
                    ui.div(
                        ui.div(
                            ui.span("Item Decision Tradeoffs", class_="me-3"),
                            ui.span(
                                ui.span(class_="legend-dot", style=f"background:{COLOR_STOCKED};"),
                                "Stocked",
                                class_="legend-pill me-1",
                            ),
                            ui.span(
                                ui.span(class_="legend-dot", style=f"background:{COLOR_BLOCKED};"),
                                "Capacity-Blocked",
                                class_="legend-pill me-1",
                            ),
                            ui.span(
                                ui.span(class_="legend-dot", style=f"background:{COLOR_UNPROFITABLE};"),
                                "Unprofitable",
                                class_="legend-pill",
                            ),
                            class_="d-flex align-items-center flex-wrap gap-1",
                        ),
                        ui.div(
                            ui.div(
                                ui.input_radio_buttons(
                                    "tradeoff_view_mode",
                                    "View Mode",
                                    choices={
                                        "capacity": "Capacity Tradeoff",
                                        "risk": "Risk vs. Value",
                                    },
                                    selected="capacity",
                                    inline=True,
                                ),
                                class_="status-pills me-3",
                            ),
                            ui.span("X-Axis:", class_="small text-muted me-2"),
                            ui.input_select(
                                "tradeoff_resource",
                                "Resource",
                                choices=_resource_choices(default_capacities_df()),
                            ),
                            class_="d-flex align-items-center flex-wrap gap-1 tradeoff-select-wrap",
                        ),
                        class_="d-flex justify-content-between align-items-center flex-wrap gap-2 w-100",
                    )
                ),
                output_widget("tradeoff_chart"),
                full_screen=True,
            ),
        ),
        # ------------------------------------------------------------------
        # Tab 3: Demand Risk (Realized Cost Distribution + Efficient Frontier)
        # ------------------------------------------------------------------
        ui.nav_panel(
            "Demand Risk",
            ui.card(
                ui.card_header(
                    ui.div(
                        _label_with_help(
                            "Demand Risk & Realized Cost",
                            CVAR_CARD_TOOLTIP,
                            placement="top",
                        ),
                        ui.output_ui("risk_card_badge"),
                        class_="d-flex justify-content-between align-items-center flex-wrap gap-2 w-100",
                    )
                ),
                ui.output_ui("risk_narrative_ui"),
                ui.output_ui("risk_summary_tiles"),
                ui.output_ui("risk_drivers_ui"),
                output_widget("cost_distribution_chart"),
                ui.output_ui("risk_technical_details"),
                full_screen=True,
            ),
            ui.card(
                ui.card_header("Mean–CVaR Efficient Frontier (λ Sweep)"),
                ui.layout_columns(
                    ui.input_slider(
                        "risk_sweep_alpha",
                        _label_with_help(
                            "Tail Confidence (α)",
                            CVAR_ALPHA_TOOLTIP,
                            placement="top",
                        ),
                        min=0.50,
                        max=0.99,
                        value=0.95,
                        step=0.01,
                    ),
                    ui.input_slider(
                        "risk_sweep_points",
                        "Number of λ Points",
                        min=5,
                        max=21,
                        value=11,
                        step=1,
                    ),
                    ui.div(
                        ui.input_action_button(
                            "run_risk_sweep_btn",
                            "Run Risk Frontier",
                            class_="btn-primary w-100",
                        ),
                        class_="d-flex align-items-end pb-3",
                    ),
                    col_widths=[4, 4, 4],
                ),
                ui.output_ui("risk_sweep_status"),
                output_widget("risk_frontier_chart"),
                full_screen=True,
            ),
            ui.card(
                ui.card_header("Optimal Stocking Plan (qᵢ*) vs. Risk Aversion (λ)"),
                output_widget("risk_decision_heatmap"),
                full_screen=True,
            ),
            ui.card(
                ui.card_header(
                    ui.div(
                        ui.span("Risk Frontier Results"),
                        ui.download_button(
                            "download_risk_sweep",
                            "Download Frontier CSV",
                            class_="btn-sm btn-outline-primary",
                        ),
                        class_="d-flex justify-content-between align-items-center w-100",
                    )
                ),
                ui.output_ui("risk_sweep_grid"),
            ),
        ),
        # ------------------------------------------------------------------
        # Tab 4: Sensitivity Sweeps (Capacity & Service-Level β)
        # ------------------------------------------------------------------
        ui.nav_panel(
            "Sensitivity Sweeps",
            ui.navset_pill(
                ui.nav_panel(
                    "Capacity Constraint Sweep",
                    ui.card(
                        ui.card_header("Single-Resource Capacity Sweep"),
                        ui.layout_columns(
                            ui.input_select(
                                "sweep_resource",
                                "Capacity Constraint to Sweep",
                                choices=_resource_choices(default_capacities_df()),
                            ),
                            ui.input_slider(
                                "sweep_points",
                                "Number of Grid Points",
                                min=5,
                                max=40,
                                value=20,
                                step=1,
                            ),
                            ui.input_slider(
                                "sweep_max_mult",
                                "Max Limit Multiplier",
                                min=1.0,
                                max=3.0,
                                value=1.5,
                                step=0.1,
                            ),
                            ui.div(
                                ui.input_action_button(
                                    "run_sweep_btn",
                                    "Run Capacity Sweep",
                                    class_="btn-primary w-100",
                                ),
                                class_="d-flex align-items-end pb-3",
                            ),
                            col_widths=[3, 3, 3, 3],
                        ),
                        ui.output_ui("sweep_status"),
                        output_widget("sweep_chart"),
                        full_screen=True,
                        class_="mt-3",
                    ),
                    ui.card(
                        ui.card_header(
                            ui.div(
                                ui.span("Capacity Sweep Results"),
                                ui.download_button(
                                    "download_sweep",
                                    "Download Sweep CSV",
                                    class_="btn-sm btn-outline-primary",
                                ),
                                class_="d-flex justify-content-between align-items-center w-100",
                            )
                        ),
                        ui.output_ui("sweep_grid"),
                    ),
                ),
                ui.nav_panel(
                    "Service-Level (β) Sweep",
                    ui.card(
                        ui.card_header("Service-Level Threshold (β) Sweep"),
                        ui.layout_columns(
                            ui.input_select(
                                "sl_sweep_type",
                                "Service-Level Constraint",
                                choices={
                                    "fill_rate": "Aggregate Fill Rate (Type-2 β)",
                                    "joint_service_level": "Joint Service Level (Independent Type-1 β)",
                                },
                            ),
                            ui.input_slider(
                                "sl_beta_range",
                                "β Range",
                                min=0.01,
                                max=1.00,
                                value=[0.10, 0.95],
                                step=0.01,
                            ),
                            ui.input_slider(
                                "sl_sweep_points",
                                "Number of Grid Points",
                                min=5,
                                max=40,
                                value=20,
                                step=1,
                            ),
                            ui.div(
                                ui.input_action_button(
                                    "run_sl_sweep_btn",
                                    "Run β Sweep",
                                    class_="btn-primary w-100",
                                ),
                                class_="d-flex align-items-end pb-3",
                            ),
                            col_widths=[4, 3, 2, 3],
                        ),
                        ui.output_ui("sl_sweep_status"),
                        output_widget("sl_sweep_chart"),
                        full_screen=True,
                        class_="mt-3",
                    ),
                    ui.card(
                        ui.card_header("Optimal Stocking Plan (qᵢ*) vs. β"),
                        output_widget("sl_decision_heatmap"),
                        full_screen=True,
                    ),
                    ui.card(
                        ui.card_header(
                            ui.div(
                                ui.span("Service-Level Sweep Results"),
                                ui.download_button(
                                    "download_sl_sweep",
                                    "Download β Sweep CSV",
                                    class_="btn-sm btn-outline-primary",
                                ),
                                class_="d-flex justify-content-between align-items-center w-100",
                            )
                        ),
                        ui.output_ui("sl_sweep_grid"),
                    ),
                ),
                id="sensitivity_tabs",
            ),
        ),
        # ------------------------------------------------------------------
        # Tab 5: Input Data (Summary, Import, Templates, Reset & Inline Edit)
        # ------------------------------------------------------------------
        ui.nav_panel(
            "Input Data",
            ui.output_ui("catalog_summary_strip"),
            ui.card(
                ui.card_header("Import Data, Templates & Reset"),
                ui.layout_columns(
                    ui.input_file(
                        "items_csv",
                        "Upload Items CSV",
                        accept=[".csv"],
                        button_label="Browse...",
                    ),
                    ui.input_file(
                        "caps_csv",
                        "Upload Capacities CSV",
                        accept=[".csv"],
                        button_label="Browse...",
                    ),
                    ui.div(
                        ui.tags.label("Download CSV Templates", class_="control-label d-block"),
                        ui.div(
                            ui.download_button(
                                "download_items_template",
                                "Items Template",
                                class_="btn-sm btn-outline-secondary me-2",
                            ),
                            ui.download_button(
                                "download_caps_template",
                                "Capacities Template",
                                class_="btn-sm btn-outline-secondary",
                            ),
                            class_="d-flex flex-wrap gap-1 pt-1",
                        ),
                    ),
                    ui.div(
                        ui.tags.label("Sample Dataset", class_="control-label d-block"),
                        ui.input_action_button(
                            "reset_btn",
                            "Reset to Sample Data",
                            class_="btn-sm btn-outline-primary w-100 mt-1",
                        ),
                    ),
                    col_widths=[3, 3, 4, 2],
                ),
                ui.output_ui("staged_csv_banner"),
            ),
            ui.output_ui("validation_banner"),
            ui.card(
                ui.card_header("Items (Double-click cells to edit)"),
                ui.div(
                    ui.input_action_button(
                        "add_item_btn",
                        "+ Add Item",
                        class_="btn-sm btn-outline-success",
                    ),
                    ui.input_action_button(
                        "delete_item_btn",
                        "Delete Selected Row(s)",
                        class_="btn-sm btn-outline-danger",
                    ),
                    class_="section-actions",
                ),
                ui.output_data_frame("items_grid"),
            ),
            ui.card(
                ui.card_header(
                    ui.div(
                        ui.span(
                            "Base Capacity Constraints (Double-click cells to edit; synced with sidebar sliders)"
                        ),
                        ui.output_ui("commit_sliders_ui", inline=True),
                        class_="d-flex justify-content-between align-items-center flex-wrap gap-2 w-100",
                    )
                ),
                ui.div(
                    ui.input_text(
                        "new_resource_name",
                        "New Resource Column",
                        placeholder="e.g. Shelf Space",
                    ),
                    ui.input_numeric(
                        "new_resource_limit",
                        "Limit",
                        value=100.0,
                        min=0.0,
                    ),
                    ui.input_text(
                        "new_resource_unit",
                        "Unit",
                        placeholder="e.g. m",
                    ),
                    ui.input_action_button(
                        "add_cap_btn",
                        "+ Add Constraint",
                        class_="btn-sm btn-outline-success",
                    ),
                    ui.input_action_button(
                        "delete_cap_btn",
                        "Delete Selected Constraint(s)",
                        class_="btn-sm btn-outline-danger",
                    ),
                    class_="section-actions",
                ),
                ui.output_data_frame("capacities_grid"),
            ),
        ),
        ui.nav_spacer(),
        ui.nav_control(ui.output_ui("solver_health_pill", inline=True)),
        ui.nav_control(
            ui.input_action_button(
                "open_brief_modal_btn",
                "Executive Brief",
                class_="btn-sm btn-outline-secondary nav-util-btn",
            )
        ),
        ui.nav_control(
            ui.input_action_button(
                "open_scenarios_modal_btn",
                "Scenarios",
                class_="btn-sm btn-outline-primary nav-util-btn",
            )
        ),
        ui.nav_control(
            ui.input_action_button(
                "open_model_modal_btn",
                "Model Details",
                class_="btn-sm btn-outline-secondary nav-util-btn",
            )
        ),
        id="main_tabs",
    ),
    title="Stocking Decision Optimizer",
    fillable=False,
)


# ---------------------------------------------------------------------------
# Server Logic
# ---------------------------------------------------------------------------
def server(input, output, session):
    items_data = reactive.value(default_items_df())
    capacities_data = reactive.value(default_capacities_df())
    slider_rebuild_nonce = reactive.value(0)
    slider_init_limits = reactive.value({})

    # Posit Connect Pins scenario store (local folder fallback in dev)
    _default_scenarios_dir = Path(__file__).resolve().parent / "saved_scenarios"
    try:
        scenario_store: PinScenarioStore | None = PinScenarioStore.from_env(
            _default_scenarios_dir
        )
        scenario_store_error: str | None = None
    except Exception as exc:
        scenario_store = None
        scenario_store_error = str(exc)
    scenarios_refresh_nonce = reactive.value(0)

    # Persisted solver & CVaR sampling settings (edited inside Model & Solver Details modal)
    time_limit_val = reactive.value(15.0)
    mip_gap_val = reactive.value(1e-4)
    cvar_scenarios_val = reactive.value(500)
    cvar_seed_val = reactive.value(42)

    # Pinned baseline snapshot for side-by-side What-If comparison
    pinned_baseline = reactive.value(None)

    # Sensitivity sweep states
    sweep_df = reactive.value(pd.DataFrame())
    sweep_meta = reactive.value({})
    sweep_error = reactive.value(None)
    sl_sweep_result = reactive.value(None)
    sl_sweep_meta = reactive.value({})
    sl_sweep_error = reactive.value(None)
    risk_sweep_result = reactive.value(None)
    risk_sweep_meta = reactive.value({})
    risk_sweep_error = reactive.value(None)

    # Staged CSV uploads (solves chicken-and-egg when swapping both schemas)
    staged_items_df = reactive.value(None)
    staged_items_name = reactive.value("")
    staged_caps_df = reactive.value(None)
    staged_caps_name = reactive.value("")

    def _bump_sliders():
        with reactive.isolate():
            slider_rebuild_nonce.set(slider_rebuild_nonce() + 1)

    def _current_options() -> SolveOptions:
        raw_fill = input.min_fill_rate()
        raw_joint = input.min_joint_sl()
        raw_lam = input.risk_aversion() if "risk_aversion" in input else 0.0
        raw_alpha = input.cvar_alpha() if "cvar_alpha" in input else 0.95
        fill_val = float(raw_fill) if raw_fill is not None else 0.0
        joint_val = float(raw_joint) if raw_joint is not None else 0.0
        lam_val = float(raw_lam) if raw_lam is not None else 0.0
        alpha_val = float(raw_alpha) if raw_alpha is not None else 0.95
        return SolveOptions(
            time_limit_sec=float(time_limit_val()),
            mip_gap=float(mip_gap_val()),
            min_fill_rate=fill_val if fill_val > 0.0 else None,
            min_joint_service_level=joint_val if joint_val > 0.0 else None,
            compute_bottleneck_diagnostics=True,
            risk_aversion=lam_val,
            cvar_alpha=alpha_val,
            cvar_scenarios=int(cvar_scenarios_val()),
            cvar_seed=int(cvar_seed_val()),
        )

    # Dynamic sidebar capacity sliders (max = sum of resource usage across all items)
    def _preserve_slider_values():
        with reactive.isolate():
            caps = capacities_data().reset_index(drop=True)
            preserved: dict[str, float] = {}
            for idx, row in caps.iterrows():
                r_raw = str(row["resource"])
                sid = f"cap_slider_{int(idx)}"
                if sid in input:
                    try:
                        val = input[sid]()
                        if val is not None and math.isfinite(float(val)):
                            preserved[r_raw] = float(val)
                            continue
                    except Exception:
                        pass
                preserved[r_raw] = float(row["limit"])
            slider_init_limits.set(preserved)

    @render.ui
    def capacity_sliders_ui():
        _ = slider_rebuild_nonce()
        with reactive.isolate():
            caps = capacities_data()
            items = items_data()
            init_map = slider_init_limits() or {}
        if caps.empty:
            return ui.p("Add capacity constraints in Input Data.", class_="small text-muted")
        totals_map = _total_resource_usage_map(items, caps)
        sliders = []
        for idx, row in caps.iterrows():
            r_raw = str(row["resource"])
            unit = str(row["unit"]) if pd.notna(row["unit"]) else ""
            base_limit = float(row["limit"])
            init_val = float(init_map.get(r_raw, base_limit))
            pretty_lbl = _pretty_resource_label(r_raw, unit, include_unit=True)
            total_possible = totals_map.get(r_raw, base_limit)
            s_min, s_max, s_step = _slider_bounds_and_step(total_possible)
            clamped_val = min(max(init_val, s_min), s_max)
            sliders.append(
                ui.input_slider(
                    f"cap_slider_{int(idx)}",
                    pretty_lbl,
                    min=s_min,
                    max=s_max,
                    value=clamped_val,
                    step=s_step,
                )
            )
        return ui.div(*sliders)

    # Effective capacities = base capacities overridden by live sidebar slider values
    @reactive.calc
    def effective_capacities() -> pd.DataFrame:
        _ = slider_rebuild_nonce()
        caps = capacities_data().copy().reset_index(drop=True)
        for idx in range(len(caps)):
            sid = f"cap_slider_{idx}"
            if sid in input:
                try:
                    raw_val = input[sid]()
                    if raw_val is not None and math.isfinite(float(raw_val)):
                        caps.loc[idx, "limit"] = float(raw_val)
                except Exception:
                    pass
        return caps

    # Live auto-solve whenever sliders, service-level targets, or data change
    @reactive.calc
    def live_solve_output() -> tuple[SolveResult | None, str | None]:
        try:
            res = solve_newsvendor(
                items_data(), effective_capacities(), _current_options()
            )
            return res, None
        except ValidationError as exc:
            return None, str(exc)
        except Exception as exc:
            return None, f"Unexpected solver error: {exc}"

    # Sync Risk Posture preset buttons <-> Risk Aversion (λ) slider without touching α
    @reactive.effect
    @reactive.event(input.risk_posture)
    def _on_risk_posture_change():
        key = str(input.risk_posture() or "")
        if key not in RISK_POSTURE_PRESETS:
            return
        target_lam = RISK_POSTURE_PRESETS[key]
        with reactive.isolate():
            raw_cur = input.risk_aversion() if "risk_aversion" in input else 0.0
        cur_lam = float(raw_cur) if raw_cur is not None else 0.0
        if abs(cur_lam - target_lam) > 1e-6:
            ui.update_slider("risk_aversion", value=target_lam)

    @reactive.effect
    @reactive.event(input.risk_aversion)
    def _on_risk_aversion_change():
        raw_lam = input.risk_aversion()
        if raw_lam is None:
            return
        matched = _posture_key_for_lambda(float(raw_lam)) or ""
        with reactive.isolate():
            cur_posture = str(input.risk_posture() or "") if "risk_posture" in input else ""
        if cur_posture != matched:
            ui.update_radio_buttons("risk_posture", selected=matched)

    @render.ui
    def risk_custom_summary():
        raw_lam = input.risk_aversion() if "risk_aversion" in input else 0.0
        raw_alpha = input.cvar_alpha() if "cvar_alpha" in input else 0.95
        lam = float(raw_lam) if raw_lam is not None else 0.0
        alpha = float(raw_alpha) if raw_alpha is not None else 0.95
        prefix = "Custom " if _posture_key_for_lambda(lam) is None else ""
        return f"Customize Risk Parameters ({prefix}λ = {lam:.2f}, α = {alpha:.2f})"

    # Sync sidebar Tail Confidence (α) -> Demand Risk frontier α slider
    @reactive.effect
    @reactive.event(input.cvar_alpha)
    def _sync_risk_sweep_alpha():
        raw_alpha = input.cvar_alpha()
        if raw_alpha is None:
            return
        target = float(raw_alpha)
        with reactive.isolate():
            cur_sw = input.risk_sweep_alpha() if "risk_sweep_alpha" in input else None
        if cur_sw is None or abs(float(cur_sw) - target) > 1e-6:
            ui.update_slider("risk_sweep_alpha", value=target)

    @render.ui
    def sl_summary_label():
        raw_fill = input.min_fill_rate() if "min_fill_rate" in input else 0.0
        raw_joint = input.min_joint_sl() if "min_joint_sl" in input else 0.0
        fill_v = float(raw_fill) if raw_fill is not None else 0.0
        joint_v = float(raw_joint) if raw_joint is not None else 0.0
        active: list[str] = []
        if fill_v > 0.0:
            active.append(f"Fill ≥ {100.0 * fill_v:.0f}%")
        if joint_v > 0.0:
            active.append(f"Joint ≥ {100.0 * joint_v:.0f}%")
        if not active:
            return "Service-Level Targets (Off)"
        return f"Service-Level Targets ({', '.join(active)})"

    def _modified_capacity_diffs() -> list[tuple[str, float, float, str]]:
        base_caps = capacities_data().reset_index(drop=True)
        eff_caps = effective_capacities().reset_index(drop=True)
        diffs: list[tuple[str, float, float, str]] = []
        if len(base_caps) != len(eff_caps):
            return diffs
        for idx in range(len(base_caps)):
            r_raw = str(base_caps.loc[idx, "resource"])
            unit = str(base_caps.loc[idx, "unit"]) if pd.notna(base_caps.loc[idx, "unit"]) else ""
            b_lim = float(base_caps.loc[idx, "limit"])
            e_lim = float(eff_caps.loc[idx, "limit"])
            if abs(e_lim - b_lim) > 1e-6:
                diffs.append((r_raw, b_lim, e_lim, unit))
        return diffs

    @render.ui
    def modified_sliders_note():
        diffs = _modified_capacity_diffs()
        if not diffs:
            return None
        parts = [
            f"{_pretty_resource_label(r, u, include_unit=False)} {e:g} (base {b:g})"
            for r, b, e, u in diffs
        ]
        return ui.div(
            ui.tags.strong("Modified vs. Base: "),
            " · ".join(parts),
            class_="modified-sliders-note",
        )

    def _scenario_fingerprint() -> tuple[object, ...]:
        """Lightweight signature of current data, sliders, and options for stale-sweep detection."""
        items = items_data()
        eff_caps = effective_capacities()
        opts = _current_options()
        item_sig = (
            len(items),
            tuple(items["item_id"].astype(str).tolist()) if "item_id" in items.columns else (),
            round(float(pd.to_numeric(items["prob"], errors="coerce").sum()), 6)
            if "prob" in items.columns
            else 0.0,
            round(float(pd.to_numeric(items["underage_cost"], errors="coerce").sum()), 4)
            if "underage_cost" in items.columns
            else 0.0,
            round(float(pd.to_numeric(items["overage_cost"], errors="coerce").sum()), 4)
            if "overage_cost" in items.columns
            else 0.0,
        )
        cap_sig = tuple(
            (str(r), round(float(lim), 6))
            for r, lim in zip(eff_caps["resource"], eff_caps["limit"])
        )
        return (
            item_sig,
            cap_sig,
            round(float(opts.min_fill_rate or 0.0), 6),
            round(float(opts.min_joint_service_level or 0.0), 6),
            round(float(opts.risk_aversion), 6),
            round(float(opts.cvar_alpha), 6),
            int(opts.cvar_scenarios),
            int(opts.cvar_seed),
        )

    # Input Data: Catalog summary strip & Commit Sidebar Limits as Base
    @render.ui
    def catalog_summary_strip():
        items = items_data()
        caps = capacities_data()
        if items.empty:
            return None
        try:
            v_items, v_caps = validate_inputs(items, caps)
        except ValidationError:
            return None
        prob = v_items["prob"].to_numpy(dtype=float)
        cu = v_items["underage_cost"].to_numpy(dtype=float)
        co = v_items["overage_cost"].to_numpy(dtype=float)
        prof_n = int(np.sum((cu * prob - co * (1.0 - prob)) > 0.0))
        totals = _total_resource_usage_map(v_items, v_caps)
        umap = _resource_unit_map(v_caps)
        cap_pills = [
            ui.div(
                ui.tags.strong(f"Max {_pretty_resource_label(r, umap.get(r, ''), include_unit=False)}:"),
                ui.span(f"{totals.get(r, 0.0):,.1f} {umap.get(r, '')}".strip()),
                class_="metric-pill",
            )
            for r in v_caps["resource"].astype(str).tolist()
        ]
        return ui.div(
            ui.div(
                ui.div(
                    ui.tags.strong("Catalog:"),
                    ui.span(f"{len(v_items)} items ({prof_n} profitable unconstrained)"),
                    class_="metric-pill",
                ),
                *cap_pills,
                class_="d-flex flex-wrap gap-2",
            ),
            class_="catalog-summary-strip",
        )

    @render.ui
    def commit_sliders_ui():
        diffs = _modified_capacity_diffs()
        if not diffs:
            return None
        return ui.input_action_button(
            "commit_sliders_btn",
            f"Commit {len(diffs)} Sidebar Limit(s) as Base",
            class_="btn-sm btn-primary",
        )

    @reactive.effect
    @reactive.event(input.commit_sliders_btn)
    def _on_commit_sliders():
        if not input.commit_sliders_btn():
            return
        eff_caps = effective_capacities().copy()
        capacities_data.set(eff_caps)
        slider_init_limits.set({})
        _clear_sweeps()
        _bump_sliders()
        ui.notification_show(
            "Committed current sidebar capacity limits as the new base capacities.",
            type="message",
        )

    # 1-Click Executive Brief Modal (Preview + PDF Download)
    @reactive.effect
    @reactive.event(input.open_brief_modal_btn)
    def _open_brief_modal():
        res, _ = live_solve_output()
        base = pinned_baseline()
        base_res = base["result"] if base is not None else None
        preview_ui = _build_executive_brief_preview_ui(
            res, base_res=base_res, options=_current_options()
        )
        modal = ui.modal(
            preview_ui,
            title="Executive Summary Brief (PDF)",
            size="l",
            easy_close=True,
            footer=ui.div(
                ui.download_button(
                    "download_exec_brief_pdf",
                    "Download PDF",
                    class_="btn-sm btn-primary",
                ),
                ui.tags.button(
                    "Copy Text",
                    type="button",
                    class_="btn btn-outline-secondary btn-sm",
                    data_copy_target="exec_brief_text",
                ),
                ui.modal_button("Close"),
                class_="d-flex align-items-center gap-2",
            ),
        )
        ui.modal_show(modal)

    # Reset sidebar sliders back to base capacity limits, beta = 0.00, lambda = 0.00, alpha = 0.95
    @reactive.effect
    @reactive.event(input.reset_sliders_btn)
    def _on_reset_sliders():
        slider_init_limits.set({})
        _bump_sliders()
        ui.update_slider("min_fill_rate", value=0.00)
        ui.update_slider("min_joint_sl", value=0.00)
        ui.update_radio_buttons("risk_posture", selected="cost_focused")
        ui.update_slider("risk_aversion", value=0.00)
        ui.update_slider("cvar_alpha", value=0.95)
        ui.notification_show(
            "Sliders reset to base capacity limits, β = 0.00, Cost-Focused (λ = 0.00), and α = 0.95.",
            type="message",
        )

    # ------------------------------------------------------------------
    # Save / Load Scenarios Modal (Posit Connect Pins / local folder)
    # ------------------------------------------------------------------
    def _bump_scenarios():
        with reactive.isolate():
            scenarios_refresh_nonce.set(scenarios_refresh_nonce() + 1)

    @reactive.effect
    @reactive.event(input.open_scenarios_modal_btn)
    def _open_scenarios_modal():
        _bump_scenarios()
        if scenario_store is None:
            storage_pill = ui.div(
                ui.tags.strong("Storage Unavailable:"),
                ui.span(scenario_store_error or "Unable to initialize Pins board."),
                class_="alert alert-danger py-2 mb-3",
            )
        else:
            storage_pill = ui.div(
                ui.div(
                    ui.tags.strong("Storage Backend:"),
                    ui.span(scenario_store.backend_label),
                    class_="metric-pill",
                ),
                class_="metric-pill-bar",
            )

        modal = ui.modal(
            storage_pill,
            ui.layout_columns(
                ui.card(
                    ui.card_header("Save Current Scenario"),
                    ui.p(
                        "Captures all items, base capacities, current What-If sliders, "
                        "service-level targets, and solver settings.",
                        class_="small text-muted mb-2",
                    ),
                    ui.input_text(
                        "save_scenario_name",
                        "Scenario Name",
                        placeholder="e.g. Q4 Peak Capacity Plan",
                    ),
                    ui.input_text(
                        "save_scenario_notes",
                        "Notes (Optional)",
                        placeholder="Brief description of assumptions",
                    ),
                    ui.input_action_button(
                        "save_scenario_btn",
                        "Save Scenario",
                        class_="btn-primary w-100 mt-1",
                    ),
                    ui.p(
                        "Saving under an existing name automatically creates a new version.",
                        class_="small text-muted mt-2 mb-0",
                    ),
                ),
                ui.card(
                    ui.card_header("Load or Manage Saved Scenarios"),
                    ui.output_ui("saved_scenarios_controls_ui"),
                ),
                col_widths=[6, 6],
            ),
            title="Saved Scenario Library",
            size="l",
            easy_close=True,
            footer=ui.modal_button("Close"),
        )
        ui.modal_show(modal)

    @render.ui
    def saved_scenarios_controls_ui():
        _ = scenarios_refresh_nonce()
        if scenario_store is None:
            return ui.p(
                "Configure Posit Connect Pins or local folder storage to load scenarios.",
                class_="small text-muted mb-0",
            )
        try:
            summaries = scenario_store.list_scenarios()
        except Exception as exc:
            return ui.div(
                f"Failed to list saved scenarios: {exc}",
                class_="alert alert-danger py-2 mb-0",
            )
        if not summaries:
            return ui.div(
                "No saved scenarios yet. Enter a name on the left and click ",
                ui.tags.strong("Save Scenario"),
                " to store your first plan.",
                class_="text-muted small py-2 mb-0",
            )

        choices = {
            s.pin_name: (f"{s.display_name} ({s.saved_at})" if s.saved_at else s.display_name)
            for s in summaries
        }
        return ui.div(
            ui.input_select(
                "saved_scenario_select",
                "Saved Scenario",
                choices=choices,
                selected=summaries[0].pin_name,
            ),
            ui.output_ui("saved_scenario_version_ui"),
            ui.output_ui("saved_scenario_notes_ui"),
            ui.layout_columns(
                ui.input_action_button(
                    "load_scenario_btn",
                    "Load Selected",
                    class_="btn-primary w-100",
                ),
                ui.input_action_button(
                    "delete_scenario_btn",
                    "Delete",
                    class_="btn-outline-danger w-100",
                ),
                col_widths=[8, 4],
                class_="mt-2",
            ),
        )

    @render.ui
    def saved_scenario_version_ui():
        _ = scenarios_refresh_nonce()
        if scenario_store is None:
            return None
        pin_name = input.saved_scenario_select() if "saved_scenario_select" in input else None
        if not pin_name:
            return None
        try:
            versions = scenario_store.list_versions(str(pin_name))
        except Exception:
            return None
        if not versions:
            return None
        ver_choices = {"": "Latest Version"}
        for idx, v in enumerate(versions):
            tag = "Latest" if idx == 0 else f"v{len(versions) - idx}"
            lbl = f"{tag} — {v.created}" if v.created else f"{tag} — {v.version}"
            ver_choices[v.version] = lbl
        return ui.input_select(
            "saved_scenario_version_select",
            "Version",
            choices=ver_choices,
            selected="",
        )

    @render.ui
    def saved_scenario_notes_ui():
        _ = scenarios_refresh_nonce()
        if scenario_store is None:
            return None
        pin_name = input.saved_scenario_select() if "saved_scenario_select" in input else None
        if not pin_name:
            return None
        try:
            summaries = scenario_store.list_scenarios()
            match = next((s for s in summaries if s.pin_name == str(pin_name)), None)
        except Exception:
            match = None
        if match is None or not match.notes:
            return None
        return ui.div(
            ui.tags.strong("Notes: "),
            match.notes,
            class_="small text-muted mb-2",
        )

    @reactive.effect
    @reactive.event(input.save_scenario_btn)
    def _on_save_scenario():
        if scenario_store is None:
            ui.notification_show(
                f"Scenario storage unavailable: {scenario_store_error}",
                type="error",
                duration=8,
            )
            return
        name = str(input.save_scenario_name() or "").strip()
        notes = str(input.save_scenario_notes() or "").strip()
        if not name:
            ui.notification_show("Enter a scenario name before saving.", type="warning")
            return
        try:
            eff_caps = effective_capacities()
            what_if = {
                str(r): float(lim)
                for r, lim in zip(eff_caps["resource"], eff_caps["limit"])
            }
            raw_fill = input.min_fill_rate()
            raw_joint = input.min_joint_sl()
            raw_lam = input.risk_aversion()
            raw_alpha = input.cvar_alpha()
            snapshot = ScenarioSnapshot(
                name=name,
                notes=notes,
                saved_at=utc_now_iso(),
                items_df=items_data(),
                capacities_df=capacities_data(),
                what_if_limits=what_if,
                min_fill_rate=float(raw_fill) if raw_fill is not None else 0.0,
                min_joint_service_level=float(raw_joint) if raw_joint is not None else 0.0,
                time_limit_sec=float(time_limit_val()),
                mip_gap=float(mip_gap_val()),
                risk_aversion=float(raw_lam) if raw_lam is not None else 0.0,
                cvar_alpha=float(raw_alpha) if raw_alpha is not None else 0.95,
                cvar_scenarios=int(cvar_scenarios_val()),
                cvar_seed=int(cvar_seed_val()),
            )
            saved = scenario_store.save_scenario(snapshot)
            _bump_scenarios()
            ui.update_text("save_scenario_name", value="")
            ui.update_text("save_scenario_notes", value="")
            ui.notification_show(
                f"Saved scenario '{saved.display_name}' to {scenario_store.backend_label}.",
                type="message",
            )
        except Exception as exc:
            ui.notification_show(f"Could not save scenario: {exc}", type="error", duration=8)

    @reactive.effect
    @reactive.event(input.load_scenario_btn)
    def _on_load_scenario():
        if scenario_store is None:
            return
        pin_name = input.saved_scenario_select() if "saved_scenario_select" in input else None
        if not pin_name:
            ui.notification_show("Select a scenario to load.", type="warning")
            return
        raw_ver = (
            input.saved_scenario_version_select()
            if "saved_scenario_version_select" in input
            else ""
        )
        version = str(raw_ver).strip() or None
        try:
            snap = scenario_store.load_scenario(str(pin_name), version=version)
            items_data.set(snap.items_df.copy())
            capacities_data.set(snap.capacities_df.copy())
            slider_init_limits.set(dict(snap.what_if_limits))
            time_limit_val.set(float(snap.time_limit_sec))
            mip_gap_val.set(float(snap.mip_gap))
            cvar_scenarios_val.set(int(snap.cvar_scenarios))
            cvar_seed_val.set(int(snap.cvar_seed))
            pinned_baseline.set(None)
            _clear_sweeps()
            _bump_sliders()
            ui.update_slider("min_fill_rate", value=float(snap.min_fill_rate))
            ui.update_slider("min_joint_sl", value=float(snap.min_joint_service_level))
            ui.update_radio_buttons(
                "risk_posture",
                selected=_posture_key_for_lambda(float(snap.risk_aversion)) or "",
            )
            ui.update_slider("risk_aversion", value=float(snap.risk_aversion))
            ui.update_slider("cvar_alpha", value=float(snap.cvar_alpha))
            ui.modal_remove()
            ver_txt = f" (version {version})" if version else ""
            ui.notification_show(
                f"Loaded scenario '{snap.name}'{ver_txt}.",
                type="message",
            )
        except Exception as exc:
            ui.notification_show(f"Could not load scenario: {exc}", type="error", duration=8)

    @reactive.effect
    @reactive.event(input.delete_scenario_btn)
    def _on_delete_scenario():
        if scenario_store is None:
            return
        pin_name = input.saved_scenario_select() if "saved_scenario_select" in input else None
        if not pin_name:
            ui.notification_show("Select a scenario to delete.", type="warning")
            return
        try:
            scenario_store.delete_scenario(str(pin_name))
            _bump_scenarios()
            ui.notification_show("Deleted saved scenario.", type="message")
        except Exception as exc:
            ui.notification_show(f"Could not delete scenario: {exc}", type="error", duration=8)

    # Baseline Pin / Clear handlers
    @reactive.effect
    @reactive.event(input.pin_baseline_btn)
    def _on_pin_baseline():
        res, err = live_solve_output()
        if err or res is None or res.total_expected_cost is None:
            ui.notification_show(
                "Resolve a feasible scenario before pinning as baseline.",
                type="warning",
            )
            return
        stocked = set(
            res.item_results.loc[res.item_results["optimal_q"] == 1, "item_id"]
            .astype(str)
            .tolist()
        )
        pinned_baseline.set(
            {
                "result": res,
                "stocked_set": stocked,
                "options": _current_options(),
            }
        )
        ui.notification_show(
            f"Pinned baseline ({_fmt_currency(res.total_expected_cost)}, {res.items_stocked} items stocked).",
            type="message",
        )

    @reactive.effect
    @reactive.event(input.clear_baseline_btn)
    def _on_clear_baseline():
        pinned_baseline.set(None)

    @render.ui
    def clear_baseline_ui():
        if pinned_baseline() is None:
            return None
        return ui.input_action_button(
            "clear_baseline_btn",
            "Clear Pinned Baseline",
            class_="btn-sm btn-outline-secondary w-100 mt-2",
        )

    # Model & Solver Details Modal
    @reactive.effect
    @reactive.event(input.open_model_modal_btn)
    def _open_model_modal():
        res, _ = live_solve_output()
        n_items = len(items_data())
        n_caps = len(capacities_data())
        pprint_txt = (
            res.model_summary
            if (res is not None and res.model_summary)
            else "No active Pyomo model summary yet."
        )
        modal = ui.modal(
            ui.div(
                ui.div(
                    ui.tags.strong("Binary Variables (qᵢ):"),
                    ui.span(f"{n_items}"),
                    class_="metric-pill",
                ),
                ui.div(
                    ui.tags.strong("Capacity Constraints:"),
                    ui.span(f"{n_caps}"),
                    class_="metric-pill",
                ),
                ui.div(
                    ui.tags.strong("Solver:"),
                    ui.span("Pyomo + HiGHS (APPSI)"),
                    class_="metric-pill",
                ),
                class_="metric-pill-bar",
            ),
            ui.h6("Solver & CVaR Settings (HiGHS)", class_="fw-semibold mt-2 mb-2"),
            ui.layout_columns(
                ui.input_numeric(
                    "modal_time_limit",
                    "Time Limit (s)",
                    value=float(time_limit_val()),
                    min=0.5,
                    max=600.0,
                    step=1.0,
                ),
                ui.input_numeric(
                    "modal_mip_gap",
                    "Relative MIP Gap",
                    value=float(mip_gap_val()),
                    min=0.0,
                    max=0.5,
                    step=1e-4,
                ),
                ui.input_numeric(
                    "modal_cvar_scenarios",
                    "CVaR Scenarios (S)",
                    value=int(cvar_scenarios_val()),
                    min=MIN_CVAR_SCENARIOS,
                    max=MAX_CVAR_SCENARIOS,
                    step=50,
                ),
                ui.input_numeric(
                    "modal_cvar_seed",
                    "Random Seed",
                    value=int(cvar_seed_val()),
                    min=0,
                    step=1,
                ),
                ui.div(
                    ui.input_action_button(
                        "apply_solver_settings_btn",
                        "Apply Settings",
                        class_="btn-sm btn-primary w-100",
                    ),
                    class_="d-flex align-items-end pb-3",
                ),
                col_widths=[2, 3, 2, 2, 3],
            ),
            ui.p(
                "Catalogs with ≤ 9 items use exact 2ⁿ enumeration for Mean–CVaR optimization; "
                "larger catalogs use stratified Latin Hypercube scenarios (S) with Common Random Numbers. "
                "Realized cost charts use exact 2ⁿ evaluation up to 12 items and 20,000 draws above.",
                class_="small text-muted mb-3",
            ),
            ui.h6("Algebraic Formulation", class_="fw-semibold mt-2 mb-2"),
            ui.tags.pre(
                "Sets:\n"
                "  I = items / SKUs\n"
                "  R = capacity resources\n"
                "  S = discrete demand scenarios (exact 2ⁿ for |I| ≤ 9, else stratified MC)\n\n"
                "Parameters:\n"
                "  pᵢ    ∈ [0, 1]   Bernoulli demand probability P(Dᵢ = 1)\n"
                "  cᵤ,ᵢ  ≥ 0        unit underage (stockout) cost\n"
                "  cₒ,ᵢ  ≥ 0        unit overage (leftover) cost\n"
                "  wᵢ,ᵣ  ≥ 0        resource r usage if item i is stocked\n"
                "  Cᵣ    ≥ 0        capacity limit for resource r (mutable)\n"
                "  dₛ,ᵢ  ∈ {0, 1}   realized demand in scenario s (probability πₛ)\n"
                "  λ     ∈ [0, 1]   risk aversion weight (0 = risk-neutral, 1 = pure CVaR)\n"
                "  α     ∈ (0, 1)   CVaR tail confidence level (e.g., 0.95 = worst 5%)\n\n"
                "Decision Variables:\n"
                "  qᵢ ∈ {0, 1}      1 = stock item i, 0 = skip\n"
                "  η  ∈ ℝ           VaR auxiliary threshold (used when λ > 0)\n"
                "  zₛ ≥ 0           scenario tail excess max(0, Lₛ(q) − η)\n\n"
                "Expected Cost & Net Savings Form:\n"
                "  E[L(q)] = ∑_{i ∈ I} [ cᵤ,ᵢ · pᵢ · (1 − qᵢ)  +  cₒ,ᵢ · (1 − pᵢ) · qᵢ ]\n"
                "  vᵢ      = cᵤ,ᵢ · pᵢ − cₒ,ᵢ · (1 − pᵢ)   (expected cost saved if stocked)\n"
                "  E[L(q)] = ∑_{i ∈ I} [ cᵤ,ᵢ · pᵢ ]  −  ∑_{i ∈ I} vᵢ · qᵢ\n\n"
                "Mean–CVaR Linear Objective (Rockafellar–Uryasev):\n"
                "  min  (1 − λ) · E[L(q)]  +  λ · CVaRₐ(q)\n"
                "  where  Lₛ(q)   = ∑_{i ∈ I} [ cᵤ,ᵢ · dₛ,ᵢ · (1 − qᵢ) + cₒ,ᵢ · (1 − dₛ,ᵢ) · qᵢ ]\n"
                "         zₛ      ≥ Lₛ(q) − η,   zₛ ≥ 0   ∀ s ∈ S\n"
                "         CVaRₐ   = η  +  (1 / (1 − α)) · ∑_{s ∈ S} πₛ · zₛ\n\n"
                "Multi-Capacity Constraints:\n"
                "  ∑_{i ∈ I} wᵢ,ᵣ · qᵢ ≤ Cᵣ          ∀ r ∈ R\n\n"
                "Optional Linear Service-Level Constraints:\n"
                "  Type-2 Fill Rate:        ∑_{i ∈ I} pᵢ · qᵢ ≥ β · ∑_{i ∈ I} pᵢ\n"
                "  Type-1 Joint SL (ind.):  ∑_{i: 0 < pᵢ < 1} (1 − qᵢ) · ln(1 − pᵢ) ≥ ln(β),\n"
                "                           qᵢ = 1 for all i with pᵢ = 1",
                class_="math-block mb-3",
            ),
            ui.tags.details(
                ui.tags.summary(
                    "Inspect Live Pyomo Model (pprint)",
                    class_="fw-semibold small text-muted mb-2",
                    style="cursor: pointer;",
                ),
                ui.tags.pre(pprint_txt, class_="model-pre mt-2"),
            ),
            title="Model & Solver Details (Pyomo + HiGHS)",
            size="xl",
            easy_close=True,
            footer=ui.modal_button("Close"),
        )
        ui.modal_show(modal)

    @reactive.effect
    @reactive.event(input.apply_solver_settings_btn)
    def _on_apply_solver_settings():
        try:
            tl = float(input.modal_time_limit())
            gap = float(input.modal_mip_gap())
            scen = int(round(float(input.modal_cvar_scenarios())))
            seed = int(round(float(input.modal_cvar_seed())))
            if not math.isfinite(tl) or tl <= 0:
                raise ValueError("Time limit must be positive.")
            if not math.isfinite(gap) or gap < 0:
                raise ValueError("MIP gap must be non-negative.")
            if scen < MIN_CVAR_SCENARIOS or scen > MAX_CVAR_SCENARIOS:
                raise ValueError(
                    f"CVaR scenarios must be between {MIN_CVAR_SCENARIOS:,} and {MAX_CVAR_SCENARIOS:,}."
                )
            if seed < 0:
                raise ValueError("Random seed must be a non-negative integer.")
            time_limit_val.set(tl)
            mip_gap_val.set(gap)
            cvar_scenarios_val.set(scen)
            cvar_seed_val.set(seed)
            ui.notification_show(
                f"Updated settings (time limit: {tl:g} s, gap: {gap:g}, CVaR S: {scen:,}, seed: {seed}).",
                type="message",
            )
        except Exception as exc:
            ui.notification_show(f"Invalid solver setting: {exc}", type="error")

    # Keep resource dropdowns synchronized with capacities_data
    @reactive.effect
    def _sync_resource_choices():
        caps = capacities_data()
        choices = _resource_choices(caps)
        resources = list(choices.keys())

        cur_sweep = input.sweep_resource()
        sel_sweep = cur_sweep if cur_sweep in resources else (resources[0] if resources else None)
        ui.update_select("sweep_resource", choices=choices, selected=sel_sweep)

        cur_trade = input.tradeoff_resource()
        if cur_trade in resources:
            sel_trade = cur_trade
        else:
            sel_trade = resources[0] if resources else None
            # Default to top bottleneck if available
            with reactive.isolate():
                res, _ = live_solve_output()
            if res is not None and not res.capacity_results.empty:
                b_rows = res.capacity_results.loc[res.capacity_results["is_bottleneck"]]
                if not b_rows.empty:
                    top_r = str(b_rows.sort_values("relax_cost_savings", ascending=False).iloc[0]["resource"])
                    if top_r in resources:
                        sel_trade = top_r
        ui.update_select("tradeoff_resource", choices=choices, selected=sel_trade)

        # Keep table "Blocked By" dropdown synced with resource list (zero underscores)
        blocker_choices: dict[str, str] = {"all": "All Constraints"}
        umap = _resource_unit_map(caps)
        for r_raw in resources:
            blocker_choices[r_raw] = "Blocked by " + _pretty_resource_label(
                r_raw, umap.get(r_raw, ""), include_unit=False
            )
        with reactive.isolate():
            cur_blocker = (
                input.solution_blocker_filter()
                if "solution_blocker_filter" in input
                else "all"
            )
        sel_blocker = cur_blocker if cur_blocker in blocker_choices else "all"
        ui.update_select(
            "solution_blocker_filter", choices=blocker_choices, selected=sel_blocker
        )

    # Clear sweeps helper
    def _clear_sweeps():
        sweep_df.set(pd.DataFrame())
        sweep_meta.set({})
        sweep_error.set(None)
        sl_sweep_result.set(None)
        sl_sweep_meta.set({})
        sl_sweep_error.set(None)
        risk_sweep_result.set(None)
        risk_sweep_meta.set({})
        risk_sweep_error.set(None)

    def _clear_staged_csvs():
        staged_items_df.set(None)
        staged_items_name.set("")
        staged_caps_df.set(None)
        staged_caps_name.set("")

    @reactive.effect
    @reactive.event(input.clear_staged_csv_btn)
    def _on_clear_staged_csv():
        _clear_staged_csvs()

    @render.ui
    def staged_csv_banner():
        si = staged_items_df()
        sc = staged_caps_df()
        if si is None and sc is None:
            return None
        if si is not None and sc is None:
            msg = (
                f"Staged Items CSV '{staged_items_name()}' ({len(si)} rows) — "
                "now upload a matching Capacities CSV to apply both together."
            )
        else:
            msg = (
                f"Staged Capacities CSV '{staged_caps_name()}' ({len(sc)} rows) — "
                "now upload a matching Items CSV to apply both together."
            )
        return ui.div(
            ui.div(
                ui.tags.strong("Upload Staged: "),
                ui.span(msg),
                class_="me-3",
            ),
            ui.input_action_button(
                "clear_staged_csv_btn",
                "Discard Staged",
                class_="btn-sm btn-outline-secondary",
            ),
            class_="alert alert-info py-2 mt-2 mb-0 d-flex justify-content-between align-items-center flex-wrap gap-2",
        )

    def _apply_validated_dataset(items_clean: pd.DataFrame, caps_clean: pd.DataFrame):
        items_data.set(items_clean.copy())
        capacities_data.set(caps_clean.copy())
        pinned_baseline.set(None)
        slider_init_limits.set({})
        _clear_sweeps()
        _clear_staged_csvs()
        _bump_sliders()

    # Reset to default sample data
    @reactive.effect
    @reactive.event(input.reset_btn)
    def _on_reset():
        _apply_validated_dataset(default_items_df(), default_capacities_df())
        ui.update_slider("min_fill_rate", value=0.00)
        ui.update_slider("min_joint_sl", value=0.00)
        ui.notification_show("Reset to default 12-item sample dataset.", type="message")

    # CSV upload: Items (Excel-friendly + atomic pairing with staged Capacities CSV)
    @reactive.effect
    @reactive.event(input.items_csv)
    def _on_items_upload():
        file_info = input.items_csv()
        if not file_info:
            return
        fname = str(file_info[0]["name"])
        try:
            uploaded = load_items_csv(file_info[0]["datapath"])
        except Exception as exc:
            ui.notification_show(f"Items CSV error: {exc}", type="error", duration=8)
            return

        opts = _current_options()
        sc = staged_caps_df()
        if sc is not None:
            try:
                it_c, cap_c = validate_inputs(uploaded, sc, opts)
                _apply_validated_dataset(it_c, cap_c)
                ui.notification_show(
                    f"Loaded {len(it_c)} items and {len(cap_c)} constraints together.",
                    type="message",
                )
                return
            except ValidationError:
                pass

        try:
            it_c, cap_c = validate_inputs(uploaded, capacities_data(), opts)
            _apply_validated_dataset(it_c, cap_c)
            ui.notification_show(
                f"Loaded {len(it_c)} items from {fname}.",
                type="message",
            )
        except ValidationError as exc:
            # Stage cleanly if the mismatch is missing resource columns for the old schema
            if "missing resource usage column" in str(exc).lower():
                staged_items_df.set(uploaded.copy())
                staged_items_name.set(fname)
                ui.notification_show(
                    f"Staged '{fname}'. Now upload a matching Capacities CSV to apply both.",
                    type="warning",
                    duration=8,
                )
            else:
                ui.notification_show(f"Items CSV error: {exc}", type="error", duration=8)

    # CSV upload: Capacities (Excel-friendly + atomic pairing with staged Items CSV)
    @reactive.effect
    @reactive.event(input.caps_csv)
    def _on_caps_upload():
        file_info = input.caps_csv()
        if not file_info:
            return
        fname = str(file_info[0]["name"])
        try:
            uploaded_caps = load_capacities_csv(file_info[0]["datapath"])
        except Exception as exc:
            ui.notification_show(f"Capacities CSV error: {exc}", type="error", duration=8)
            return

        opts = _current_options()
        si = staged_items_df()
        if si is not None:
            try:
                it_c, cap_c = validate_inputs(si, uploaded_caps, opts)
                _apply_validated_dataset(it_c, cap_c)
                ui.notification_show(
                    f"Loaded {len(it_c)} items and {len(cap_c)} constraints together.",
                    type="message",
                )
                return
            except ValidationError as exc:
                ui.notification_show(
                    f"Capacities CSV does not match staged Items CSV: {exc}",
                    type="error",
                    duration=8,
                )
                return

        try:
            it_c, cap_c = validate_inputs(items_data().copy(), uploaded_caps, opts)
            _apply_validated_dataset(it_c, cap_c)
            ui.notification_show(
                f"Loaded {len(cap_c)} capacity constraints from {fname}.",
                type="message",
            )
        except ValidationError as exc:
            if "missing resource usage column" in str(exc).lower():
                staged_caps_df.set(uploaded_caps.copy())
                staged_caps_name.set(fname)
                ui.notification_show(
                    f"Staged '{fname}'. Now upload a matching Items CSV to apply both.",
                    type="warning",
                    duration=8,
                )
            else:
                ui.notification_show(
                    f"Capacities CSV error: {exc}", type="error", duration=8
                )

    # ------------------------------------------------------------------
    # Editable Input DataGrids (Tab 3)
    # ------------------------------------------------------------------
    @render.data_frame
    def items_grid():
        umap = _resource_unit_map(capacities_data())
        display_df, _, num_cols = _format_editable_items_display(items_data(), umap)
        styles = (
            [
                {
                    "cols": num_cols,
                    "style": {
                        "text-align": "right",
                        "font-variant-numeric": "tabular-nums",
                    },
                }
            ]
            if num_cols
            else None
        )
        return render.DataGrid(
            display_df,
            editable=True,
            selection_mode="rows",
            styles=styles,
            width="100%",
            height="360px",
        )

    @items_grid.set_patch_fn
    def _patch_items(*, patch: render.CellPatch) -> render.CellValue:
        df = items_data().copy()
        umap = _resource_unit_map(capacities_data())
        col_idx = patch["column_index"]
        row_idx = patch["row_index"]
        col_name = str(df.columns[col_idx])
        col_label = _pretty_column_name(col_name, umap)
        raw_val = patch["value"]

        if col_name == "item_id":
            text = str(raw_val).strip()
            if not text:
                raise SafeException("Item ID cannot be blank.")
            if "," in text:
                raise SafeException("Item ID cannot contain commas.")
            other_ids = (
                df["item_id"].drop(index=df.index[row_idx]).astype(str).str.strip().tolist()
            )
            if text in other_ids:
                raise SafeException(f"Duplicate Item ID '{text}'.")
            df.iloc[row_idx, col_idx] = text
            items_data.set(df)
            return _pretty_item_label(text)

        try:
            cleaned = str(raw_val).replace("$", "").replace(",", "").strip()
            if col_name == "prob" and "%" in cleaned:
                raise SafeException(
                    "Enter Demand Prob as a decimal between 0 and 1 (e.g., 0.85 instead of 85%)."
                )
            val = float(cleaned)
        except SafeException:
            raise
        except (TypeError, ValueError) as exc:
            raise SafeException(f"'{col_label}' must be a valid number.") from exc

        if not math.isfinite(val):
            raise SafeException(f"'{col_label}' must be finite.")
        if col_name == "prob" and not (0.0 <= val <= 1.0):
            raise SafeException("'Demand Prob' must be between 0 and 1.")
        if col_name != "prob" and val < 0.0:
            raise SafeException(f"'{col_label}' must be non-negative.")

        df.iloc[row_idx, col_idx] = val
        items_data.set(df)
        if col_name in capacities_data()["resource"].astype(str).tolist():
            _preserve_slider_values()
            _bump_sliders()
        if col_name == "prob":
            dec = _infer_column_decimals(df[col_name], min_dec=2, max_dec=3)
        elif col_name in ("underage_cost", "overage_cost"):
            dec = 2
        else:
            dec = _infer_column_decimals(df[col_name], min_dec=1, max_dec=2)
        return _fmt_fixed(val, dec)

    @render.data_frame
    def capacities_grid():
        caps = capacities_data()
        umap = _resource_unit_map(caps)
        display_df, _, num_cols = _format_editable_caps_display(caps, umap)
        styles = (
            [
                {
                    "cols": num_cols,
                    "style": {
                        "text-align": "right",
                        "font-variant-numeric": "tabular-nums",
                    },
                }
            ]
            if num_cols
            else None
        )
        return render.DataGrid(
            display_df,
            editable=True,
            selection_mode="rows",
            styles=styles,
            width="100%",
            height="220px",
        )

    @capacities_grid.set_patch_fn
    def _patch_capacities(*, patch: render.CellPatch) -> render.CellValue:
        caps = capacities_data().copy()
        items = items_data().copy()
        col_idx = patch["column_index"]
        row_idx = patch["row_index"]
        col_name = str(caps.columns[col_idx])
        raw_val = patch["value"]

        if col_name == "resource":
            new_name = str(raw_val).strip()
            old_name = str(caps.iloc[row_idx, col_idx]).strip()
            unit_val = str(caps.iloc[row_idx]["unit"]).strip()
            if not new_name:
                raise SafeException("Resource name cannot be blank.")
            if "," in new_name:
                raise SafeException("Resource name cannot contain commas.")
            if new_name.lower() in RESERVED_RESOURCE_NAMES:
                raise SafeException(
                    f"'{new_name}' is a reserved column name. Please choose another name."
                )
            new_pretty = _pretty_resource_label(new_name, unit_val, include_unit=False)
            other_rows = caps.drop(index=caps.index[row_idx])
            other_raw = other_rows["resource"].astype(str).str.strip().tolist()
            other_pretty = [
                _pretty_resource_label(r, str(u).strip(), include_unit=False).lower()
                for r, u in zip(other_rows["resource"], other_rows["unit"])
            ]
            if new_name in other_raw or new_pretty.lower() in other_pretty:
                raise SafeException(f"Duplicate resource name '{new_pretty}'.")
            if new_name != old_name and new_name in items.columns:
                raise SafeException(f"Column '{new_pretty}' already exists in the items table.")
            caps.iloc[row_idx, col_idx] = new_name
            if old_name in items.columns and old_name != new_name:
                items = items.rename(columns={old_name: new_name})
                items_data.set(items)
            with reactive.isolate():
                init_map = dict(slider_init_limits() or {})
            if old_name in init_map:
                init_map[new_name] = init_map.pop(old_name)
                slider_init_limits.set(init_map)
            capacities_data.set(caps)
            _bump_sliders()
            return new_pretty

        if col_name == "unit":
            text = str(raw_val).strip()
            caps.iloc[row_idx, col_idx] = text
            capacities_data.set(caps)
            _bump_sliders()
            return text

        try:
            cleaned = str(raw_val).replace(",", "").strip()
            val = float(cleaned)
        except (TypeError, ValueError) as exc:
            raise SafeException("'Limit' must be a valid number.") from exc
        if not math.isfinite(val) or val < 0.0:
            raise SafeException("'Limit' must be a finite non-negative number.")

        res_key = str(caps.iloc[row_idx]["resource"]).strip()
        with reactive.isolate():
            init_map = dict(slider_init_limits() or {})
        if res_key in init_map:
            init_map.pop(res_key, None)
            slider_init_limits.set(init_map)
        caps.iloc[row_idx, col_idx] = val
        capacities_data.set(caps)
        _bump_sliders()
        limit_dec = _infer_column_decimals(caps["limit"], min_dec=1, max_dec=2)
        return _fmt_fixed(val, limit_dec)

    # Add / delete items
    @reactive.effect
    @reactive.event(input.add_item_btn)
    def _on_add_item():
        df = items_data().copy()
        existing = set(df["item_id"].astype(str).tolist())
        idx = len(df) + 1
        while f"SKU-{idx:02d}" in existing:
            idx += 1
        new_row = {
            "item_id": f"SKU-{idx:02d}",
            "prob": 0.5,
            "underage_cost": 100.0,
            "overage_cost": 30.0,
        }
        for col in df.columns:
            if col not in new_row:
                new_row[col] = 0.0
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        items_data.set(df)

    @reactive.effect
    @reactive.event(input.delete_item_btn)
    def _on_delete_items():
        selection = items_grid.cell_selection()
        selected_rows = list(selection.get("rows", ())) if selection else []
        if not selected_rows:
            ui.notification_show("Select at least one item row to delete.", type="warning")
            return
        df = items_data().copy()
        if len(selected_rows) >= len(df):
            ui.notification_show("Cannot delete all items; at least one item is required.", type="error")
            return
        keep_mask = [i not in selected_rows for i in range(len(df))]
        items_data.set(df.loc[keep_mask].reset_index(drop=True))
        _preserve_slider_values()
        _bump_sliders()

    # Add / delete capacity constraints
    @reactive.effect
    @reactive.event(input.add_cap_btn)
    def _on_add_cap():
        res_name = str(input.new_resource_name() or "").strip()
        if not res_name:
            ui.notification_show("Enter a name for the new capacity resource.", type="warning")
            return
        if "," in res_name:
            ui.notification_show("Resource name cannot contain commas.", type="error")
            return
        if res_name.lower() in RESERVED_RESOURCE_NAMES:
            ui.notification_show(
                f"'{res_name}' is a reserved column name. Please choose another name.",
                type="error",
            )
            return
        caps = capacities_data().copy()
        items = items_data().copy()
        if res_name in caps["resource"].astype(str).tolist() or res_name in items.columns:
            ui.notification_show(f"Resource '{res_name}' already exists.", type="error")
            return
        raw_limit = input.new_resource_limit()
        try:
            limit_val = float(raw_limit)
        except (TypeError, ValueError):
            ui.notification_show("Capacity limit must be a number.", type="error")
            return
        if not math.isfinite(limit_val) or limit_val < 0.0:
            ui.notification_show("Capacity limit must be non-negative.", type="error")
            return
        unit_val = str(input.new_resource_unit() or "").strip()

        new_cap = pd.DataFrame([{"resource": res_name, "limit": limit_val, "unit": unit_val}])
        caps = pd.concat([caps, new_cap], ignore_index=True)
        items[res_name] = 0.0
        items_data.set(items)
        capacities_data.set(caps)
        _bump_sliders()
        ui.update_text("new_resource_name", value="")
        ui.update_text("new_resource_unit", value="")
        ui.notification_show(
            f"Added '{_pretty_resource_label(res_name, unit_val, include_unit=False)}' constraint and slider.",
            type="message",
        )

    @reactive.effect
    @reactive.event(input.delete_cap_btn)
    def _on_delete_caps():
        selection = capacities_grid.cell_selection()
        selected_rows = list(selection.get("rows", ())) if selection else []
        if not selected_rows:
            ui.notification_show(
                "Select at least one capacity constraint row to delete.", type="warning"
            )
            return
        caps = capacities_data().copy()
        if len(selected_rows) >= len(caps):
            ui.notification_show(
                "Cannot delete all capacity constraints; keep at least one.", type="error"
            )
            return
        drop_resources = caps.iloc[selected_rows]["resource"].astype(str).tolist()
        keep_mask = [i not in selected_rows for i in range(len(caps))]
        caps = caps.loc[keep_mask].reset_index(drop=True)
        items = items_data().copy()
        items = items.drop(columns=[c for c in drop_resources if c in items.columns])
        items_data.set(items)
        capacities_data.set(caps)
        _bump_sliders()

    @render.ui
    def validation_banner():
        try:
            items, caps = validate_inputs(
                items_data(), capacities_data(), _current_options()
            )
            return ui.div(
                ui.tags.strong("Inputs valid: "),
                f"{len(items)} items × {len(caps)} capacity constraints — Decision Dashboard updates automatically.",
                class_="alert alert-success py-2 mb-3 status-banner",
            )
        except ValidationError as exc:
            return ui.div(
                ui.tags.strong("Validation error: "),
                str(exc),
                class_="alert alert-danger py-2 mb-3 status-banner",
            )

    # ------------------------------------------------------------------
    # Top-Bar Health Pill & Alert Banners (visible across all tabs)
    # ------------------------------------------------------------------
    @render.ui
    def solver_health_pill():
        res, err = live_solve_output()
        if err:
            return ui.span(
                ui.span(class_="health-dot", style=f"background:{COLOR_DANGER};"),
                "Input / Solver Error",
                class_="health-pill health-pill-err",
            )
        if res is None:
            return None
        if not res.verification_passed:
            return ui.span(
                ui.span(class_="health-dot", style=f"background:{COLOR_DANGER};"),
                "Verification Failed",
                class_="health-pill health-pill-err",
            )
        if res.status == "optimal":
            opts = _current_options()
            relaxed_tol = opts.mip_gap > 1e-4 or (
                res.mip_gap is not None and res.mip_gap > 1e-4
            )
            ms_txt = f"{res.solve_time_sec * 1000.0:.0f} ms"
            if relaxed_tol:
                return ui.span(
                    ui.span(class_="health-dot", style=f"background:{COLOR_BLOCKED};"),
                    f"Relaxed Gap · {ms_txt}",
                    class_="health-pill health-pill-warn",
                )
            if res.risk_aversion > 0.0:
                posture_lbl = _posture_display_name(res.risk_aversion)
                return ui.span(
                    ui.span(class_="health-dot", style=f"background:{COLOR_STOCKED};"),
                    f"{posture_lbl} · {ms_txt}",
                    class_="health-pill health-pill-ok",
                )
            return ui.span(
                ui.span(class_="health-dot", style=f"background:{COLOR_STOCKED};"),
                f"Optimal · {ms_txt}",
                class_="health-pill health-pill-ok",
            )
        if res.status == "feasible_time_limit":
            return ui.span(
                ui.span(class_="health-dot", style=f"background:{COLOR_BLOCKED};"),
                "Time Limit (Feasible)",
                class_="health-pill health-pill-warn",
            )
        return ui.span(
            ui.span(class_="health-dot", style=f"background:{COLOR_DANGER};"),
            "Infeasible",
            class_="health-pill health-pill-err",
        )

    @render.ui
    def status_banner():
        res, err = live_solve_output()
        if err:
            return ui.div(
                ui.tags.strong("Validation / Solver Error: "),
                err,
                class_="alert alert-danger status-banner",
            )
        if res is None:
            return None
        if not res.verification_passed:
            return ui.div(
                ui.tags.strong("Output Verification Failed — "),
                res.message,
                class_="alert alert-danger status-banner",
            )
        if res.status == "optimal":
            opts = _current_options()
            relaxed_tol = opts.mip_gap > 1e-4 or (
                res.mip_gap is not None and res.mip_gap > 1e-4
            )
            if relaxed_tol:
                return ui.div(
                    ui.tags.strong("Optimal Within Relaxed Tolerance — "),
                    res.message,
                    class_="alert alert-warning status-banner",
                )
            # Healthy verified optimum is shown via the compact top-bar health pill
            return None
        if res.status == "feasible_time_limit":
            return ui.div(
                ui.tags.strong("Feasible Solution (Time Limit Reached): "),
                res.message,
                class_="alert alert-warning status-banner",
            )
        return ui.div(
            ui.tags.strong("Infeasible Scenario: "),
            res.message,
            class_="alert alert-danger status-banner",
        )

    @render.ui
    def warnings_banner():
        res, _ = live_solve_output()
        if res is None or not res.warnings:
            return None
        items_li = [ui.tags.li(w) for w in res.warnings]
        return ui.div(
            ui.tags.strong("Data & Solver Notices:"),
            ui.tags.ul(*items_li, class_="mb-0 mt-1 ps-3"),
            class_="alert alert-warning py-2 status-banner",
        )

    @render.ui
    def baseline_diff_banner():
        base = pinned_baseline()
        res, _ = live_solve_output()
        if base is None or res is None or res.total_expected_cost is None:
            return None
        base_res: SolveResult = base["result"]
        if base_res.total_expected_cost is None:
            return None

        cost_delta = res.total_expected_cost - base_res.total_expected_cost
        pct_delta = (
            100.0 * cost_delta / base_res.total_expected_cost
            if base_res.total_expected_cost > 0
            else 0.0
        )
        cur_stocked = set(
            res.item_results.loc[res.item_results["optimal_q"] == 1, "item_id"]
            .astype(str)
            .tolist()
        )
        base_stocked: set[str] = base["stocked_set"]
        added = sorted(_pretty_item_label(i) for i in (cur_stocked - base_stocked))
        removed = sorted(_pretty_item_label(i) for i in (base_stocked - cur_stocked))

        if abs(cost_delta) < 0.005 and not added and not removed:
            detail = "Current plan matches the pinned baseline."
        else:
            parts = [
                f"Expected Cost {_fmt_signed_currency(cost_delta)} ({pct_delta:+.1f}%)"
            ]
            if (
                res.cvar_cost is not None
                and base_res.cvar_cost is not None
                and abs(res.cvar_alpha - base_res.cvar_alpha) < 1e-6
            ):
                cvar_delta = res.cvar_cost - base_res.cvar_cost
                cvar_pct = (
                    100.0 * cvar_delta / base_res.cvar_cost
                    if base_res.cvar_cost > 0
                    else 0.0
                )
                parts.append(
                    f"CVaR ({100*res.cvar_alpha:.0f}%) {_fmt_signed_currency(cvar_delta)} ({cvar_pct:+.1f}%)"
                )
            if added:
                parts.append(f"Added: {', '.join(added)}")
            if removed:
                parts.append(f"Removed: {', '.join(removed)}")
            detail = "  ·  ".join(parts)

        return ui.div(
            ui.tags.strong("vs. Pinned Baseline: "),
            detail,
            class_="baseline-banner",
        )

    @render.ui
    def kpi_total_cost():
        res, _ = live_solve_output()
        if res is None or res.total_expected_cost is None:
            return ui.value_box("Total Expected Cost", "—", theme="secondary")
        base = pinned_baseline()
        delta_el = None
        if base is not None and base["result"].total_expected_cost is not None:
            delta = res.total_expected_cost - base["result"].total_expected_cost
            delta_el = ui.div(
                f"{_fmt_signed_currency(delta)} vs. baseline",
                class_="kpi-delta",
            )
        sub = (
            f"Underage: {_fmt_currency(res.expected_underage_cost)} · "
            f"Overage: {_fmt_currency(res.expected_overage_cost)}"
        )
        return ui.value_box(
            "Total Expected Cost",
            _fmt_currency(res.total_expected_cost),
            sub,
            delta_el,
            theme="primary",
        )

    @render.ui
    def kpi_bottleneck_cost():
        res, _ = live_solve_output()
        if res is None or res.bottleneck_cost is None:
            return ui.value_box("Cost of Capacity Limits", "—", theme="secondary")
        penalty = res.bottleneck_cost
        title = (
            "Cost of Limits & Risk"
            if res.risk_aversion > 0.0
            else "Cost of Capacity Limits"
        )
        return ui.value_box(
            title,
            _fmt_currency(penalty),
            f"Unconstrained ideal: {_fmt_currency(res.unconstrained_expected_cost)}",
            theme="warning" if penalty > 1e-6 else "success",
        )

    @render.ui
    def kpi_items_stocked():
        res, _ = live_solve_output()
        if res is None or res.total_expected_cost is None:
            return ui.value_box("Items Stocked", "—", theme="secondary")
        base = pinned_baseline()
        delta_el = None
        if base is not None and base["result"].total_expected_cost is not None:
            diff = res.items_stocked - base["result"].items_stocked
            sign = "+" if diff > 0 else ("−" if diff < 0 else "")
            delta_el = ui.div(
                f"{sign}{abs(diff)} vs. baseline" if diff != 0 else "No change vs. baseline",
                class_="kpi-delta",
            )
        return ui.value_box(
            "Items Stocked",
            f"{res.items_stocked} / {res.total_items}",
            f"{100.0 * res.items_stocked / max(res.total_items, 1):.0f}% of catalog",
            delta_el,
            theme="info",
        )

    @render.ui
    def kpi_top_bottleneck():
        res, _ = live_solve_output()
        if res is None or res.capacity_results.empty or res.total_expected_cost is None:
            return ui.value_box("Top Bottleneck", "—", theme="secondary")
        cap_df = res.capacity_results
        primary = cap_df.loc[cap_df["bottleneck_status"] == "Active Bottleneck"]
        if not primary.empty:
            row = primary.sort_values("relax_cost_savings", ascending=False).iloc[0]
            pretty_r = _pretty_resource_label(str(row["resource"]), str(row["unit"]), include_unit=False)
            sav = float(row["relax_cost_savings"])
            return ui.value_box(
                "Top Bottleneck",
                pretty_r,
                f"Unlocks {_fmt_currency(sav)} if relaxed alone",
                theme="danger",
            )
        joint = cap_df.loc[cap_df["is_bottleneck"]]
        if not joint.empty:
            names = ", ".join(
                _pretty_resource_label(str(r), str(u), include_unit=False)
                for r, u in zip(joint["resource"], joint["unit"])
            )
            return ui.value_box(
                "Top Bottleneck",
                "Joint Limits",
                f"{names} jointly limit items",
                theme="warning",
            )
        return ui.value_box(
            "Top Bottleneck",
            "None",
            "No capacity limits restrict profit",
            theme="success",
        )

    @render.ui
    def executive_roi_card():
        res, err = live_solve_output()
        if err or res is None or res.total_expected_cost is None:
            return ui.div(
                ui.span("Action Required", class_="roi-badge roi-badge-danger"),
                ui.div(
                    "No feasible plan exists under current constraints.",
                    class_="roi-headline",
                ),
                ui.div(
                    "Relax one or more capacity limit sliders or lower the minimum β targets "
                    "in the sidebar to restore feasibility.",
                    class_="roi-ceiling-note",
                ),
            )

        cap_df = res.capacity_results
        primary = cap_df.loc[cap_df["bottleneck_status"] == "Active Bottleneck"]
        if not primary.empty:
            best = primary.sort_values(
                by=["relax_cost_savings", "relax_roi_per_unit"],
                ascending=[False, False],
                na_position="last",
            ).iloc[0]
            raw_r = str(best["resource"])
            unit = str(best["unit"]) if pd.notna(best["unit"]) else ""
            pretty_r = _pretty_resource_label(raw_r, unit, include_unit=False)
            savings = float(best["relax_cost_savings"])
            extra = float(best["relax_extra_capacity"]) if pd.notna(best["relax_extra_capacity"]) else 0.0
            new_limit = float(best["limit"]) + extra
            roi = float(best["relax_roi_per_unit"]) if pd.notna(best["relax_roi_per_unit"]) else float("nan")
            swap_text = _format_plan_swap(
                best.get("relax_added_items", ""),
                best.get("relax_removed_items", ""),
            )

            extra_str = f"+{extra:,.1f} {unit}".strip()
            new_lim_str = f"{new_limit:,.1f} {unit}".strip()
            roi_str = (
                f"{_fmt_currency(roi)} / {unit}" if (math.isfinite(roi) and unit) else (_fmt_currency(roi) if math.isfinite(roi) else "—")
            )

            ceiling_el = None
            total_gap = float(res.bottleneck_cost or 0.0)
            remaining = total_gap - savings
            if remaining > 1e-4:
                others = [
                    _pretty_resource_label(str(r), str(u), include_unit=False)
                    for r, u in zip(cap_df["resource"], cap_df["unit"])
                    if str(r) != raw_r and bool(cap_df.loc[cap_df["resource"] == r, "is_bottleneck"].iloc[0])
                ]
                other_txt = ", ".join(others) if others else "other active constraints"
                ceiling_el = ui.div(
                    f"Adding {pretty_r} beyond {new_lim_str} saves $0 alone. "
                    f"Unlocking the remaining {_fmt_currency(remaining)} requires expanding {other_txt}.",
                    class_="roi-ceiling-note",
                )

            headline_txt = (
                f"Expand {pretty_r} by {extra_str} (to {new_lim_str}) to improve Mean–CVaR objective by {_fmt_currency(savings)}."
                if res.risk_aversion > 0.0
                else f"Expand {pretty_r} by {extra_str} (to {new_lim_str}) to cut expected cost by {_fmt_currency(savings)}."
            )
            sav_label = "Objective Gain" if res.risk_aversion > 0.0 else "Cost Reduction"

            return ui.div(
                ui.span("Best Single-Constraint Move", class_="roi-badge roi-badge-primary"),
                ui.div(headline_txt, class_="roi-headline"),
                ui.div(
                    ui.div(
                        ui.div("Added Capacity", class_="roi-metric-label"),
                        ui.div(extra_str, class_="roi-metric-value"),
                        class_="roi-metric-tile",
                    ),
                    ui.div(
                        ui.div(sav_label, class_="roi-metric-label"),
                        ui.div(_fmt_currency(savings), class_="roi-metric-value", style=f"color:{COLOR_STOCKED};"),
                        class_="roi-metric-tile",
                    ),
                    ui.div(
                        ui.div("Return per Unit", class_="roi-metric-label"),
                        ui.div(roi_str, class_="roi-metric-value", style=f"color:{COLOR_PRIMARY};"),
                        class_="roi-metric-tile",
                    ),
                    class_="roi-metrics-grid",
                ),
                ui.div(ui.tags.strong("Plan Change: "), swap_text, class_="roi-plan-line"),
                ceiling_el,
                ui.input_action_button(
                    "simulate_expansion_btn",
                    f"Simulate: Set {pretty_r} to {new_lim_str}",
                    class_="btn-sm btn-outline-primary w-100 mt-2",
                ),
            )

        joint = cap_df.loc[cap_df["is_bottleneck"]]
        total_gap = float(res.bottleneck_cost or 0.0)
        if not joint.empty and total_gap > 1e-6:
            names = ", ".join(
                _pretty_resource_label(str(r), str(u), include_unit=False)
                for r, u in zip(joint["resource"], joint["unit"])
            )
            return ui.div(
                ui.span("Joint Expansion Required", class_="roi-badge roi-badge-warning"),
                ui.div(
                    f"No single constraint unlocks savings alone — expand {names} together.",
                    class_="roi-headline",
                ),
                ui.div(
                    f"Up to {_fmt_currency(total_gap)} in expected cost reduction remains available "
                    "once these constraints are relaxed jointly.",
                    class_="roi-ceiling-note",
                ),
            )

        if total_gap > 1e-6:
            opts = _current_options()
            has_sl = (
                (opts.min_fill_rate is not None and opts.min_fill_rate > 0.0)
                or (opts.min_joint_service_level is not None and opts.min_joint_service_level > 0.0)
            )
            has_risk = res.risk_aversion > 0.0
            posture_lbl = _posture_display_name(res.risk_aversion)
            if has_risk and has_sl:
                badge_txt = "Risk & Service-Level Premium"
                note_txt = (
                    f"Your {posture_lbl} posture and active service-level targets (β) are trading "
                    f"{_fmt_currency(total_gap)} in expected cost for stronger tail protection and service coverage."
                )
            elif has_risk:
                badge_txt = "Risk Protection Premium"
                note_txt = (
                    f"No capacity limits are blocking profitable items. Your {posture_lbl} posture trades "
                    f"{_fmt_currency(total_gap)} in expected cost to reduce bad-period tail cost. "
                    "Switch Risk Posture to Cost-Focused to return to the risk-neutral minimum."
                )
            else:
                badge_txt = "Service-Level Driven Gap"
                note_txt = (
                    "Active minimum service-level targets (β) are restricting the cost optimum. "
                    "Adjust the β targets in the sidebar to explore cost-vs-service tradeoffs."
                )
            return ui.div(
                ui.span(badge_txt, class_="roi-badge roi-badge-warning"),
                ui.div(
                    f"Expected cost is {_fmt_currency(total_gap)} above the risk-neutral unconstrained ideal.",
                    class_="roi-headline",
                ),
                ui.div(note_txt, class_="roi-ceiling-note"),
            )

        return ui.div(
            ui.span("At Unconstrained Optimum", class_="roi-badge roi-badge-success"),
            ui.div(
                f"Current capacities already achieve the ideal expected cost ({_fmt_currency(res.unconstrained_expected_cost)}).",
                class_="roi-headline",
            ),
            ui.div(
                "No additional capacity investment is needed to reduce expected cost further.",
                class_="roi-ceiling-note",
            ),
        )

    @reactive.effect
    @reactive.event(input.simulate_expansion_btn)
    def _on_simulate_expansion():
        if not input.simulate_expansion_btn():
            return
        res, err = live_solve_output()
        if err or res is None or res.capacity_results.empty:
            return
        primary = res.capacity_results.loc[
            res.capacity_results["bottleneck_status"] == "Active Bottleneck"
        ]
        if primary.empty:
            return
        best = primary.sort_values(
            by=["relax_cost_savings", "relax_roi_per_unit"],
            ascending=[False, False],
            na_position="last",
        ).iloc[0]
        raw_r = str(best["resource"])
        unit = str(best["unit"]) if pd.notna(best["unit"]) else ""
        pretty_r = _pretty_resource_label(raw_r, unit, include_unit=False)
        extra = float(best["relax_extra_capacity"]) if pd.notna(best["relax_extra_capacity"]) else 0.0
        target_lim = float(best["limit"]) + extra

        # Auto-pin current plan as baseline if none is pinned so before/after deltas appear immediately
        auto_pinned = False
        if pinned_baseline() is None and res.total_expected_cost is not None:
            stocked = set(
                res.item_results.loc[res.item_results["optimal_q"] == 1, "item_id"]
                .astype(str)
                .tolist()
            )
            pinned_baseline.set(
                {
                    "result": res,
                    "stocked_set": stocked,
                    "options": _current_options(),
                }
            )
            auto_pinned = True

        caps = capacities_data().reset_index(drop=True)
        matches = caps.index[caps["resource"].astype(str) == raw_r].tolist()
        if not matches:
            return
        idx = int(matches[0])
        totals_map = _total_resource_usage_map(items_data(), caps)
        s_min, s_max, _ = _slider_bounds_and_step(totals_map.get(raw_r, target_lim))
        clamped = min(max(target_lim, s_min), s_max)
        ui.update_slider(f"cap_slider_{idx}", value=clamped)
        pin_note = "Pinned current plan as baseline and " if auto_pinned else ""
        ui.notification_show(
            f"{pin_note}simulated {pretty_r} = {clamped:,.1f} {unit}.".strip(),
            type="message",
        )

    @render_plotly
    def cost_bridge_chart():
        res, _ = live_solve_output()
        return _build_cost_bridge_figure(res)

    @render.ui
    def risk_card_badge():
        res, _ = live_solve_output()
        if res is None or res.total_expected_cost is None:
            return None
        eval_txt = (
            f"Exact ({res.risk_eval_scenarios:,} states)"
            if res.risk_eval_method == "exact"
            else f"{res.risk_eval_scenarios:,} draws"
        )
        posture_lbl = _posture_display_name(res.risk_aversion)
        return ui.span(
            f"{posture_lbl} · α = {res.cvar_alpha:.2f} · {eval_txt}",
            class_="small text-muted fw-normal",
        )

    @render.ui
    def risk_narrative_ui():
        res, _ = live_solve_output()
        if res is None or res.total_expected_cost is None or res.cvar_cost is None:
            return None
        exp_val = float(res.total_expected_cost)
        cvar_val = float(res.cvar_cost)
        spread = cvar_val - exp_val
        spread_pct = (100.0 * spread / exp_val) if exp_val > 1e-6 else 0.0
        freq = _tail_frequency_phrase(res.cvar_alpha)

        if res.risk_aversion > 0.0 and res.risk_neutral_expected_cost is not None and res.risk_neutral_cvar_cost is not None:
            d_exp = exp_val - float(res.risk_neutral_expected_cost)
            d_cvar = cvar_val - float(res.risk_neutral_cvar_cost)
            posture_lbl = _posture_display_name(res.risk_aversion)
            if not res.risk_added_items and not res.risk_removed_items:
                return ui.div(
                    "On average, this plan incurs ",
                    ui.tags.strong(_fmt_currency(exp_val)),
                    " in expected cost and averages ",
                    ui.tags.strong(_fmt_currency(cvar_val)),
                    f" in a {freq} — the same stocking plan as Cost-Focused under current capacities.",
                    class_="risk-narrative",
                )
            swap_parts: list[str] = []
            if res.risk_added_items:
                swap_parts.append(
                    "adding " + ", ".join(_pretty_item_label(i) for i in res.risk_added_items)
                )
            if res.risk_removed_items:
                swap_parts.append(
                    "dropping " + ", ".join(_pretty_item_label(i) for i in res.risk_removed_items)
                )
            swap_str = f" ({', '.join(swap_parts)})" if swap_parts else ""
            if d_cvar < -0.005:
                exp_phrase = (
                    f"adds {_fmt_currency(d_exp)} to expected cost"
                    if d_exp > 0.005
                    else (
                        f"reduces expected cost by {_fmt_currency(abs(d_exp))}"
                        if d_exp < -0.005
                        else "keeps expected cost unchanged"
                    )
                )
                return ui.div(
                    ui.tags.strong(f"{posture_lbl} posture"),
                    f"{swap_str} {exp_phrase}, but reduces realized cost in a {freq} by ",
                    ui.tags.strong(_fmt_currency(abs(d_cvar))),
                    " (down to ",
                    ui.tags.strong(_fmt_currency(cvar_val)),
                    ").",
                    class_="risk-narrative risk-narrative-protected",
                )
            return ui.div(
                ui.tags.strong(f"{posture_lbl} posture"),
                f"{swap_str} changes expected cost by ",
                ui.tags.strong(_fmt_signed_currency(d_exp)),
                f" and shifts {freq} cost by ",
                ui.tags.strong(_fmt_signed_currency(d_cvar)),
                " (to ",
                ui.tags.strong(_fmt_currency(cvar_val)),
                ").",
                class_="risk-narrative",
            )

        return ui.div(
            "On average, this plan incurs ",
            ui.tags.strong(_fmt_currency(exp_val)),
            " in expected cost. In a ",
            f"{freq} of demand outcomes, realized cost averages ",
            ui.tags.strong(_fmt_currency(cvar_val)),
            " — ",
            ui.tags.strong(f"{_fmt_currency(spread)} above expected cost"),
            f" (+{spread_pct:.0f}%).",
            class_="risk-narrative",
        )

    @render.ui
    def risk_summary_tiles():
        res, _ = live_solve_output()
        if res is None or res.total_expected_cost is None or res.cvar_cost is None:
            return None
        base = pinned_baseline()
        base_res: SolveResult | None = base["result"] if base is not None else None
        same_alpha = (
            base_res is not None
            and base_res.cvar_cost is not None
            and abs(res.cvar_alpha - base_res.cvar_alpha) < 1e-6
        )

        def _delta_span(cur_val: float, prev_val: float | None):
            if prev_val is None:
                return None
            d = cur_val - prev_val
            if abs(d) < 0.01:
                return None
            cls = "risk-delta-good" if d < 0 else "risk-delta-warn"
            return ui.span(f" {_fmt_signed_currency(d)}", class_=cls)

        exp_val = float(res.total_expected_cost)
        cvar_val = float(res.cvar_cost)
        spread = cvar_val - exp_val
        spread_pct = (100.0 * spread / exp_val) if exp_val > 1e-6 else 0.0
        base_spread = (
            float(base_res.cvar_cost) - float(base_res.total_expected_cost)
            if same_alpha and base_res is not None and base_res.total_expected_cost is not None
            else None
        )
        short_lbl = _tail_short_label(res.cvar_alpha)
        return ui.div(
            ui.div(
                ui.div("Typical Period", class_="risk-tile-label"),
                ui.div(
                    _fmt_currency(exp_val),
                    _delta_span(
                        exp_val,
                        base_res.total_expected_cost if base_res else None,
                    ),
                    class_="risk-tile-value",
                ),
                ui.div("Expected cost across all demand outcomes", class_="risk-tile-sub"),
                class_="risk-tile",
            ),
            ui.div(
                ui.div(f"Bad Period ({short_lbl})", class_="risk-tile-label"),
                ui.div(
                    _fmt_currency(cvar_val),
                    _delta_span(
                        cvar_val,
                        base_res.cvar_cost if same_alpha and base_res else None,
                    ),
                    class_="risk-tile-value",
                ),
                ui.div(
                    f"CVaR at {100.0 * res.cvar_alpha:.0f}% confidence",
                    class_="risk-tile-sub",
                ),
                class_="risk-tile risk-tile-cvar",
            ),
            ui.div(
                ui.div("Tail Cost Exposure", class_="risk-tile-label"),
                ui.div(
                    f"+{_fmt_currency(spread)}",
                    _delta_span(spread, base_spread),
                    class_="risk-tile-value",
                ),
                ui.div(
                    f"+{spread_pct:.0f}% above expected cost in a bad period",
                    class_="risk-tile-sub",
                ),
                class_="risk-tile",
            ),
            class_="risk-tiles-grid",
        )

    @render.ui
    def risk_drivers_ui():
        res, _ = live_solve_output()
        if (
            res is None
            or not res.item_risk_drivers
            or res.cvar_cost is None
            or res.total_expected_cost is None
        ):
            return None
        exposure = float(res.cvar_cost) - float(res.total_expected_cost)
        if exposure <= 0.01:
            return None
        ranked = sorted(
            res.item_risk_drivers,
            key=lambda d: float(d.get("tail_exposure_contrib", 0.0)),
            reverse=True,
        )
        top = [d for d in ranked if float(d.get("tail_exposure_contrib", 0.0)) > 0.01][:3]
        if not top:
            return None
        top_sum = sum(float(d["tail_exposure_contrib"]) for d in top)
        share_pct = min(100.0, max(0.0, 100.0 * top_sum / exposure))
        parts: list[object] = []
        for idx, d in enumerate(top):
            if idx > 0:
                parts.append("  ·  ")
            item_lbl = _pretty_item_label(str(d["item_id"]))
            contrib = _fmt_currency(float(d["tail_exposure_contrib"]))
            if d["risk_type"] == "underage":
                note = "stockout risk, skipped"
            else:
                note = "overage risk, stocked"
            parts.append(ui.tags.strong(item_lbl))
            parts.append(f" (+{contrib} {note})")
        return ui.div(
            ui.tags.strong(
                f"Top drivers of the +{_fmt_currency(exposure)} tail cost exposure "
                f"({share_pct:.0f}% of exposure): "
            ),
            *parts,
            class_="risk-drivers-line",
        )

    @render.ui
    def risk_technical_details():
        res, _ = live_solve_output()
        if res is None or res.total_expected_cost is None:
            return None
        alpha_pct = f"{100.0 * res.cvar_alpha:.0f}%"
        odds_txt = _format_odds(res.max_cost_prob, res.risk_eval_method)
        worst_suffix = f" ({odds_txt})" if odds_txt else ""
        pills = [
            ui.div(
                ui.span(f"VaR ({alpha_pct}):"),
                ui.tags.strong(_fmt_currency(res.var_cost)),
                class_="risk-pill",
            ),
            ui.div(
                ui.span("Cost Std Dev:"),
                ui.tags.strong(_fmt_currency(res.cost_std)),
                class_="risk-pill",
            ),
            ui.div(
                ui.span("Theoretical Worst Case:"),
                ui.tags.strong(_fmt_currency(res.max_realized_cost)),
                ui.span(worst_suffix, class_="small text-muted") if worst_suffix else None,
                class_="risk-pill",
            ),
        ]
        if res.risk_aversion > 0.0 and res.opt_cvar_cost is not None:
            opt_txt = (
                "exact 2ⁿ"
                if res.risk_opt_method == "exact"
                else f"S={res.risk_opt_scenarios:,}"
            )
            pills.append(
                ui.div(
                    ui.span(f"Optimization CVaR ({opt_txt}):"),
                    ui.tags.strong(_fmt_currency(res.opt_cvar_cost)),
                    class_="risk-pill",
                )
            )
        return ui.tags.details(
            ui.tags.summary(
                "Technical Risk Statistics (VaR, Std Dev, Theoretical Worst Case)",
                class_="risk-tech-summary",
            ),
            ui.div(*pills, class_="risk-tech-row"),
            class_="risk-tech-details",
        )

    @render_plotly
    def cost_distribution_chart():
        res, _ = live_solve_output()
        base = pinned_baseline()
        base_res = base["result"] if base is not None else None
        return _build_cost_distribution_figure(res, base_res=base_res)

    # Stacked SKU-Contribution Capacity Verification Chart
    @render_plotly
    def capacity_chart():
        res, _ = live_solve_output()
        if res is None or res.total_expected_cost is None or res.capacity_results.empty:
            return _empty_figure("Resolve a feasible scenario to verify capacity constraints.")

        cap_df = res.capacity_results.copy().reset_index(drop=True)
        item_df = res.item_results
        stocked_df = item_df.loc[item_df["optimal_q"] == 1].copy()

        y_labels = [
            _pretty_resource_label(str(r), str(u), include_unit=True)
            for r, u in zip(cap_df["resource"], cap_df["unit"])
        ]
        raw_resources = cap_df["resource"].astype(str).tolist()
        limits = cap_df["limit"].astype(float).tolist()
        units = cap_df["unit"].astype(str).tolist()

        fig = go.Figure()

        # One stacked horizontal bar trace per stocked SKU
        for s_idx, (_, srow) in enumerate(stocked_df.iterrows()):
            item_lbl = _pretty_item_label(str(srow["item_id"]))
            x_pcts: list[float] = []
            custom_data: list[list[str]] = []
            for r_raw, lim, unit in zip(raw_resources, limits, units):
                usage = float(srow[r_raw])
                if lim > 0:
                    pct = 100.0 * usage / lim
                else:
                    pct = 0.0
                x_pcts.append(pct)
                custom_data.append(
                    [f"{usage:.1f} {unit}".strip(), f"{pct:.1f}%", f"{lim:.1f} {unit}".strip()]
                )

            fig.add_trace(
                go.Bar(
                    name=item_lbl,
                    y=y_labels,
                    x=x_pcts,
                    orientation="h",
                    marker={
                        "color": _SKU_STACK_PALETTE[s_idx % len(_SKU_STACK_PALETTE)],
                        "line": {"color": "#ffffff", "width": 1},
                    },
                    customdata=custom_data,
                    hovertemplate=(
                        f"<b>{item_lbl}</b><br>"
                        "Constraint: %{y}<br>"
                        "Contribution: %{customdata[0]} (%{customdata[1]} of %{customdata[2]})"
                        "<extra></extra>"
                    ),
                )
            )

        # End-of-bar total annotation proving used <= limit
        max_pct = 0.0
        for y_lbl, (_, crow) in zip(y_labels, cap_df.iterrows()):
            used = float(crow["used"])
            lim = float(crow["limit"])
            unit = str(crow["unit"])
            pct = float(crow["utilization_pct"]) if math.isfinite(float(crow["utilization_pct"])) else 100.0
            max_pct = max(max_pct, pct)
            b_status = str(crow["bottleneck_status"])
            if b_status == "Active Bottleneck":
                status_tag = "Active Bottleneck"
                tag_color = COLOR_DANGER
            elif b_status == "Co-Limiting":
                status_tag = "Co-Limiting"
                tag_color = COLOR_BLOCKED
            else:
                status_tag = "OK"
                tag_color = COLOR_STOCKED
            fig.add_annotation(
                x=pct + 2.0,
                y=y_lbl,
                text=f"<b>{pct:.0f}%</b> ({used:.1f}/{lim:.1f} {unit}) · <span style='color:{tag_color}'>{status_tag}</span>",
                showarrow=False,
                xanchor="left",
                font={"size": 11, "color": "#334155"},
            )

        fig.add_vline(
            x=100,
            line_dash="dash",
            line_color="#0f172a",
            line_width=2,
            annotation_text="100% Limit",
            annotation_position="top",
            annotation_font={"size": 11, "color": "#0f172a"},
        )

        fig.update_layout(
            barmode="stack",
            xaxis_title="Share of Capacity Limit Used (%)",
            xaxis_range=[0, max(138.0, max_pct + 38.0)],
            yaxis={"autorange": "reversed"},
            margin={"l": 16, "r": 24, "t": 28, "b": 40},
            height=max(245, 58 * len(y_labels) + 90),
            template="plotly_white",
            showlegend=bool(0 < len(stocked_df) <= 10),
            legend={
                "orientation": "h",
                "yanchor": "top",
                "y": -0.22,
                "xanchor": "center",
                "x": 0.5,
                "font": {"size": 10},
            },
        )
        return fig

    @render.ui
    def service_level_verification_ui():
        res, _ = live_solve_output()
        if res is None:
            return None
        opts = _current_options()
        feasible = res.total_expected_cost is not None
        fill_bar = _sl_progress_bar(
            "Aggregate Fill Rate (Type-2)",
            res.achieved_fill_rate,
            opts.min_fill_rate,
            enforced=opts.min_fill_rate is not None,
            feasible=feasible,
            tooltip_text=TYPE2_BETA_TOOLTIP,
        )
        joint_bar = _sl_progress_bar(
            "Joint Service Level (Independent Type-1)",
            res.achieved_joint_service_level,
            opts.min_joint_service_level,
            enforced=opts.min_joint_service_level is not None,
            feasible=feasible,
            tooltip_text=TYPE1_BETA_TOOLTIP,
        )
        return ui.div(fill_bar, joint_bar, class_="sl-section")

    @render.ui
    def capacity_summary_grid():
        res, _ = live_solve_output()
        if res is None or res.capacity_results.empty:
            return _render_sortable_table(
                pd.DataFrame(), {}, max_height="295px", empty_message="No capacity summary available."
            )
        display_df = _format_capacity_summary_df(res.capacity_results)
        qty_dec = max(
            _infer_column_decimals(display_df[c], min_dec=1, max_dec=2)
            for c in ("Used", "Limit", "Headroom")
            if c in display_df.columns
        )
        col_specs = {
            "Used": {"is_numeric": True, "decimals": qty_dec, "thousands": True},
            "Limit": {"is_numeric": True, "decimals": qty_dec, "thousands": True},
            "Headroom": {"is_numeric": True, "decimals": qty_dec, "thousands": True},
            "Utilization (%)": {"is_numeric": True, "decimals": 1},
            "Blocked SKUs": {"is_numeric": True, "decimals": 0},
            "Status": {"is_badge": True},
            "Solo Savings ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
        }
        return _render_sortable_table(display_df, col_specs, max_height="295px")

    # Dual-Mode Color-Coded Item Tradeoff Scatter Plot (Capacity vs. Risk-Value)
    @render_plotly
    def tradeoff_chart():
        res, _ = live_solve_output()
        if res is None or res.total_expected_cost is None or res.item_results.empty:
            return _empty_figure(
                "Resolve a feasible scenario to explore item cost-vs-capacity tradeoffs.",
                height=350,
            )

        view_mode = str(
            input.tradeoff_view_mode() if "tradeoff_view_mode" in input else "capacity"
        )
        df = res.item_results.copy()
        show_labels = len(df) <= 20
        scatter_mode = "markers+text" if show_labels else "markers"

        status_styles = [
            ("Stocked", COLOR_STOCKED, "circle"),
            ("Capacity-Blocked", COLOR_BLOCKED, "diamond"),
            ("Unprofitable", COLOR_UNPROFITABLE, "x"),
        ]

        if view_mode == "risk":
            exp_map = {
                str(d["item_id"]): float(d.get("tail_exposure_contrib", 0.0))
                for d in (res.item_risk_drivers or [])
            }
            cvar_map = {
                str(d["item_id"]): float(d.get("tail_cost_contrib", 0.0))
                for d in (res.item_risk_drivers or [])
            }
            df["_tail_exposure"] = [exp_map.get(str(i), 0.0) for i in df["item_id"]]
            df["_tail_cvar"] = [cvar_map.get(str(i), 0.0) for i in df["item_id"]]

            fig = go.Figure()
            for status_name, color, symbol in status_styles:
                sub = df.loc[df["decision_status"] == status_name]
                if sub.empty:
                    continue
                item_labels = [_pretty_item_label(v) for v in sub["item_id"]]
                sizes = [max(11.0, 10.0 + 18.0 * float(p)) for p in sub["prob"]]
                custom = [
                    [
                        f"{100.0 * float(srow['prob']):.0f}%",
                        _fmt_currency(float(srow["_tail_cvar"])),
                        _fmt_currency(float(srow["net_savings"])),
                        _build_tradeoff_resource_lines(srow, res.capacity_results, status_name),
                    ]
                    for _, srow in sub.iterrows()
                ]
                fig.add_trace(
                    go.Scatter(
                        name=status_name,
                        x=sub["expected_cost"],
                        y=sub["_tail_exposure"],
                        mode=scatter_mode,
                        text=item_labels,
                        textposition="top center",
                        textfont={"size": 10, "color": "#334155"},
                        marker={
                            "color": color,
                            "size": sizes,
                            "symbol": symbol,
                            "line": {"color": "#ffffff", "width": 1.5},
                        },
                        customdata=custom,
                        hovertemplate=(
                            "<b>%{text}</b><br>"
                            f"Status: {status_name}<br>"
                            "Demand Prob: %{customdata[0]}<br>"
                            "Expected Cost: $%{x:,.2f}<br>"
                            "Tail Exposure (+above expected): $%{y:,.2f}<br>"
                            "Bad-Period Cost (CVaR share): %{customdata[1]}<br>"
                            "Net Savings if Stocked: %{customdata[2]}<br>"
                            "<br><b>Resource Usage:</b><br>"
                            "%{customdata[3]}"
                            "<extra></extra>"
                        ),
                    )
                )

            fig.add_hline(
                y=0,
                line_dash="dash",
                line_color=COLOR_SLATE,
                annotation_text="Adds Tail Risk Above $0",
                annotation_position="bottom right",
                annotation_font={"size": 11, "color": COLOR_SLATE},
            )
            fig.update_layout(
                xaxis_title="Expected Cost Under Current Plan ($)",
                yaxis_title="Tail Cost Exposure (+above expected, $)",
                margin={"l": 20, "r": 24, "t": 20, "b": 44},
                height=360,
                template="plotly_white",
                showlegend=False,
            )
            return fig

        caps = effective_capacities()
        umap = _resource_unit_map(caps)
        sel_res = str(input.tradeoff_resource() or "")
        if sel_res not in res.item_results.columns:
            sel_res = str(caps["resource"].iloc[0]) if not caps.empty else ""
        if not sel_res or sel_res not in res.item_results.columns:
            return _empty_figure("No resource available for tradeoff chart.", height=350)

        x_label = _pretty_resource_label(sel_res, umap.get(sel_res, ""), include_unit=True)

        fig = go.Figure()
        for status_name, color, symbol in status_styles:
            sub = df.loc[df["decision_status"] == status_name]
            if sub.empty:
                continue
            item_labels = [_pretty_item_label(v) for v in sub["item_id"]]
            sizes = [max(11.0, 10.0 + 18.0 * float(p)) for p in sub["prob"]]
            custom = [
                [
                    f"{100.0 * float(srow['prob']):.0f}%",
                    _build_tradeoff_resource_lines(srow, res.capacity_results, status_name),
                ]
                for _, srow in sub.iterrows()
            ]
            fig.add_trace(
                go.Scatter(
                    name=status_name,
                    x=sub[sel_res],
                    y=sub["net_savings"],
                    mode=scatter_mode,
                    text=item_labels,
                    textposition="top center",
                    textfont={"size": 10, "color": "#334155"},
                    marker={
                        "color": color,
                        "size": sizes,
                        "symbol": symbol,
                        "line": {"color": "#ffffff", "width": 1.5},
                    },
                    customdata=custom,
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        f"Status: {status_name}<br>"
                        "Demand Prob: %{customdata[0]}<br>"
                        "Net Savings (if Stocked): $%{y:,.2f}<br>"
                        "<br><b>Resource Usage:</b><br>"
                        "%{customdata[1]}"
                        "<extra></extra>"
                    ),
                )
            )

        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color=COLOR_SLATE,
            annotation_text="Profitable Above $0",
            annotation_position="bottom right",
            annotation_font={"size": 11, "color": COLOR_SLATE},
        )
        fig.update_layout(
            xaxis_title=f"Resource Usage — {x_label}",
            yaxis_title="Net Expected Savings if Stocked ($)",
            margin={"l": 20, "r": 24, "t": 20, "b": 44},
            height=360,
            template="plotly_white",
            showlegend=False,
        )
        return fig

    # Keep Status pill labels updated with live item counts while preserving selection
    @reactive.effect
    def _sync_solution_status_counts():
        res, _ = live_solve_output()
        if res is None or res.item_results.empty:
            labels = {
                "all": "All (0)",
                "Stocked": "Stocked (0)",
                "Capacity-Blocked": "Capacity-Blocked (0)",
                "Unprofitable": "Unprofitable (0)",
            }
        else:
            df = res.item_results
            total = len(df)
            counts = df["decision_status"].value_counts().to_dict() if "decision_status" in df.columns else {}
            labels = {
                "all": f"All ({total})",
                "Stocked": f"Stocked ({int(counts.get('Stocked', 0))})",
                "Capacity-Blocked": f"Capacity-Blocked ({int(counts.get('Capacity-Blocked', 0))})",
                "Unprofitable": f"Unprofitable ({int(counts.get('Unprofitable', 0))})",
            }
        with reactive.isolate():
            cur_sel = (
                input.solution_status_filter()
                if "solution_status_filter" in input
                else "all"
            )
        sel = cur_sel if cur_sel in labels else "all"
        ui.update_radio_buttons(
            "solution_status_filter", choices=labels, selected=sel, inline=True
        )

    @reactive.effect
    @reactive.event(input.clear_solution_filters_btn)
    def _on_clear_solution_filters():
        ui.update_radio_buttons("solution_status_filter", selected="all")
        ui.update_select("solution_blocker_filter", selected="all")
        ui.update_text("solution_search", value="")

    def _filtered_solution_items() -> tuple[pd.DataFrame, int]:
        res, _ = live_solve_output()
        if res is None or res.item_results.empty:
            return pd.DataFrame(), 0
        total = len(res.item_results)
        filtered = _filter_solution_df(
            res.item_results,
            status_filter=str(input.solution_status_filter() or "all"),
            blocker_filter=str(input.solution_blocker_filter() or "all"),
            search_text=str(input.solution_search() or ""),
        )
        return filtered, total

    @render.ui
    def solution_filter_summary():
        filtered, total = _filtered_solution_items()
        if total == 0:
            return None
        return ui.span(
            f"Showing {len(filtered)} of {total} items",
            class_="filter-count-text",
        )

    @render.ui
    def solution_grid():
        res, _ = live_solve_output()
        if res is None or res.item_results.empty:
            return _render_sortable_table(
                pd.DataFrame(), {}, max_height="370px", empty_message="No solution available."
            )
        filtered, _ = _filtered_solution_items()
        if filtered.empty:
            return _render_sortable_table(
                pd.DataFrame(), {}, max_height="200px", empty_message="No items match the current filters."
            )
        umap = _resource_unit_map(res.capacity_results)
        show_all = bool(input.show_all_cols())
        tail_exp_map = {
            str(d["item_id"]): float(d.get("tail_exposure_contrib", 0.0))
            for d in (res.item_risk_drivers or [])
        }
        display_df = _format_planner_solution_df(
            filtered, umap, show_all=show_all, tail_exposure_map=tail_exp_map
        )

        # Inline '+ Added' / '- Dropped' badges vs Pinned Baseline (or vs Cost-Focused when λ > 0)
        item_tags: dict[str, tuple[str, str]] = {}
        base = pinned_baseline()
        if base is not None and res.total_expected_cost is not None:
            cur_stocked = set(
                res.item_results.loc[res.item_results["optimal_q"] == 1, "item_id"]
                .astype(str)
                .tolist()
            )
            base_stocked: set[str] = base["stocked_set"]
            for iid in cur_stocked - base_stocked:
                item_tags[_pretty_item_label(iid)] = ("+ Added", "diff-tag-add")
            for iid in base_stocked - cur_stocked:
                item_tags[_pretty_item_label(iid)] = ("− Dropped", "diff-tag-drop")
        elif res.risk_aversion > 0.0:
            for iid in res.risk_added_items:
                item_tags[_pretty_item_label(iid)] = ("+ Risk Add", "diff-tag-add")
            for iid in res.risk_removed_items:
                item_tags[_pretty_item_label(iid)] = ("− Risk Drop", "diff-tag-drop")

        col_specs: dict[str, dict[str, object]] = {
            "Status": {"is_badge": True},
            "Demand Prob (%)": {"is_numeric": True, "decimals": 1},
            "Critical Fractile (%)": {"is_numeric": True, "decimals": 1},
            "Expected Cost ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Net Savings if Stocked ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Tail Exposure ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Underage Cost ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Overage Cost ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Expected Underage ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Expected Overage ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
        }
        for col in display_df.columns:
            col_str = str(col)
            if col_str not in col_specs and col_str not in (
                "Item ID",
                "Status",
                "Blocking Constraint",
                "Unconstrained",
            ):
                dec = _infer_column_decimals(display_df[col_str], min_dec=1, max_dec=2)
                col_specs[col_str] = {"is_numeric": True, "decimals": dec, "thousands": True}
        return _render_sortable_table(
            display_df, col_specs, max_height="380px", item_tags=item_tags
        )

    # ------------------------------------------------------------------
    # Tab 2: Sensitivity Analysis (uses effective_capacities from sliders)
    # ------------------------------------------------------------------
    @reactive.effect
    @reactive.event(input.run_sweep_btn)
    def _on_run_sweep():
        resource = input.sweep_resource()
        if not resource:
            sweep_error.set("Select a capacity constraint to sweep.")
            return
        try:
            eff_caps = effective_capacities()
            cur_opts = _current_options()
            df = run_capacity_sweep(
                items_data(),
                eff_caps,
                resource=str(resource),
                max_multiplier=float(input.sweep_max_mult()),
                num_points=int(input.sweep_points()),
                options=SolveOptions(
                    time_limit_sec=float(time_limit_val()),
                    mip_gap=float(mip_gap_val()),
                    min_fill_rate=cur_opts.min_fill_rate,
                    min_joint_service_level=cur_opts.min_joint_service_level,
                    compute_bottleneck_diagnostics=False,
                    risk_aversion=cur_opts.risk_aversion,
                    cvar_alpha=cur_opts.cvar_alpha,
                    cvar_scenarios=cur_opts.cvar_scenarios,
                    cvar_seed=cur_opts.cvar_seed,
                ),
            )
            row = eff_caps.loc[eff_caps["resource"] == str(resource)].iloc[0]
            res_cur, _ = live_solve_output()
            unc_cost = res_cur.unconstrained_expected_cost if res_cur is not None else None
            sweep_df.set(df)
            sweep_meta.set(
                {
                    "resource": str(resource),
                    "pretty_label": _pretty_resource_label(
                        str(resource), str(row["unit"]), include_unit=True
                    ),
                    "unit": str(row["unit"]),
                    "current_limit": float(row["limit"]),
                    "unconstrained_cost": unc_cost,
                    "fingerprint": _scenario_fingerprint(),
                }
            )
            sweep_error.set(None)
        except Exception as exc:
            sweep_df.set(pd.DataFrame())
            sweep_meta.set({})
            sweep_error.set(str(exc))

    @render.ui
    def sweep_status():
        err = sweep_error()
        if err:
            return ui.div(
                ui.tags.strong("Sweep error: "), err, class_="alert alert-danger py-2"
            )
        df = sweep_df()
        if df.empty:
            return ui.div(
                "Choose a capacity constraint and click 'Run Capacity Sweep' to evaluate the cost tradeoff curve.",
                class_="text-muted small mb-2",
            )
        meta = sweep_meta()
        feas_n = int(df["feasible"].sum())
        res_label = meta.get("pretty_label") or _pretty_resource_label(
            meta.get("resource", ""), meta.get("unit", ""), include_unit=True
        )
        stale_badge = (
            ui.span(
                "Inputs changed since this sweep ran — click Run to refresh",
                class_="stale-sweep-badge",
            )
            if meta.get("fingerprint") != _scenario_fingerprint()
            else None
        )
        return ui.div(
            f"Completed sweep across {len(df)} limits for {res_label} "
            f"({feas_n} feasible, {len(df) - feas_n} infeasible).",
            stale_badge,
            class_="text-muted small mb-2",
        )

    @render_plotly
    def sweep_chart():
        df = sweep_df()
        if df.empty:
            return _empty_figure("Run a capacity sweep to generate the tradeoff curve.", height=380)
        feas = df.loc[df["feasible"]].copy()
        if feas.empty:
            return _empty_figure("No feasible points found across the swept range.", height=380)

        meta = sweep_meta()
        x_label = meta.get("pretty_label") or _pretty_resource_label(
            meta.get("resource", "Capacity Limit"), meta.get("unit", ""), include_unit=True
        )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=feas["capacity_limit"],
                y=feas["expected_cost"],
                mode="lines+markers",
                name="Total Expected Cost",
                line={"color": COLOR_PRIMARY, "width": 3},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=feas["capacity_limit"],
                y=feas["expected_underage"],
                mode="lines",
                name="Expected Underage",
                line={"color": COLOR_DANGER, "width": 2, "dash": "dot"},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=feas["capacity_limit"],
                y=feas["expected_overage"],
                mode="lines",
                name="Expected Overage",
                line={"color": COLOR_STOCKED, "width": 2, "dash": "dash"},
            )
        )

        cur_limit = meta.get("current_limit")
        if cur_limit is not None:
            fig.add_vline(
                x=cur_limit,
                line_dash="dash",
                line_color=COLOR_SLATE,
                annotation_text=f"Current ({cur_limit:g})",
                annotation_position="top right",
            )
        unc_cost = meta.get("unconstrained_cost")
        if unc_cost is not None and math.isfinite(unc_cost):
            fig.add_hline(
                y=unc_cost,
                line_dash="dot",
                line_color="#475569",
                annotation_text=f"Unconstrained ({_fmt_currency(unc_cost)})",
                annotation_position="bottom right",
            )

        fig.update_layout(
            xaxis_title=x_label,
            yaxis_title="Expected Cost ($)",
            hovermode="x unified",
            margin={"l": 20, "r": 20, "t": 30, "b": 40},
            height=400,
            template="plotly_white",
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "right",
                "x": 1,
            },
        )
        return fig

    @render.ui
    def sweep_grid():
        df = sweep_df()
        if df.empty:
            return _render_sortable_table(
                pd.DataFrame(),
                {},
                max_height="300px",
                empty_message="Run a capacity sweep to populate this table.",
            )
        display_df = _format_display_df(
            df.copy(), format_booleans=True, format_decisions=False
        )
        col_specs = {
            "Capacity Limit": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Feasible": {"is_badge": True},
            "Expected Cost": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Expected Underage": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Expected Overage": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Items Stocked": {"is_numeric": True, "decimals": 0},
            "Utilization (%)": {"is_numeric": True, "decimals": 1},
        }
        return _render_sortable_table(display_df, col_specs, max_height="320px")

    # Service-level (β) sweep execution
    @reactive.effect
    @reactive.event(input.run_sl_sweep_btn)
    def _on_run_sl_sweep():
        sl_type = str(input.sl_sweep_type() or "fill_rate")
        beta_range = input.sl_beta_range()
        if not beta_range or len(beta_range) != 2:
            sl_sweep_error.set("Specify a valid β range.")
            return
        beta_min, beta_max = float(beta_range[0]), float(beta_range[1])
        try:
            opts = _current_options()
            sw_res = run_service_level_sweep(
                items_data(),
                effective_capacities(),
                constraint_type=sl_type,
                beta_min=beta_min,
                beta_max=beta_max,
                num_points=int(input.sl_sweep_points()),
                options=opts,
            )
            res_cur, _ = live_solve_output()
            unc_cost = res_cur.unconstrained_expected_cost if res_cur is not None else None
            active_beta = (
                opts.min_fill_rate
                if sl_type == "fill_rate"
                else opts.min_joint_service_level
            )
            sl_sweep_result.set(sw_res)
            sl_sweep_meta.set(
                {
                    "constraint_type": sl_type,
                    "label": (
                        "Aggregate Fill Rate (Type-2 β)"
                        if sl_type == "fill_rate"
                        else "Joint Service Level (Independent Type-1 β)"
                    ),
                    "active_beta": active_beta,
                    "unconstrained_cost": unc_cost,
                    "fingerprint": _scenario_fingerprint(),
                }
            )
            sl_sweep_error.set(None)
        except Exception as exc:
            sl_sweep_result.set(None)
            sl_sweep_meta.set({})
            sl_sweep_error.set(str(exc))

    @render.ui
    def sl_sweep_status():
        err = sl_sweep_error()
        if err:
            return ui.div(
                ui.tags.strong("β sweep error: "), err, class_="alert alert-danger py-2"
            )
        sw_res: ServiceLevelSweepResult | None = sl_sweep_result()
        if sw_res is None or sw_res.summary_df.empty:
            return ui.div(
                "Select a service-level constraint and click 'Run β Sweep' "
                "to see how β affects optimal cost and stocking decisions.",
                class_="text-muted small mb-2",
            )
        df = sw_res.summary_df
        meta = sl_sweep_meta()
        feas = df.loc[df["feasible"]]
        feas_n = len(feas)
        infeas_n = len(df) - feas_n
        max_feas_str = f"{feas['beta_target'].max():.2f}" if feas_n > 0 else "none"
        stale_badge = (
            ui.span(
                "Inputs changed since this sweep ran — click Run to refresh",
                class_="stale-sweep-badge",
            )
            if meta.get("fingerprint") != _scenario_fingerprint()
            else None
        )
        return ui.div(
            f"Completed {meta.get('label', 'β')} sweep across {len(df)} points "
            f"({feas_n} feasible, {infeas_n} infeasible). "
            f"Max feasible β on grid: {max_feas_str}.",
            stale_badge,
            class_="text-muted small mb-2",
        )

    @render_plotly
    def sl_sweep_chart():
        sw_res: ServiceLevelSweepResult | None = sl_sweep_result()
        if sw_res is None or sw_res.summary_df.empty:
            return _empty_figure(
                "Run a β sensitivity sweep to generate the service-level tradeoff curve.",
                height=380,
            )
        df = sw_res.summary_df
        feas = df.loc[df["feasible"]].copy()
        if feas.empty:
            return _empty_figure(
                "No feasible β values found across the selected range.",
                height=380,
            )

        meta = sl_sweep_meta()
        fig = go.Figure()
        customdata = list(
            zip(
                feas["items_stocked"].tolist(),
                [
                    ", ".join(_pretty_item_label(p) for p in str(s).split(",") if p.strip()) or "None"
                    for s in feas["stocked_items"].tolist()
                ],
            )
        )
        fig.add_trace(
            go.Scatter(
                x=feas["beta_target"],
                y=feas["expected_cost"],
                mode="lines+markers",
                name="Total Expected Cost",
                line={"color": COLOR_PRIMARY, "width": 3},
                customdata=customdata,
                hovertemplate=(
                    "<b>β = %{x:.2f}</b><br>"
                    "Total Expected Cost: $%{y:,.2f}<br>"
                    "Items Stocked: %{customdata[0]}<br>"
                    "Plan: %{customdata[1]}<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=feas["beta_target"],
                y=feas["expected_underage"],
                mode="lines",
                name="Expected Underage",
                line={"color": COLOR_DANGER, "width": 2, "dash": "dot"},
                hovertemplate="β = %{x:.2f}<br>Underage: $%{y:,.2f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=feas["beta_target"],
                y=feas["expected_overage"],
                mode="lines",
                name="Expected Overage",
                line={"color": COLOR_STOCKED, "width": 2, "dash": "dash"},
                hovertemplate="β = %{x:.2f}<br>Overage: $%{y:,.2f}<extra></extra>",
            )
        )

        infeas = df.loc[~df["feasible"]]
        if not infeas.empty:
            fig.add_vrect(
                x0=float(infeas["beta_target"].min()),
                x1=float(df["beta_target"].max()),
                fillcolor=COLOR_DANGER,
                opacity=0.10,
                line_width=0,
                annotation_text="Infeasible (Capacity Exceeded)",
                annotation_position="top left",
            )

        active_beta = meta.get("active_beta")
        if active_beta is not None:
            fig.add_vline(
                x=float(active_beta),
                line_dash="dash",
                line_color=COLOR_SLATE,
                annotation_text=f"Active ({float(active_beta):.2f})",
                annotation_position="bottom right",
            )
        unc_cost = meta.get("unconstrained_cost")
        if unc_cost is not None and math.isfinite(unc_cost):
            fig.add_hline(
                y=float(unc_cost),
                line_dash="dot",
                line_color="#475569",
                annotation_text=f"Unconstrained ({_fmt_currency(unc_cost)})",
                annotation_position="bottom left",
            )

        fig.update_layout(
            xaxis_title=f"Target {meta.get('label', 'β')}",
            yaxis_title="Expected Cost ($)",
            hovermode="x unified",
            margin={"l": 20, "r": 20, "t": 30, "b": 40},
            height=400,
            template="plotly_white",
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "right",
                "x": 1,
            },
        )
        return fig

    @render_plotly
    def sl_decision_heatmap():
        sw_res: ServiceLevelSweepResult | None = sl_sweep_result()
        if sw_res is None or sw_res.decisions_df.empty:
            return _empty_figure(
                "Run a β sensitivity sweep to view how optimal item decisions (qᵢ*) change with β.",
                height=300,
            )
        dec_df = sw_res.decisions_df
        x_labels = [f"{float(c):.2f}" for c in dec_df.columns]
        y_labels = [_pretty_item_label(idx) for idx in dec_df.index]
        raw_vals = dec_df.to_numpy(dtype=float)
        z_matrix = [
            [None if pd.isna(v) else float(v) for v in row]
            for row in raw_vals
        ]
        hover_labels = [
            [
                "Infeasible"
                if pd.isna(v)
                else ("Stock (1)" if int(round(v)) == 1 else "Skip (0)")
                for v in row
            ]
            for row in raw_vals
        ]

        fig = go.Figure(
            go.Heatmap(
                z=z_matrix,
                x=x_labels,
                y=y_labels,
                customdata=hover_labels,
                zmin=0,
                zmax=1,
                colorscale=[
                    [0.0, "#e2e8f0"],
                    [0.5, "#e2e8f0"],
                    [0.5, COLOR_STOCKED],
                    [1.0, COLOR_STOCKED],
                ],
                xgap=2,
                ygap=2,
                colorbar={
                    "title": "Decision",
                    "tickvals": [0, 1],
                    "ticktext": ["Skip (0)", "Stock (1)"],
                    "len": 0.6,
                },
                hovertemplate=(
                    "<b>Item: %{y}</b><br>"
                    "Target β: %{x}<br>"
                    "Decision: %{customdata}<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            xaxis_title="Target β",
            yaxis_title="Item",
            yaxis={"autorange": "reversed"},
            xaxis={"type": "category"},
            margin={"l": 20, "r": 20, "t": 20, "b": 40},
            height=max(300, 26 * len(y_labels) + 100),
            template="plotly_white",
        )
        return fig

    @render.ui
    def sl_sweep_grid():
        sw_res: ServiceLevelSweepResult | None = sl_sweep_result()
        if sw_res is None or sw_res.summary_df.empty:
            return _render_sortable_table(
                pd.DataFrame(),
                {},
                max_height="320px",
                empty_message="Run a β sensitivity sweep to populate this table.",
            )
        display_df = _format_display_df(
            sw_res.summary_df.copy(), format_booleans=True, format_decisions=False
        )
        col_specs = {
            "Target β": {"is_numeric": True, "decimals": 2},
            "Feasible": {"is_badge": True},
            "Expected Cost": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Expected Underage": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Expected Overage": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Items Stocked": {"is_numeric": True, "decimals": 0},
            "Achieved Fill Rate": {"is_numeric": True, "decimals": 3},
            "Achieved Joint SL": {"is_numeric": True, "decimals": 3},
        }
        return _render_sortable_table(display_df, col_specs, max_height="320px")

    # Risk-Return (Mean-CVaR) Frontier sweep execution
    @reactive.effect
    @reactive.event(input.run_risk_sweep_btn)
    def _on_run_risk_sweep():
        try:
            opts = _current_options()
            alpha_val = float(input.risk_sweep_alpha())
            sw_res = run_risk_sweep(
                items_data(),
                effective_capacities(),
                cvar_alpha=alpha_val,
                num_points=int(input.risk_sweep_points()),
                options=opts,
            )
            risk_sweep_result.set(sw_res)
            risk_sweep_meta.set(
                {
                    "cvar_alpha": alpha_val,
                    "active_lambda": float(opts.risk_aversion),
                    "fingerprint": _scenario_fingerprint(),
                }
            )
            risk_sweep_error.set(None)
        except Exception as exc:
            risk_sweep_result.set(None)
            risk_sweep_meta.set({})
            risk_sweep_error.set(str(exc))

    @render.ui
    def risk_sweep_status():
        err = risk_sweep_error()
        if err:
            return ui.div(
                ui.tags.strong("Risk frontier error: "), err, class_="alert alert-danger py-2"
            )
        sw_res: RiskSweepResult | None = risk_sweep_result()
        if sw_res is None or sw_res.summary_df.empty:
            return ui.div(
                "Choose tail confidence (α) and click 'Run Risk Frontier' to trace the "
                "tradeoff between Expected Cost and bad-period CVaR.",
                class_="text-muted small mb-2",
            )
        df = sw_res.summary_df
        meta = risk_sweep_meta()
        feas = df.loc[df["feasible"]]
        feas_n = len(feas)
        opt_txt = "exact 2ⁿ" if sw_res.opt_method == "exact" else f"S={sw_res.opt_scenarios:,}"
        eval_txt = "exact 2ⁿ" if sw_res.eval_method == "exact" else "20,000 draws"
        stale_badge = (
            ui.span(
                "Inputs changed since this sweep ran — click Run to refresh",
                class_="stale-sweep-badge",
            )
            if meta.get("fingerprint") != _scenario_fingerprint()
            else None
        )
        knee = _find_frontier_knee(feas)
        knee_el = None
        if knee is not None:
            ratio = float(knee["ratio"])
            if math.isinf(ratio):
                knee_detail = (
                    f"cuts bad-period cost by {_fmt_currency(float(knee['cvar_reduction']))} "
                    "at no extra expected cost."
                )
            else:
                knee_detail = (
                    f"cuts bad-period cost by {_fmt_currency(float(knee['cvar_reduction']))} "
                    f"for +{_fmt_currency(float(knee['extra_expected']))} expected cost "
                    f"({_fmt_currency(ratio)} tail savings per $1)."
                )
            knee_el = ui.div(
                ui.tags.strong(
                    f"Best Tradeoff (Knee) at λ = {float(knee['risk_aversion']):.2f}: "
                ),
                knee_detail,
                class_="knee-callout",
            )
        return ui.div(
            ui.div(
                f"Completed Mean–CVaR frontier (α = {sw_res.cvar_alpha:.2f}) across {len(df)} λ points "
                f"({feas_n} feasible; {opt_txt} opt, {eval_txt} eval).",
                stale_badge,
                class_="text-muted small",
            ),
            knee_el,
            class_="mb-2",
        )

    @render_plotly
    def risk_frontier_chart():
        sw_res: RiskSweepResult | None = risk_sweep_result()
        if sw_res is None or sw_res.summary_df.empty:
            return _empty_figure(
                "Run the Risk Frontier to compare Expected Cost vs. worst-case CVaR.",
                height=390,
            )
        feas = sw_res.summary_df.loc[sw_res.summary_df["feasible"]].copy()
        if feas.empty:
            return _empty_figure(
                "No feasible plans found for the current capacity and β constraints.",
                height=390,
            )
        meta = risk_sweep_meta()
        alpha_pct = f"{100.0 * sw_res.cvar_alpha:.0f}%"
        active_lam = float(meta.get("active_lambda", 0.0))

        customdata = list(
            zip(
                feas["risk_aversion"].tolist(),
                feas["var_cost"].tolist(),
                feas["cost_std"].tolist(),
                feas["items_stocked"].tolist(),
                [
                    ", ".join(_pretty_item_label(p) for p in str(s).split(",") if p.strip()) or "None"
                    for s in feas["stocked_items"].tolist()
                ],
            )
        )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=feas["expected_cost"],
                y=feas["cvar_cost"],
                mode="lines+markers+text",
                name="Mean–CVaR Frontier",
                line={"color": COLOR_PRIMARY, "width": 2.8},
                marker={"size": 10, "color": COLOR_PRIMARY, "line": {"color": "#ffffff", "width": 1.5}},
                text=[f"λ={v:.2f}" for v in feas["risk_aversion"].tolist()],
                textposition="top center",
                textfont={"size": 10, "color": "#334155"},
                customdata=customdata,
                hovertemplate=(
                    "<b>λ = %{customdata[0]:.2f}</b><br>"
                    "Expected Cost: $%{x:,.2f}<br>"
                    f"CVaR ({alpha_pct}): $%{{y:,.2f}}<br>"
                    f"VaR ({alpha_pct}): $%{{customdata[1]:,.2f}}<br>"
                    "Std Dev: $%{customdata[2]:,.2f}<br>"
                    "Items Stocked: %{customdata[3]}<br>"
                    "Plan: %{customdata[4]}<extra></extra>"
                ),
            )
        )

        knee = _find_frontier_knee(feas)
        if knee is not None:
            fig.add_trace(
                go.Scatter(
                    x=[float(knee["expected_cost"])],
                    y=[float(knee["cvar_cost"])],
                    mode="markers",
                    name=f"Best Tradeoff (λ = {float(knee['risk_aversion']):.2f})",
                    marker={
                        "size": 16,
                        "color": COLOR_STOCKED,
                        "symbol": "star",
                        "line": {"color": "#ffffff", "width": 1.8},
                    },
                    hovertemplate=(
                        f"<b>Best Tradeoff (Knee, λ = {float(knee['risk_aversion']):.2f})</b><br>"
                        "Expected Cost: $%{x:,.2f}<br>"
                        f"CVaR ({alpha_pct}): $%{{y:,.2f}}<extra></extra>"
                    ),
                )
            )

        active_row = feas.loc[np.isclose(feas["risk_aversion"], active_lam, atol=1e-6)]
        if not active_row.empty:
            ar = active_row.iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=[float(ar["expected_cost"])],
                    y=[float(ar["cvar_cost"])],
                    mode="markers",
                    name=f"Active λ = {active_lam:.2f}",
                    marker={
                        "size": 15,
                        "color": COLOR_DANGER,
                        "symbol": "diamond",
                        "line": {"color": "#ffffff", "width": 2},
                    },
                    hovertemplate=(
                        f"<b>Active Plan (λ = {active_lam:.2f})</b><br>"
                        "Expected Cost: $%{x:,.2f}<br>"
                        f"CVaR ({alpha_pct}): $%{{y:,.2f}}<extra></extra>"
                    ),
                )
            )

        fig.update_layout(
            xaxis_title="Expected Total Cost ($)  —  Lower is cheaper on average",
            yaxis_title=f"CVaR ({alpha_pct}) ($)  —  Lower reduces worst-case tail",
            margin={"l": 20, "r": 20, "t": 34, "b": 46},
            height=400,
            template="plotly_white",
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "right",
                "x": 1,
            },
        )
        return fig

    @render_plotly
    def risk_decision_heatmap():
        sw_res: RiskSweepResult | None = risk_sweep_result()
        if sw_res is None or sw_res.decisions_df.empty:
            return _empty_figure(
                "Run the Risk Frontier to see which SKUs flip as risk aversion (λ) increases.",
                height=300,
            )
        dec_df = sw_res.decisions_df
        x_labels = [f"{float(c):.2f}" for c in dec_df.columns]
        y_labels = [_pretty_item_label(idx) for idx in dec_df.index]
        raw_vals = dec_df.to_numpy(dtype=float)
        z_matrix = [
            [None if pd.isna(v) else float(v) for v in row]
            for row in raw_vals
        ]
        hover_labels = [
            [
                "Infeasible"
                if pd.isna(v)
                else ("Stock (1)" if int(round(v)) == 1 else "Skip (0)")
                for v in row
            ]
            for row in raw_vals
        ]

        fig = go.Figure(
            go.Heatmap(
                z=z_matrix,
                x=x_labels,
                y=y_labels,
                customdata=hover_labels,
                zmin=0,
                zmax=1,
                colorscale=[
                    [0.0, "#e2e8f0"],
                    [0.5, "#e2e8f0"],
                    [0.5, COLOR_STOCKED],
                    [1.0, COLOR_STOCKED],
                ],
                xgap=2,
                ygap=2,
                colorbar={
                    "title": "Decision",
                    "tickvals": [0, 1],
                    "ticktext": ["Skip (0)", "Stock (1)"],
                    "len": 0.6,
                },
                hovertemplate=(
                    "<b>Item: %{y}</b><br>"
                    "Risk Aversion λ: %{x}<br>"
                    "Decision: %{customdata}<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            xaxis_title="Risk Aversion Weight (λ)",
            yaxis_title="Item",
            yaxis={"autorange": "reversed"},
            xaxis={"type": "category"},
            margin={"l": 20, "r": 20, "t": 20, "b": 40},
            height=max(300, 26 * len(y_labels) + 100),
            template="plotly_white",
        )
        return fig

    @render.ui
    def risk_sweep_grid():
        sw_res: RiskSweepResult | None = risk_sweep_result()
        if sw_res is None or sw_res.summary_df.empty:
            return _render_sortable_table(
                pd.DataFrame(),
                {},
                max_height="320px",
                empty_message="Run the Risk Frontier to populate this table.",
            )
        display_df = _format_display_df(
            sw_res.summary_df.copy(), format_booleans=True, format_decisions=False
        )
        col_specs = {
            "Risk Aversion (λ)": {"is_numeric": True, "decimals": 2},
            "Feasible": {"is_badge": True},
            "Expected Cost": {"is_numeric": True, "decimals": 2, "thousands": True},
            "CVaR ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
            "VaR ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Model CVaR ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Std Dev ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Weighted Objective ($)": {"is_numeric": True, "decimals": 2, "thousands": True},
            "Items Stocked": {"is_numeric": True, "decimals": 0},
        }
        return _render_sortable_table(display_df, col_specs, max_height="320px")

    # ------------------------------------------------------------------
    # CSV Downloads (canonical schemas for seamless re-upload)
    # ------------------------------------------------------------------
    @render.download(filename="sample_items.csv")
    def download_items_template():
        yield df_to_csv_bytes(default_items_df())

    @render.download(filename="sample_capacities.csv")
    def download_caps_template():
        yield df_to_csv_bytes(default_capacities_df())

    @render.download(filename="newsvendor_solution.csv")
    def download_solution():
        res, _ = live_solve_output()
        df = res.item_results if res is not None else pd.DataFrame()
        yield df_to_csv_bytes(df)

    @render.download(filename="capacity_sensitivity_sweep.csv")
    def download_sweep():
        yield df_to_csv_bytes(sweep_df())

    @render.download(filename="service_level_sensitivity_sweep.csv")
    def download_sl_sweep():
        sw_res: ServiceLevelSweepResult | None = sl_sweep_result()
        df = sw_res.summary_df if sw_res is not None else pd.DataFrame()
        yield df_to_csv_bytes(df)

    @render.download(filename="risk_frontier_sweep.csv")
    def download_risk_sweep():
        sw_res: RiskSweepResult | None = risk_sweep_result()
        df = sw_res.summary_df if sw_res is not None else pd.DataFrame()
        yield df_to_csv_bytes(df)

    @render.download(
        filename="executive_stocking_brief.pdf",
        media_type="application/pdf",
    )
    def download_exec_brief_pdf():
        res, _ = live_solve_output()
        base = pinned_baseline()
        base_res = base["result"] if base is not None else None
        yield build_executive_brief_pdf(
            res,
            base_res=base_res,
            options=_current_options(),
        )


app = App(app_ui, server)
