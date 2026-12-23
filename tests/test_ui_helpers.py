"""Tests for planner UI helpers, executive brief, frontier knee, and layout structure."""

from __future__ import annotations

import pytest

import app
from newsvendor import (
    SolveOptions,
    default_capacities_df,
    default_items_df,
    run_risk_sweep,
    solve_newsvendor,
)


def test_planner_solution_table_includes_tail_exposure_and_zero_underscores():
    items = default_items_df()
    caps = default_capacities_df()
    res = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.0, cvar_alpha=0.95))
    umap = app._resource_unit_map(res.capacity_results)
    tail_map = {
        str(d["item_id"]): float(d["tail_exposure_contrib"])
        for d in res.item_risk_drivers
    }

    for show_all in (False, True):
        df = app._format_planner_solution_df(
            res.item_results, umap, show_all=show_all, tail_exposure_map=tail_map
        )
        assert "Tail Exposure ($)" in df.columns
        assert all("_" not in str(c) for c in df.columns)
        sku09_row = df.loc[df["Item ID"] == "SKU-09"].iloc[0]
        assert float(sku09_row["Tail Exposure ($)"]) == pytest.approx(101.98, abs=0.05)


def test_cost_bridge_uses_cost_terminology_not_risk():
    items = default_items_df()
    caps = default_capacities_df()
    r0 = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.0))
    fig0 = app._build_cost_bridge_figure(r0)
    labels0 = list(fig0.data[0].x)
    assert "Do-Nothing Cost" in labels0
    assert "Do-Nothing Risk" not in labels0
    assert "Constraint Gap" in labels0

    r1 = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.70))
    fig1 = app._build_cost_bridge_figure(r1)
    labels1 = list(fig1.data[0].x)
    assert "Limits & Risk Gap" in labels1


def test_find_frontier_knee_and_executive_brief():
    items = default_items_df()
    caps = default_capacities_df()
    sw = run_risk_sweep(
        items,
        caps,
        cvar_alpha=0.95,
        num_points=6,
        options=SolveOptions(cvar_scenarios=500, cvar_seed=42),
    )
    feas = sw.summary_df.loc[sw.summary_df["feasible"]]
    knee = app._find_frontier_knee(feas)
    assert knee is not None
    assert float(knee["risk_aversion"]) == pytest.approx(0.4)
    assert float(knee["cvar_reduction"]) > 10.0
    assert float(knee["ratio"]) > 1.0

    # When no point improves evaluated CVaR, _find_frontier_knee returns None
    flat = feas.iloc[[0]].copy()
    assert app._find_frontier_knee(flat) is None

    r0 = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.0))
    r1 = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.70))
    brief = app._build_executive_brief_text(
        r1, base_res=r0, options=SolveOptions(risk_aversion=0.70)
    )
    assert "# Stocking Decision Executive Brief" in brief
    assert "Protective" in brief
    assert "vs. Pinned Baseline" in brief
    assert "Top Tail-Risk Exposure Drivers" in brief
    assert "typical budget" not in brief.lower()


def test_app_ui_contains_all_reorganized_tabs_and_controls():
    html = str(app.app_ui)
    for tab_label in (
        "Stocking Plan",
        "Bottlenecks &amp; Tradeoffs",
        "Demand Risk",
        "Sensitivity Sweeps",
        "Input Data",
    ):
        assert tab_label in html, f"Missing tab label: {tab_label}"

    for elem_id in (
        "solver_health_pill",
        "open_brief_modal_btn",
        "open_scenarios_modal_btn",
        "open_model_modal_btn",
        "modified_sliders_note",
        "sl_summary_label",
        "tradeoff_view_mode",
        "catalog_summary_strip",
        "commit_sliders_ui",
        "risk_narrative_ui",
        "risk_summary_tiles",
        "risk_drivers_ui",
        "risk_technical_details",
    ):
        assert f'id="{elem_id}"' in html, f"Missing element id: {elem_id}"

    assert all("_" not in v for v in app.COLUMN_LABELS.values())
