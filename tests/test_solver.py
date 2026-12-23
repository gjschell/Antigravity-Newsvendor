"""Unit tests for the Pyomo + HiGHS multi-capacity binary newsvendor solver."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from newsvendor import (
    SolveOptions,
    ValidationError,
    default_capacities_df,
    default_items_df,
    run_capacity_sweep,
    run_service_level_sweep,
    solve_newsvendor,
    validate_inputs,
)


def test_unconstrained_matches_analytic_optimum():
    """With non-binding capacities, MILP must match analytic q_i* = 1{v_i > 0}."""
    items = default_items_df()
    caps = pd.DataFrame(
        [
            {"resource": "weight_kg", "limit": 10_000.0, "unit": "kg"},
            {"resource": "volume_l", "limit": 10_000.0, "unit": "L"},
            {"resource": "budget_usd", "limit": 10_000.0, "unit": "USD"},
        ]
    )

    result = solve_newsvendor(items, caps)

    assert result.status == "optimal"
    assert result.total_expected_cost is not None
    assert result.bottleneck_cost is not None
    assert math.isclose(result.total_expected_cost, result.unconstrained_expected_cost, abs_tol=1e-6)
    assert math.isclose(result.bottleneck_cost, 0.0, abs_tol=1e-6)
    assert (
        result.item_results["optimal_q"].to_numpy()
        == result.item_results["unconstrained_q"].to_numpy()
    ).all()


def test_single_capacity_knapsack_exact():
    """Verify exact 0-1 MILP optimum beats greedy value/weight heuristic."""
    # Greedy by v_i / w_i picks A (savings=60, cost=90).
    # Exact 0-1 optimum picks B + C (savings=90, cost=60).
    items = pd.DataFrame(
        [
            {"item_id": "A", "prob": 1.0, "underage_cost": 60.0, "overage_cost": 0.0, "weight": 6.0},
            {"item_id": "B", "prob": 1.0, "underage_cost": 45.0, "overage_cost": 0.0, "weight": 5.0},
            {"item_id": "C", "prob": 1.0, "underage_cost": 45.0, "overage_cost": 0.0, "weight": 5.0},
        ]
    )
    caps = pd.DataFrame([{"resource": "weight", "limit": 10.0, "unit": "kg"}])

    result = solve_newsvendor(items, caps)

    assert result.status == "optimal"
    assert result.total_expected_cost is not None
    assert math.isclose(result.total_expected_cost, 60.0, abs_tol=1e-6)
    q_by_id = dict(zip(result.item_results["item_id"], result.item_results["optimal_q"]))
    assert q_by_id == {"A": 0, "B": 1, "C": 1}


def test_multiple_capacity_constraints_binding():
    """All capacity constraints must be respected and bottleneck cost >= 0."""
    items = default_items_df()
    caps = default_capacities_df()

    result = solve_newsvendor(items, caps)

    assert result.status == "optimal"
    assert result.total_expected_cost is not None
    assert result.bottleneck_cost is not None
    assert result.bottleneck_cost >= -1e-6
    assert (result.capacity_results["slack"] >= -1e-6).all()
    # Default dataset is tuned so capacity actually restricts the unconstrained plan
    assert result.bottleneck_cost > 1.0


def test_zero_cost_and_zero_capacity_edge_cases():
    """Zero costs and zero capacity limits should not trigger division-by-zero errors."""
    items = pd.DataFrame(
        [
            {"item_id": "Z1", "prob": 0.5, "underage_cost": 0.0, "overage_cost": 0.0, "cap": 5.0},
            {"item_id": "Z2", "prob": 0.8, "underage_cost": 100.0, "overage_cost": 20.0, "cap": 3.0},
        ]
    )
    caps = pd.DataFrame([{"resource": "cap", "limit": 0.0, "unit": "u"}])

    result = solve_newsvendor(items, caps)

    assert result.status == "optimal"
    assert result.items_stocked == 0
    assert math.isclose(result.capacity_results["utilization_pct"].iloc[0], 0.0, abs_tol=1e-9)
    assert math.isclose(result.item_results["critical_fractile"].iloc[0], 0.0, abs_tol=1e-9)
    assert math.isclose(result.total_expected_cost, 80.0, abs_tol=1e-6)


def test_optional_fill_rate_and_joint_service_level():
    """Optional linear service-level constraints handle p_i=1 and infeasibility cleanly."""
    items = pd.DataFrame(
        [
            {"item_id": "A", "prob": 1.0, "underage_cost": 10.0, "overage_cost": 10.0, "w": 2.0},
            {"item_id": "B", "prob": 0.5, "underage_cost": 10.0, "overage_cost": 10.0, "w": 3.0},
            {"item_id": "C", "prob": 0.2, "underage_cost": 10.0, "overage_cost": 10.0, "w": 3.0},
        ]
    )
    caps = pd.DataFrame([{"resource": "w", "limit": 10.0, "unit": "u"}])

    # Independent joint service level >= 0.75 forces A (p=1) and B (leaving only C unstocked: SL=0.80)
    res_joint = solve_newsvendor(
        items, caps, SolveOptions(min_joint_service_level=0.75)
    )
    assert res_joint.status == "optimal"
    q_joint = dict(zip(res_joint.item_results["item_id"], res_joint.item_results["optimal_q"]))
    assert q_joint == {"A": 1, "B": 1, "C": 0}
    assert res_joint.achieved_joint_service_level is not None
    assert math.isclose(res_joint.achieved_joint_service_level, 0.80, abs_tol=1e-6)

    # Aggregate fill rate >= 0.85 requires >= 1.445 of 1.7 expected demand -> A and B
    res_fill = solve_newsvendor(items, caps, SolveOptions(min_fill_rate=0.85))
    assert res_fill.status == "optimal"
    assert res_fill.achieved_fill_rate is not None
    assert res_fill.achieved_fill_rate >= 0.85 - 1e-6
    q_fill = dict(zip(res_fill.item_results["item_id"], res_fill.item_results["optimal_q"]))
    assert q_fill == {"A": 1, "B": 1, "C": 0}

    # Conflicting capacity limit makes joint SL infeasible
    tight_caps = pd.DataFrame([{"resource": "w", "limit": 1.0, "unit": "u"}])
    res_infeas = solve_newsvendor(
        items, tight_caps, SolveOptions(min_joint_service_level=0.75)
    )
    assert res_infeas.status == "infeasible"
    assert res_infeas.total_expected_cost is None


def test_zero_beta_always_feasible():
    """beta = 0.0 must be non-binding and feasible even with zero capacity and p_i = 1.0."""
    items = pd.DataFrame(
        [
            {"item_id": "A", "prob": 1.0, "underage_cost": 50.0, "overage_cost": 10.0, "w": 5.0},
            {"item_id": "B", "prob": 0.4, "underage_cost": 30.0, "overage_cost": 20.0, "w": 3.0},
        ]
    )
    zero_caps = pd.DataFrame([{"resource": "w", "limit": 0.0, "unit": "u"}])

    res = solve_newsvendor(
        items,
        zero_caps,
        SolveOptions(min_fill_rate=0.0, min_joint_service_level=0.0),
    )
    assert res.status == "optimal"
    assert res.items_stocked == 0
    assert math.isclose(res.total_expected_cost, 62.0, abs_tol=1e-6)


def test_validation_errors():
    """Invalid probabilities, negative costs, duplicate IDs, and missing columns fail clearly."""
    base_items = pd.DataFrame(
        [
            {"item_id": "X1", "prob": 0.5, "underage_cost": 10.0, "overage_cost": 5.0, "w": 2.0},
            {"item_id": "X2", "prob": 0.6, "underage_cost": 12.0, "overage_cost": 4.0, "w": 3.0},
        ]
    )
    base_caps = pd.DataFrame([{"resource": "w", "limit": 4.0, "unit": "u"}])

    # Probability > 1
    bad_prob_hi = base_items.copy()
    bad_prob_hi.loc[0, "prob"] = 1.2
    with pytest.raises(ValidationError, match="prob"):
        validate_inputs(bad_prob_hi, base_caps)

    # Probability < 0
    bad_prob_lo = base_items.copy()
    bad_prob_lo.loc[1, "prob"] = -0.1
    with pytest.raises(ValidationError, match="prob"):
        validate_inputs(bad_prob_lo, base_caps)

    # Negative cost
    bad_cost = base_items.copy()
    bad_cost.loc[0, "underage_cost"] = -5.0
    with pytest.raises(ValidationError, match="underage_cost"):
        validate_inputs(bad_cost, base_caps)

    # Duplicate item_id
    dup_items = base_items.copy()
    dup_items.loc[1, "item_id"] = "X1"
    with pytest.raises(ValidationError, match="Duplicate item_id"):
        validate_inputs(dup_items, base_caps)

    # Missing resource usage column
    bad_caps = pd.DataFrame(
        [
            {"resource": "w", "limit": 4.0, "unit": "u"},
            {"resource": "missing_col", "limit": 10.0, "unit": "u"},
        ]
    )
    with pytest.raises(ValidationError, match="missing_col"):
        validate_inputs(base_items, bad_caps)


def test_capacity_sweep_monotonic_cost():
    """Optimal expected cost must be monotonically non-increasing as capacity rises."""
    items = default_items_df()
    caps = default_capacities_df()

    sweep = run_capacity_sweep(
        items, caps, resource="budget_usd", max_multiplier=1.6, num_points=12
    )

    assert not sweep.empty
    assert sweep["feasible"].all()
    assert np.all(np.diff(sweep["capacity_limit"].to_numpy()) >= 0.0)
    costs = sweep["expected_cost"].to_numpy()
    assert np.all(np.diff(costs) <= 1e-6)


def test_service_level_sweep_fill_rate():
    """Fill-rate sweep costs must be non-decreasing and meet target beta when feasible."""
    items = default_items_df()
    caps = default_capacities_df()

    sw = run_service_level_sweep(
        items,
        caps,
        constraint_type="fill_rate",
        beta_min=0.20,
        beta_max=1.00,
        num_points=10,
    )

    df = sw.summary_df
    assert sw.constraint_type == "fill_rate"
    assert not df.empty
    assert sw.decisions_df.shape == (len(items), len(df))

    feas = df.loc[df["feasible"]]
    assert len(feas) >= 1
    assert (feas["achieved_fill_rate"] >= feas["beta_target"] - 1e-6).all()
    assert np.all(np.diff(feas["expected_cost"].to_numpy()) >= -1e-6)

    # Once infeasible occurs, no higher beta can become feasible again
    feas_flags = df["feasible"].to_numpy(dtype=bool)
    if not feas_flags.all():
        first_false = int(np.argmax(~feas_flags))
        assert not feas_flags[first_false:].any()


def test_service_level_sweep_joint_service_level():
    """Joint SL sweep costs must be non-decreasing and become infeasible at high beta."""
    items = default_items_df()
    caps = default_capacities_df()

    sw = run_service_level_sweep(
        items,
        caps,
        constraint_type="joint_service_level",
        beta_min=0.01,
        beta_max=0.95,
        num_points=10,
    )

    df = sw.summary_df
    assert sw.constraint_type == "joint_service_level"
    assert not df.empty
    assert sw.decisions_df.shape == (len(items), len(df))

    feas = df.loc[df["feasible"]]
    assert len(feas) >= 1
    assert (feas["achieved_joint_service_level"] >= feas["beta_target"] - 1e-6).all()
    assert np.all(np.diff(feas["expected_cost"].to_numpy()) >= -1e-6)
    # Under default tight capacity limits, high joint service level must be infeasible
    assert not df["feasible"].all()


def test_bottleneck_diagnostics_and_item_status():
    """Verify item status classification, blocking constraints, and exact relaxation savings."""
    items = default_items_df()
    caps = default_capacities_df()

    res = solve_newsvendor(items, caps)
    assert res.status == "optimal"

    # Item decision status coverage
    statuses = set(res.item_results["decision_status"].tolist())
    assert {"Stocked", "Capacity-Blocked", "Unprofitable"}.issubset(statuses)

    valid_resources = set(caps["resource"].tolist())
    for _, row in res.item_results.iterrows():
        if row["decision_status"] == "Capacity-Blocked":
            blockers = [b.strip() for b in str(row["blocking_constraints"]).split(",") if b.strip()]
            assert len(blockers) >= 1
            assert set(blockers).issubset(valid_resources)
        else:
            assert str(row["blocking_constraints"]) == ""

    # Bottleneck diagnostics
    cap_df = res.capacity_results
    assert {
        "relax_cost_savings",
        "is_bottleneck",
        "blocked_item_count",
        "bottleneck_status",
    }.issubset(cap_df.columns)
    assert bool(cap_df["is_bottleneck"].any())

    counts = dict(zip(cap_df["resource"], cap_df["blocked_item_count"]))
    statuses_by_res = dict(zip(cap_df["resource"], cap_df["bottleneck_status"]))
    assert counts["budget_usd"] == 4
    assert counts["weight_kg"] == 3
    assert counts["volume_l"] == 3
    assert statuses_by_res["budget_usd"] == "Active Bottleneck"
    assert statuses_by_res["weight_kg"] == "Co-Limiting"
    assert statuses_by_res["volume_l"] == "Co-Limiting"

    primary = cap_df.loc[cap_df["bottleneck_status"] == "Active Bottleneck"]
    for _, prow in primary.iterrows():
        rname = str(prow["resource"])
        reported_savings = float(prow["relax_cost_savings"])
        assert reported_savings > 1e-6

        # Cross-check reported savings against an independent relaxed solve
        relaxed_caps = caps.copy()
        relaxed_caps.loc[relaxed_caps["resource"] == rname, "limit"] = float(items[rname].sum()) + 1.0
        relaxed_res = solve_newsvendor(
            items, relaxed_caps, SolveOptions(compute_bottleneck_diagnostics=False)
        )
        assert relaxed_res.status == "optimal"
        assert res.total_expected_cost is not None and relaxed_res.total_expected_cost is not None
        actual_savings = res.total_expected_cost - relaxed_res.total_expected_cost
        assert math.isclose(reported_savings, actual_savings, abs_tol=1e-5)


def test_roi_and_cost_bridge_diagnostics():
    """Verify do-nothing baseline cost, Cost Bridge balance, and exact minimum ROI move."""
    items = default_items_df()
    caps = default_capacities_df()

    res = solve_newsvendor(items, caps)
    assert res.status == "optimal"
    assert res.total_expected_cost is not None

    # Cost bridge identity: do_nothing - sum(stocked net_savings) == optimal cost
    assert math.isclose(res.baseline_do_nothing_cost, 1133.90, abs_tol=1e-6)
    stocked_savings = float(
        res.item_results.loc[res.item_results["optimal_q"] == 1, "net_savings"].sum()
    )
    assert math.isclose(
        res.baseline_do_nothing_cost - stocked_savings,
        res.total_expected_cost,
        abs_tol=1e-6,
    )

    # Exact minimum budget relaxation move on the default dataset
    budget_row = res.capacity_results.loc[
        res.capacity_results["resource"] == "budget_usd"
    ].iloc[0]
    assert math.isclose(float(budget_row["relax_cost_savings"]), 55.0, abs_tol=1e-5)
    assert math.isclose(float(budget_row["relax_extra_capacity"]), 25.0, abs_tol=1e-5)
    assert math.isclose(float(budget_row["relax_roi_per_unit"]), 2.2, abs_tol=1e-5)
    assert str(budget_row["relax_added_items"]) == "SKU-08"
    assert str(budget_row["relax_removed_items"]) == "SKU-05"
