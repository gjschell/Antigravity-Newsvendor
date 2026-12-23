"""Tests for modular scenario generation, discrete VaR/CVaR, Mean-CVaR MILP, and Risk Sweep."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from newsvendor import (
    DemandScenarios,
    ScenarioSnapshot,
    SolveOptions,
    ValidationError,
    collect_data_warnings,
    compute_component_cvar,
    compute_risk_metrics,
    compute_scenario_losses,
    default_capacities_df,
    default_items_df,
    deserialize_scenario,
    generate_demand_scenarios,
    run_risk_sweep,
    serialize_scenario,
    solve_newsvendor,
    utc_now_iso,
    verify_solution,
)


def test_exact_discrete_var_and_cvar_hand_verified():
    # Outcomes: 0 (p=0.50), 100 (p=0.40), 500 (p=0.10)
    losses = np.array([500.0, 0.0, 100.0])
    weights = np.array([0.10, 0.50, 0.40])

    # alpha=0.80 -> worst 20% = half of 100 (0.10) + all of 500 (0.10) -> CVaR = 300
    m80 = compute_risk_metrics(losses, weights, alpha=0.80)
    assert m80["mean_cost"] == pytest.approx(90.0)
    assert m80["var_cost"] == pytest.approx(100.0)
    assert m80["cvar_cost"] == pytest.approx(300.0)
    assert m80["min_cost"] == pytest.approx(0.0)
    assert m80["max_cost"] == pytest.approx(500.0)

    # alpha=0.95 -> worst 5% is strictly inside 500 -> VaR = 500, CVaR = 500
    m95 = compute_risk_metrics(losses, weights, alpha=0.95)
    assert m95["var_cost"] == pytest.approx(500.0)
    assert m95["cvar_cost"] == pytest.approx(500.0)


def test_randomized_bruteforce_mean_cvar_oracle():
    rng = np.random.default_rng(20261222)
    lambdas = [0.0, 0.3, 0.7, 1.0]
    alphas = [0.80, 0.90, 0.95]

    for trial in range(20):
        n = int(rng.integers(4, 8))
        probs = np.round(rng.uniform(0.05, 0.95, size=n), 2)
        cu = np.round(rng.uniform(20.0, 300.0, size=n), 1)
        co = np.round(rng.uniform(10.0, 150.0, size=n), 1)
        w1 = np.round(rng.uniform(1.0, 10.0, size=n), 1)
        w2 = np.round(rng.uniform(1.0, 10.0, size=n), 1)
        cap1 = float(np.round(rng.uniform(0.35, 0.85) * w1.sum(), 1))
        cap2 = float(np.round(rng.uniform(0.35, 0.85) * w2.sum(), 1))

        items = pd.DataFrame(
            {
                "item_id": [f"SKU-{i+1:02d}" for i in range(n)],
                "prob": probs,
                "underage_cost": cu,
                "overage_cost": co,
                "weight": w1,
                "volume": w2,
            }
        )
        caps = pd.DataFrame(
            [
                {"resource": "weight", "limit": cap1, "unit": "kg"},
                {"resource": "volume", "limit": cap2, "unit": "L"},
            ]
        )

        lam = lambdas[trial % len(lambdas)]
        alpha = alphas[trial % len(alphas)]
        opts = SolveOptions(risk_aversion=lam, cvar_alpha=alpha)
        res = solve_newsvendor(items, caps, opts)

        assert res.status == "optimal"
        assert res.verification_passed, res.verification_issues
        assert res.risk_eval_method == "exact"

        # Independent brute-force over all 2^n feasible plans and exact 2^n demand states
        scenarios = generate_demand_scenarios(probs, exact_max_items=n)
        assert scenarios.method == "exact"
        best_obj = float("inf")
        for mask in range(1 << n):
            q = np.array([(mask >> i) & 1 for i in range(n)], dtype=float)
            if float(np.dot(w1, q)) > cap1 + 1e-9 or float(np.dot(w2, q)) > cap2 + 1e-9:
                continue
            exp_cost = float(np.sum(cu * probs * (1.0 - q) + co * (1.0 - probs) * q))
            losses = compute_scenario_losses(scenarios, cu, co, q)
            metrics = compute_risk_metrics(losses, scenarios.weights, alpha=alpha)
            obj = (1.0 - lam) * exp_cost + lam * metrics["cvar_cost"]
            if obj < best_obj:
                best_obj = obj

        assert res.composite_objective is not None
        assert res.composite_objective == pytest.approx(best_obj, rel=1e-5, abs=1e-4)


def test_risk_sweep_frontier_monotonicity():
    items = default_items_df()
    caps = default_capacities_df()
    opts = SolveOptions(cvar_scenarios=300, cvar_seed=42)

    sw = run_risk_sweep(items, caps, cvar_alpha=0.95, num_points=6, options=opts)
    assert len(sw.summary_df) == 6
    assert sw.summary_df["feasible"].all()
    assert sw.decisions_df.shape == (len(items), 6)

    exp_costs = sw.summary_df["expected_cost"].to_numpy(dtype=float)
    opt_cvars = sw.summary_df["opt_cvar_cost"].to_numpy(dtype=float)
    # Increasing lambda can never lower optimal expected cost or raise optimal CVaR
    assert np.all(np.diff(exp_costs) >= -1e-3)
    assert np.all(np.diff(opt_cvars) <= 1e-3)


def test_verify_solution_catches_cvar_corruption():
    items = default_items_df().head(6).copy()
    caps = default_capacities_df()
    opts = SolveOptions(risk_aversion=0.5, cvar_alpha=0.90)
    res = solve_newsvendor(items, caps, opts)
    assert res.verification_passed
    scenarios = generate_demand_scenarios(items["prob"].to_numpy(dtype=float))

    bad_cvar = res.opt_cvar_cost
    res.opt_cvar_cost = (bad_cvar or 0.0) + 25.0
    issues = verify_solution(items, caps, opts, res, opt_scenarios=scenarios)
    assert any("CVaR mismatch" in i for i in issues)

    res.opt_cvar_cost = bad_cvar
    orig_var = res.var_cost
    res.var_cost = (res.cvar_cost or 0.0) + 50.0
    issues = verify_solution(items, caps, opts, res, opt_scenarios=scenarios)
    assert any("CVaR" in i and "VaR" in i for i in issues)
    res.var_cost = orig_var


def test_risk_options_validation_and_tail_warning():
    items = default_items_df()
    caps = default_capacities_df()

    with pytest.raises(ValidationError):
        solve_newsvendor(items, caps, SolveOptions(risk_aversion=-0.1))
    with pytest.raises(ValidationError):
        solve_newsvendor(items, caps, SolveOptions(risk_aversion=1.2))
    with pytest.raises(ValidationError):
        solve_newsvendor(items, caps, SolveOptions(cvar_alpha=0.0))
    with pytest.raises(ValidationError):
        solve_newsvendor(items, caps, SolveOptions(cvar_alpha=1.0))
    with pytest.raises(ValidationError):
        solve_newsvendor(items, caps, SolveOptions(cvar_scenarios=10))
    with pytest.raises(ValidationError):
        solve_newsvendor(items, caps, SolveOptions(cvar_seed=-1))

    # 12 items (> 9), S=200, alpha=0.95 -> only ~10 tail scenarios -> triggers notice
    warnings = collect_data_warnings(
        items, caps, SolveOptions(risk_aversion=0.5, cvar_alpha=0.95, cvar_scenarios=200)
    )
    assert any("tail" in w.lower() for w in warnings)


def test_scenario_persistence_with_risk_and_legacy_compat():
    items = default_items_df()
    caps = default_capacities_df()
    what_if = dict(zip(caps["resource"], caps["limit"]))
    snap = ScenarioSnapshot(
        name="Risk Aware Plan",
        notes="Testing CVaR round-trip",
        saved_at=utc_now_iso(),
        items_df=items,
        capacities_df=caps,
        what_if_limits=what_if,
        risk_aversion=0.45,
        cvar_alpha=0.92,
        cvar_scenarios=600,
        cvar_seed=99,
    )
    payload = serialize_scenario(snap)
    assert payload["risk_settings"]["risk_aversion"] == pytest.approx(0.45)

    loaded = deserialize_scenario(payload)
    assert loaded.risk_aversion == pytest.approx(0.45)
    assert loaded.cvar_alpha == pytest.approx(0.92)
    assert loaded.cvar_scenarios == 600
    assert loaded.cvar_seed == 99

    # Legacy v1.0 payload missing risk_settings still loads cleanly with defaults
    legacy = dict(payload)
    legacy.pop("risk_settings", None)
    loaded_legacy = deserialize_scenario(legacy)
    assert loaded_legacy.risk_aversion == pytest.approx(0.0)
    assert loaded_legacy.cvar_alpha == pytest.approx(0.95)
    assert loaded_legacy.cvar_scenarios == 500
    assert loaded_legacy.cvar_seed == 42


def test_component_cvar_additive_and_worst_case_prob():
    # 1. Default 12-item dataset (constrained) and max-capacity (unconstrained)
    items = default_items_df()
    caps = default_capacities_df()
    res_con = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.0, cvar_alpha=0.95))
    assert res_con.verification_passed
    assert len(res_con.item_risk_drivers) == len(items)
    cvar_sum_con = sum(float(d["tail_cost_contrib"]) for d in res_con.item_risk_drivers)
    assert cvar_sum_con == pytest.approx(float(res_con.cvar_cost), rel=1e-6, abs=1e-5)
    exp_sum_con = sum(float(d["tail_exposure_contrib"]) for d in res_con.item_risk_drivers)
    expected_exposure = float(res_con.cvar_cost) - float(res_con.total_expected_cost)
    assert exp_sum_con == pytest.approx(expected_exposure, rel=1e-6, abs=1e-5)
    top_exp = max(res_con.item_risk_drivers, key=lambda d: float(d["tail_exposure_contrib"]))
    assert top_exp["item_id"] == "SKU-09"
    assert float(top_exp["tail_exposure_contrib"]) == pytest.approx(101.98, abs=0.05)

    # Max capacity (unconstrained): worst case = $610.00, prob = prod(1-p_1..10)*p_11*p_12
    caps_max = caps.copy()
    caps_max["limit"] = [float(items[r].sum()) for r in caps_max["resource"]]
    res_unc = solve_newsvendor(items, caps_max, SolveOptions(risk_aversion=0.0, cvar_alpha=0.99))
    assert res_unc.verification_passed
    assert res_unc.max_realized_cost == pytest.approx(610.0)
    probs = items["prob"].to_numpy(dtype=float)
    expected_worst_prob = float(np.prod(1.0 - probs[:10]) * probs[10] * probs[11])
    assert res_unc.max_cost_prob == pytest.approx(expected_worst_prob, rel=1e-6)
    cvar_sum_unc = sum(float(d["tail_cost_contrib"]) for d in res_unc.item_risk_drivers)
    assert cvar_sum_unc == pytest.approx(float(res_unc.cvar_cost), rel=1e-6, abs=1e-5)

    # 2. Exact tie-invariance at the VaR boundary (s1 and s2 both total=100, alpha=0.80)
    # q=(1,0) -> L0 = 100*(1-D0), L1 = 100*D1; tail_w = [0, 0.25, 0.25, 0.50]
    scen_tied = DemandScenarios(
        demand_matrix=np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        weights=np.array([0.50, 0.20, 0.20, 0.10]),
        method="exact",
        seed=None,
    )
    drivers_tied = compute_component_cvar(
        scen_tied,
        ["A", "B"],
        cu=np.array([0.0, 100.0]),
        co=np.array([100.0, 0.0]),
        q=np.array([1, 0]),
        alpha=0.80,
    )
    contrib_map = {d["item_id"]: float(d["tail_cost_contrib"]) for d in drivers_tied}
    assert contrib_map["A"] == pytest.approx(75.0)
    assert contrib_map["B"] == pytest.approx(75.0)
    assert contrib_map["A"] + contrib_map["B"] == pytest.approx(150.0)

    # 3. verify_solution catches corrupted item_risk_drivers
    res_con.item_risk_drivers[0] = dict(
        res_con.item_risk_drivers[0],
        tail_cost_contrib=float(res_con.item_risk_drivers[0]["tail_cost_contrib"]) + 10.0,
    )
    issues = verify_solution(items, caps, SolveOptions(risk_aversion=0.0, cvar_alpha=0.95), res_con)
    assert any("Component CVaR mismatch" in i for i in issues)
