"""Brute-force oracle, output auditor, and adversarial validation tests.

Note: These tests run ONLY during ``pytest`` (0 ms runtime overhead in the live Shiny app).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from newsvendor import (
    RESERVED_RESOURCE_NAMES,
    SolveOptions,
    ValidationError,
    collect_data_warnings,
    default_capacities_df,
    default_items_df,
    load_capacities_csv,
    load_items_csv,
    solve_newsvendor,
    validate_inputs,
    verify_solution,
)


def _bruteforce_solve(
    items_df: pd.DataFrame,
    capacities_df: pd.DataFrame,
    options: SolveOptions,
) -> float | None:
    """Enumerate all 2^n binary stocking plans and return minimum feasible cost (or None)."""
    n = len(items_df)
    prob = items_df["prob"].to_numpy(dtype=float)
    cu = items_df["underage_cost"].to_numpy(dtype=float)
    co = items_df["overage_cost"].to_numpy(dtype=float)
    resources = capacities_df["resource"].astype(str).tolist()
    limits = capacities_df["limit"].to_numpy(dtype=float)
    W = np.column_stack([items_df[r].to_numpy(dtype=float) for r in resources])
    total_demand = float(np.sum(prob))

    best_cost: float | None = None
    for bits in itertools.product((0, 1), repeat=n):
        q = np.array(bits, dtype=float)
        # Check capacities
        if np.any(q @ W > limits + 1e-9):
            continue
        # Check Type-2 fill rate
        if options.min_fill_rate is not None and options.min_fill_rate > 0.0 and total_demand > 0.0:
            if float(np.sum(prob * q) / total_demand) + 1e-9 < options.min_fill_rate:
                continue
        # Check Type-1 independent joint SL
        if options.min_joint_service_level is not None and options.min_joint_service_level > 0.0:
            unstocked = q < 0.5
            joint_sl = float(np.prod(1.0 - prob[unstocked])) if np.any(unstocked) else 1.0
            if joint_sl + 1e-9 < options.min_joint_service_level:
                continue
        cost = float(np.sum(cu * prob * (1.0 - q) + co * (1.0 - prob) * q))
        if best_cost is None or cost < best_cost:
            best_cost = cost
    return best_cost


def test_randomized_bruteforce_oracle():
    """Compare Pyomo + HiGHS against exact 2^n enumeration across 40 seeded instances."""
    rng = np.random.default_rng(20261222)
    for trial in range(40):
        n = int(rng.integers(6, 10))
        m = int(rng.integers(2, 5))
        resources = [f"res{k}" for k in range(m)]

        probs = rng.uniform(0.05, 0.95, size=n).round(2)
        # Inject edge probabilities 0.0 and 1.0 occasionally
        if trial % 4 == 0:
            probs[0] = 0.0
        if trial % 5 == 0:
            probs[-1] = 1.0

        cu = rng.uniform(10.0, 300.0, size=n).round(2)
        co = rng.uniform(5.0, 150.0, size=n).round(2)

        item_rows: list[dict[str, object]] = []
        for i in range(n):
            row: dict[str, object] = {
                "item_id": f"I{i}",
                "prob": float(probs[i]),
                "underage_cost": float(cu[i]),
                "overage_cost": float(co[i]),
            }
            for r in resources:
                row[r] = round(float(rng.uniform(0.0, 15.0)), 2)
            item_rows.append(row)
        items_df = pd.DataFrame(item_rows)

        cap_rows = [
            {
                "resource": r,
                "limit": round(float(items_df[r].sum() * rng.uniform(0.25, 0.90)), 2),
                "unit": "u",
            }
            for r in resources
        ]
        caps_df = pd.DataFrame(cap_rows)

        beta_fill = float(rng.choice([0.0, 0.0, 0.35, 0.65, 0.90]))
        beta_joint = float(rng.choice([0.0, 0.0, 0.05, 0.20, 0.50]))
        opts = SolveOptions(
            min_fill_rate=beta_fill if beta_fill > 0 else None,
            min_joint_service_level=beta_joint if beta_joint > 0 else None,
            compute_bottleneck_diagnostics=False,
        )

        exact_cost = _bruteforce_solve(items_df, caps_df, opts)
        res = solve_newsvendor(items_df, caps_df, opts)

        assert res.verification_passed is True, (
            f"Trial {trial} failed verification: {res.verification_issues}"
        )
        if exact_cost is None:
            assert res.status == "infeasible", f"Trial {trial} expected infeasible, got {res.status}"
        else:
            assert res.status == "optimal", f"Trial {trial} expected optimal, got {res.status}"
            assert res.total_expected_cost is not None
            assert math.isclose(res.total_expected_cost, exact_cost, abs_tol=1e-4), (
                f"Trial {trial} mismatch: solver={res.total_expected_cost} vs exact={exact_cost}"
            )


def test_verify_solution_catches_corrupted_outputs():
    """Confirm the pure-NumPy auditor catches every category of corrupted output."""
    items = default_items_df()
    caps = default_capacities_df()
    opts = SolveOptions(min_fill_rate=0.50, min_joint_service_level=0.01)
    good = solve_newsvendor(items, caps, opts)
    assert good.verification_passed is True
    assert verify_solution(items, caps, opts, good) == []

    # 1. Fractional raw decision variable
    raw_frac = good.item_results["optimal_q"].astype(float).tolist()
    raw_frac[0] = 0.5
    issues = verify_solution(items, caps, opts, good, raw_q_values=raw_frac)
    assert any("Integrality" in s for s in issues)

    # 2. Capacity violation
    tight_caps = caps.copy()
    tight_caps.loc[tight_caps["resource"] == "budget_usd", "limit"] = 10.0
    issues = verify_solution(items, tight_caps, opts, good)
    assert any("Capacity violation" in s for s in issues)

    # 3. Fill-rate violation
    hard_fill = SolveOptions(min_fill_rate=0.99)
    issues = verify_solution(items, caps, hard_fill, good)
    assert any("Fill-rate violation" in s for s in issues)

    # 4. Joint SL violation
    hard_joint = SolveOptions(min_joint_service_level=0.99)
    issues = verify_solution(items, caps, hard_joint, good)
    assert any("Joint service-level violation" in s for s in issues)

    # 5. Tampered objective & bound violation
    bad_obj = solve_newsvendor(items, caps)
    bad_obj.total_expected_cost = 1.0
    issues = verify_solution(items, caps, SolveOptions(), bad_obj)
    assert any("Objective mismatch" in s for s in issues)

    bad_bound = solve_newsvendor(items, caps)
    bad_bound.unconstrained_expected_cost = 99999.0
    issues = verify_solution(items, caps, SolveOptions(), bad_bound)
    assert any("Bound violation" in s for s in issues)


def test_reserved_names_and_commas_rejected():
    """Reserved column names and commas in identifiers must raise ValidationError."""
    items = default_items_df()

    for bad_name in ("prob", "item_id", "expected_cost", "net_savings", "optimal_q"):
        assert bad_name in RESERVED_RESOURCE_NAMES
        it = items.copy()
        if bad_name not in it.columns:
            it[bad_name] = 1.0
        bad_caps = pd.DataFrame([{"resource": bad_name, "limit": 5.0, "unit": ""}])
        with pytest.raises(ValidationError, match="reserved"):
            validate_inputs(it, bad_caps)

    # Comma in resource name
    it_comma = items.copy()
    it_comma["Weight, kg"] = 1.0
    bad_caps_comma = pd.DataFrame([{"resource": "Weight, kg", "limit": 5.0, "unit": "kg"}])
    with pytest.raises(ValidationError, match="commas"):
        validate_inputs(it_comma, bad_caps_comma)

    # Comma in item_id
    it_id_comma = items.copy()
    it_id_comma.loc[0, "item_id"] = "SKU,01"
    with pytest.raises(ValidationError, match="commas"):
        validate_inputs(it_id_comma, default_capacities_df())


def test_excel_csv_hygiene(tmp_path):
    """Verify BOM stripping, leading-zero SKU IDs, blank rows, $/, cleanup, and % hints."""
    items_csv = tmp_path / "items.csv"
    caps_csv = tmp_path / "caps.csv"

    items_text = (
        "\ufeffItem_ID , Prob , Underage_Cost , Overage_Cost , Weight_kg \n"
        '001,0.85,"$1,200.50","$35.00",5.0\n'
        "002,0.40,100,50,3.0\n"
        " , , , , \n"
    )
    caps_text = (
        "\ufeffResource , Limit , Unit \n"
        "Weight_kg, 10.0, kg\n"
        " , , \n"
    )
    items_csv.write_text(items_text, encoding="utf-8")
    caps_csv.write_text(caps_text, encoding="utf-8")

    raw_items = load_items_csv(items_csv)
    raw_caps = load_capacities_csv(caps_csv)
    it_c, cap_c = validate_inputs(raw_items, raw_caps)

    assert it_c["item_id"].tolist() == ["001", "002"]
    assert math.isclose(float(it_c.loc[0, "underage_cost"]), 1200.50, abs_tol=1e-9)
    assert len(cap_c) == 1

    # Duplicate column after trim/canonicalize
    dup_df = pd.DataFrame(
        {"item_id": ["A"], "prob": [0.5], "Prob ": [0.5], "underage_cost": [10], "overage_cost": [5], "w": [1]}
    )
    with pytest.raises(ValidationError, match="duplicate column"):
        validate_inputs(dup_df, pd.DataFrame([{"resource": "w", "limit": 5.0, "unit": ""}]))

    # '%' symbol hint
    pct_items = default_items_df().copy()
    pct_items["prob"] = pct_items["prob"].astype(object)
    pct_items.loc[0, "prob"] = "85%"
    with pytest.raises(ValidationError, match="0.85"):
        validate_inputs(pct_items, default_capacities_df())

    # Values in (1, 100] hint
    pct_num = default_items_df().copy()
    pct_num.loc[0, "prob"] = 85.0
    with pytest.raises(ValidationError, match="percentages"):
        validate_inputs(pct_num, default_capacities_df())


def test_data_sanity_warnings_and_loose_mip_gap():
    """Default dataset produces 0 warnings; anomalies & loose MIP gap warn honestly."""
    items = default_items_df()
    caps = default_capacities_df()

    res_default = solve_newsvendor(items, caps)
    assert res_default.warnings == []
    assert "Proven global optimum" in res_default.message

    # Oversized profitable item + extreme cost scale + loose MIP gap
    anomalous = items.copy()
    anomalous.loc[0, "weight_kg"] = 999.0
    anomalous.loc[1, "underage_cost"] = 1e12
    anomalous.loc[2, "overage_cost"] = 1e-1
    warnings = collect_data_warnings(anomalous, caps, SolveOptions(mip_gap=0.25))
    assert any("exceed a capacity limit" in w for w in warnings)
    assert any("Extreme cost scaling" in w for w in warnings)
    assert any("MIP gap tolerance" in w for w in warnings)

    # Loose MIP gap message must NOT claim "Proven global optimum"
    res_loose = solve_newsvendor(items, caps, SolveOptions(mip_gap=0.5))
    assert "Proven global optimum" not in res_loose.message
    assert "tolerance" in res_loose.message.lower()
