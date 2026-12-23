"""Pyomo algebraic formulation and HiGHS (appsi_highs) solver for the
multi-item, multi-capacity-constrained binary newsvendor problem with
Bernoulli demand.
"""

from __future__ import annotations

import io
import math
import time

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from pyomo.contrib.appsi.base import TerminationCondition as AppsiTerminationCondition
from pyomo.contrib.appsi.solvers.highs import Highs

from .models import (
    RiskSweepResult,
    ServiceLevelSweepResult,
    SolveOptions,
    SolveResult,
    ValidationError,
    collect_data_warnings,
    validate_inputs,
    validate_options,
)
from .risk import (
    DemandScenarios,
    EXACT_OPT_MAX_ITEMS,
    compute_risk_metrics,
    compute_scenario_losses,
    evaluate_plan_risk,
    generate_demand_scenarios,
)

_BINDING_TOL = 1e-6


def _compute_unconstrained_metrics(
    items: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute critical fractile, net savings, unconstrained q*, and total cost."""
    prob = items["prob"].to_numpy(dtype=float)
    cu = items["underage_cost"].to_numpy(dtype=float)
    co = items["overage_cost"].to_numpy(dtype=float)

    denom = cu + co
    critical_fractile = np.divide(
        co, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0.0
    )
    net_savings = cu * prob - co * (1.0 - prob)
    unconstrained_q = (net_savings > 0.0).astype(int)

    unc_underage = cu * prob * (1 - unconstrained_q)
    unc_overage = co * (1.0 - prob) * unconstrained_q
    unconstrained_cost = float(np.sum(unc_underage + unc_overage))

    return critical_fractile, net_savings, unconstrained_q, unconstrained_cost


def _compute_achieved_service_levels(
    prob: np.ndarray, optimal_q: np.ndarray
) -> tuple[float | None, float]:
    """Return (aggregate_fill_rate, independent_joint_service_level)."""
    total_demand = float(np.sum(prob))
    if total_demand > 0.0:
        fill_rate: float | None = float(np.sum(prob * optimal_q) / total_demand)
    else:
        fill_rate = None

    # P(q_i >= D_i for all i) = prod_{i: q_i == 0} (1 - p_i)
    unstocked_mask = optimal_q == 0
    if np.any(unstocked_mask):
        joint_sl = float(np.prod(1.0 - prob[unstocked_mask]))
    else:
        joint_sl = 1.0

    return fill_rate, joint_sl


def _compute_mip_gap(
    best_obj: float | None, best_bound: float | None
) -> float | None:
    """Compute relative MIP gap from objective incumbent and dual bound."""
    if best_obj is None or best_bound is None:
        return None
    if not (math.isfinite(best_obj) and math.isfinite(best_bound)):
        return None
    denom = max(abs(best_obj), 1e-10)
    return max(0.0, abs(best_obj - best_bound) / denom)


def _create_highs_solver(options: SolveOptions) -> Highs:
    """Instantiate and configure the APPSI HiGHS solver."""
    solver = Highs()
    if not solver.available():
        raise RuntimeError(
            "Pyomo solver 'appsi_highs' is unavailable. "
            "Install 'highspy' (pip install highspy) and verify your environment."
        )
    solver.config.load_solution = False
    solver.config.time_limit = float(options.time_limit_sec)
    solver.config.mip_gap = float(options.mip_gap)
    solver.config.stream_solver = False
    return solver


def build_newsvendor_model(
    items_df: pd.DataFrame,
    capacities_df: pd.DataFrame,
    options: SolveOptions | None = None,
    *,
    scenarios: DemandScenarios | None = None,
) -> pyo.ConcreteModel:
    """Build a readable algebraic Pyomo ConcreteModel for binary newsvendor.

    The inputs are assumed to be validated (or are validated automatically if
    called directly). Capacity limits ``m.C[r]`` are marked ``mutable=True`` so
    sensitivity sweeps can update limits cleanly without rebuilding the model.
    When ``options.risk_aversion > 0`` (or ``scenarios`` is provided), the
    Rockafellar-Uryasev linear Mean-CVaR objective is added.
    """
    opts = validate_options(options)
    items, caps = validate_inputs(items_df, capacities_df, opts)

    item_ids = items["item_id"].tolist()
    resource_ids = caps["resource"].tolist()

    prob_map = dict(zip(item_ids, items["prob"].astype(float)))
    cu_map = dict(zip(item_ids, items["underage_cost"].astype(float)))
    co_map = dict(zip(item_ids, items["overage_cost"].astype(float)))
    cap_map = dict(zip(resource_ids, caps["limit"].astype(float)))

    usage_map: dict[tuple[str, str], float] = {}
    for _, row in items.iterrows():
        i = row["item_id"]
        for r in resource_ids:
            usage_map[(i, r)] = float(row[r])

    m = pyo.ConcreteModel(name="MultiItem_Binary_Newsvendor")

    # Sets
    m.I = pyo.Set(initialize=item_ids, ordered=True, doc="Items / SKUs")
    m.R = pyo.Set(initialize=resource_ids, ordered=True, doc="Capacity resources")

    # Parameters
    m.p = pyo.Param(
        m.I,
        initialize=prob_map,
        within=pyo.UnitInterval,
        doc="Bernoulli demand probability P(D_i = 1)",
    )
    m.cu = pyo.Param(
        m.I,
        initialize=cu_map,
        within=pyo.NonNegativeReals,
        doc="Unit underage (stockout) cost",
    )
    m.co = pyo.Param(
        m.I,
        initialize=co_map,
        within=pyo.NonNegativeReals,
        doc="Unit overage (leftover) cost",
    )
    m.w = pyo.Param(
        m.I,
        m.R,
        initialize=usage_map,
        within=pyo.NonNegativeReals,
        doc="Resource usage per stocked unit",
    )
    m.C = pyo.Param(
        m.R,
        initialize=cap_map,
        within=pyo.NonNegativeReals,
        mutable=True,
        doc="Available capacity limit for resource r",
    )

    # Decision variables: strictly binary order quantities q_i in {0, 1}
    m.q = pyo.Var(m.I, domain=pyo.Binary, doc="Order decision (1 = stock, 0 = skip)")

    # Named linear cost expressions
    m.expected_underage = pyo.Expression(
        expr=sum(m.cu[i] * m.p[i] * (1 - m.q[i]) for i in m.I),
        doc="Total expected underage cost",
    )
    m.expected_overage = pyo.Expression(
        expr=sum(m.co[i] * (1 - m.p[i]) * m.q[i] for i in m.I),
        doc="Total expected overage cost",
    )
    m.total_expected_cost = pyo.Expression(
        expr=m.expected_underage + m.expected_overage,
        doc="Total expected newsvendor cost",
    )

    # Objective: pure expected cost (fast path) or linear Mean-CVaR (Rockafellar-Uryasev)
    use_cvar = float(opts.risk_aversion) > 0.0 or scenarios is not None
    if not use_cvar:
        m.obj = pyo.Objective(expr=m.total_expected_cost, sense=pyo.minimize)
    else:
        if scenarios is None:
            scenarios = generate_demand_scenarios(
                items["prob"].to_numpy(dtype=float),
                n_scenarios=int(opts.cvar_scenarios),
                seed=int(opts.cvar_seed),
                exact_max_items=EXACT_OPT_MAX_ITEMS,
            )
        n_scen = scenarios.n_scenarios
        m.S = pyo.RangeSet(0, n_scen - 1)
        m.eta = pyo.Var(domain=pyo.Reals, doc="VaR auxiliary threshold for CVaR")
        m.z = pyo.Var(
            m.S,
            domain=pyo.NonNegativeReals,
            doc="Scenario tail excess above eta: max(0, L_s(q) - eta)",
        )
        m.risk_aversion = pyo.Param(
            initialize=float(opts.risk_aversion),
            within=pyo.UnitInterval,
            mutable=True,
            doc="Mean-CVaR risk aversion weight lambda in [0, 1]",
        )
        m.cvar_alpha = pyo.Param(
            initialize=float(opts.cvar_alpha),
            within=pyo.UnitInterval,
            doc="CVaR tail confidence level alpha in (0, 1)",
        )

        demand_mat = scenarios.demand_matrix
        cu_vec = items["underage_cost"].to_numpy(dtype=float)
        co_vec = items["overage_cost"].to_numpy(dtype=float)
        c_const = (demand_mat * cu_vec[None, :]).sum(axis=1)
        c_coeff = (1.0 - demand_mat) * co_vec[None, :] - demand_mat * cu_vec[None, :]
        q_vars = [m.q[i] for i in item_ids]
        n_items = len(item_ids)

        def cvar_excess_rule(model: pyo.ConcreteModel, s: int):
            return (
                model.z[s]
                >= float(c_const[s])
                + sum(float(c_coeff[s, idx]) * q_vars[idx] for idx in range(n_items))
                - model.eta
            )

        m.cvar_excess_con = pyo.Constraint(
            m.S, rule=cvar_excess_rule, doc="CVaR tail excess linearization"
        )
        inv_tail = 1.0 / (1.0 - float(opts.cvar_alpha))
        w_scen = scenarios.weights
        m.cvar_expr = pyo.Expression(
            expr=m.eta + inv_tail * sum(float(w_scen[s]) * m.z[s] for s in m.S),
            doc="Conditional Value-at-Risk (CVaR_alpha)",
        )
        m.obj = pyo.Objective(
            expr=(1.0 - m.risk_aversion) * m.total_expected_cost
            + m.risk_aversion * m.cvar_expr,
            sense=pyo.minimize,
        )

    # Multi-capacity constraints
    def capacity_rule(model: pyo.ConcreteModel, r: str):
        return sum(model.w[i, r] * model.q[i] for i in model.I) <= model.C[r]

    m.capacity_con = pyo.Constraint(
        m.R, rule=capacity_rule, doc="Resource capacity limit constraints"
    )

    # Optional Type-2 aggregate fill-rate constraint:
    # sum(p_i * q_i) >= beta * sum(p_i)  (beta == 0 is always feasible / non-binding)
    if opts.min_fill_rate is not None and float(opts.min_fill_rate) > 0.0:
        total_expected_demand = sum(prob_map.values())
        if total_expected_demand > 0.0:
            m.beta_fill = pyo.Param(
                initialize=float(opts.min_fill_rate),
                within=pyo.UnitInterval,
                mutable=True,
                doc="Minimum aggregate fill-rate target (beta)",
            )
            m.fill_rate_con = pyo.Constraint(
                expr=sum(m.p[i] * m.q[i] for i in m.I)
                >= m.beta_fill * total_expected_demand,
                doc="Aggregate Type-2 fill-rate constraint",
            )

    # Optional Type-1 independent joint cycle service-level constraint:
    # P(q_i >= D_i for all i) = prod_{i: p_i < 1} (1 - p_i)^(1 - q_i) >= beta
    # Exact log-linear form (with p_i == 1 handled via q_i == 1):
    # sum_{i: 0 < p_i < 1} (1 - q_i) * ln(1 - p_i) >= ln(beta)
    # (beta == 0 is always feasible / non-binding; never call log(0))
    if (
        opts.min_joint_service_level is not None
        and float(opts.min_joint_service_level) > 0.0
    ):
        beta = float(opts.min_joint_service_level)
        certain_items = [i for i in item_ids if prob_map[i] == 1.0]
        if certain_items:
            m.I_certain = pyo.Set(initialize=certain_items, ordered=True)
            m.must_stock_con = pyo.Constraint(
                m.I_certain,
                rule=lambda model, i: model.q[i] == 1,
                doc="Items with p_i = 1 must be stocked for positive joint service level",
            )

        uncertain_pos_items = [
            i for i in item_ids if 0.0 < prob_map[i] < 1.0
        ]
        if uncertain_pos_items:
            m.log_beta_joint = pyo.Param(
                initialize=math.log(beta),
                within=pyo.NonPositiveReals,
                mutable=True,
                doc="Log of minimum independent joint service-level target ln(beta)",
            )
            m.joint_service_level_con = pyo.Constraint(
                expr=sum(
                    (1 - m.q[i]) * math.log(1.0 - prob_map[i])
                    for i in uncertain_pos_items
                )
                >= m.log_beta_joint,
                doc="Log-linear independent Type-1 joint service-level constraint",
            )

    return m


def _capture_model_summary(model: pyo.ConcreteModel) -> str:
    """Capture human-readable Pyomo pprint() output (truncated cleanly for large CVaR models)."""
    buf = io.StringIO()
    model.pprint(ostream=buf)
    lines = buf.getvalue().splitlines()
    if len(lines) > 250:
        omitted = len(lines) - 200
        return "\n".join(
            lines[:120]
            + [f"... ({omitted:,} lines omitted for readability) ..."]
            + lines[-80:]
        )
    return "\n".join(lines)


def _empty_result_tables(
    items: pd.DataFrame,
    caps: pd.DataFrame,
    critical_fractile: np.ndarray,
    net_savings: np.ndarray,
    unconstrained_q: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build placeholder output tables when the model is infeasible or errored."""
    resource_names = caps["resource"].tolist()
    item_results = items[["item_id", "prob", "underage_cost", "overage_cost"]].copy()
    item_results["critical_fractile"] = critical_fractile
    item_results["net_savings"] = net_savings
    item_results["unconstrained_q"] = unconstrained_q
    item_results["optimal_q"] = pd.Series([pd.NA] * len(items), dtype="Int64")
    item_results["decision_status"] = "Unassigned"
    item_results["blocking_constraints"] = ""
    item_results["expected_underage"] = np.nan
    item_results["expected_overage"] = np.nan
    item_results["expected_cost"] = np.nan
    for r in resource_names:
        item_results[r] = items[r].astype(float)

    capacity_results = caps[["resource", "unit", "limit"]].copy()
    capacity_results["used"] = np.nan
    capacity_results["slack"] = np.nan
    capacity_results["utilization_pct"] = np.nan
    capacity_results["binding"] = False
    capacity_results["relax_cost_savings"] = np.nan
    capacity_results["relax_extra_capacity"] = np.nan
    capacity_results["relax_roi_per_unit"] = np.nan
    capacity_results["relax_added_items"] = ""
    capacity_results["relax_removed_items"] = ""
    capacity_results["is_bottleneck"] = False
    capacity_results["blocked_item_count"] = 0
    capacity_results["bottleneck_status"] = "—"
    capacity_results = capacity_results[
        [
            "resource",
            "unit",
            "used",
            "limit",
            "slack",
            "utilization_pct",
            "binding",
            "relax_cost_savings",
            "relax_extra_capacity",
            "relax_roi_per_unit",
            "relax_added_items",
            "relax_removed_items",
            "is_bottleneck",
            "blocked_item_count",
            "bottleneck_status",
        ]
    ]
    return item_results, capacity_results


def verify_solution(
    items_df: pd.DataFrame,
    capacities_df: pd.DataFrame,
    options: SolveOptions | None,
    result: SolveResult,
    *,
    raw_q_values: list[float] | np.ndarray | None = None,
    solver_objective: float | None = None,
    opt_scenarios: DemandScenarios | None = None,
) -> list[str]:
    """Independently audit a solver output using pure NumPy (< 1 ms).

    Returns a list of human-readable verification issues (empty list = PASS).
    Checks:
      1. Integrality of raw and rounded order quantities q_i in {0, 1}
      2. Capacity feasibility for every resource constraint
      3. Service-level feasibility (Type-2 fill rate and Type-1 joint SL)
      4. Objective & Cost Bridge arithmetic reconciliation
      5. Theoretical lower bound (total cost >= unconstrained ideal cost)
      6. Mean-CVaR reconciliation & CVaR >= VaR consistency (when risk is evaluated)
    """
    issues: list[str] = []
    if result.total_expected_cost is None or result.item_results.empty:
        return issues

    opts = options if options is not None else SolveOptions()
    prob = items_df["prob"].to_numpy(dtype=float)
    cu = items_df["underage_cost"].to_numpy(dtype=float)
    co = items_df["overage_cost"].to_numpy(dtype=float)

    # 1. Integrality check
    if raw_q_values is not None:
        raw_arr = np.asarray(raw_q_values, dtype=float)
        if not np.all(np.isfinite(raw_arr)):
            issues.append("Solver returned non-finite decision variable value(s).")
            return issues
        max_frac = float(np.max(np.abs(raw_arr - np.round(raw_arr))))
        if max_frac > 1e-5:
            issues.append(
                f"Integrality violation: max fractional deviation is {max_frac:.2e}."
            )

    q_series = result.item_results["optimal_q"]
    if q_series.isna().any():
        issues.append("One or more items have missing optimal decisions.")
        return issues
    q_arr = q_series.to_numpy(dtype=float)
    if not np.all(np.isin(q_arr, [0.0, 1.0])):
        issues.append("Non-binary decision value found in optimal_q.")
        return issues

    # 2. Capacity feasibility check
    for _, crow in capacities_df.iterrows():
        r = str(crow["resource"])
        limit = float(crow["limit"])
        used = float(np.sum(items_df[r].to_numpy(dtype=float) * q_arr))
        tol = max(1e-5, 1e-6 * abs(limit))
        if used > limit + tol:
            issues.append(
                f"Capacity violation on '{r}': used {used:.4f} exceeds limit {limit:.4f}."
            )

    # 3. Service-level feasibility checks
    total_demand = float(np.sum(prob))
    if opts.min_fill_rate is not None and opts.min_fill_rate > 0.0 and total_demand > 0.0:
        ach_fill = float(np.sum(prob * q_arr) / total_demand)
        if ach_fill + 1e-5 < float(opts.min_fill_rate):
            issues.append(
                f"Fill-rate violation: achieved {ach_fill:.4f} < target {float(opts.min_fill_rate):.4f}."
            )

    if opts.min_joint_service_level is not None and opts.min_joint_service_level > 0.0:
        certain_unstocked = np.flatnonzero((prob == 1.0) & (q_arr < 0.5))
        if certain_unstocked.size > 0:
            bad_ids = items_df.iloc[certain_unstocked]["item_id"].astype(str).tolist()
            issues.append(
                f"Joint service-level violation: certain-demand item(s) not stocked: {', '.join(bad_ids)}."
            )
        unstocked = q_arr < 0.5
        ach_joint = float(np.prod(1.0 - prob[unstocked])) if np.any(unstocked) else 1.0
        if ach_joint + 1e-5 < float(opts.min_joint_service_level):
            issues.append(
                f"Joint service-level violation: achieved {ach_joint:.5f} "
                f"< target {float(opts.min_joint_service_level):.5f}."
            )

    # 4. Independent objective & Cost Bridge reconciliation
    calc_underage = float(np.sum(cu * prob * (1.0 - q_arr)))
    calc_overage = float(np.sum(co * (1.0 - prob) * q_arr))
    calc_total = calc_underage + calc_overage
    cost_tol = max(1e-4, 1e-6 * max(1.0, abs(calc_total)))

    if abs(calc_total - float(result.total_expected_cost)) > cost_tol:
        issues.append(
            f"Objective mismatch: independent cost {calc_total:.4f} != "
            f"reported {float(result.total_expected_cost):.4f}."
        )
    if float(opts.risk_aversion) == 0.0:
        if solver_objective is not None and math.isfinite(float(solver_objective)):
            if abs(calc_total - float(solver_objective)) > cost_tol:
                issues.append(
                    f"Solver objective mismatch: independent cost {calc_total:.4f} != "
                    f"solver {float(solver_objective):.4f}."
                )
    else:
        lam = float(opts.risk_aversion)
        if opt_scenarios is not None:
            opt_losses = compute_scenario_losses(opt_scenarios, cu, co, q_arr)
            opt_metrics = compute_risk_metrics(
                opt_losses, opt_scenarios.weights, float(opts.cvar_alpha)
            )
            calc_opt_cvar = float(opt_metrics["cvar_cost"])
            expected_comp = (1.0 - lam) * calc_total + lam * calc_opt_cvar
            comp_tol = max(1e-3, 1e-5 * max(1.0, abs(expected_comp)))
            if result.opt_cvar_cost is None or abs(
                float(result.opt_cvar_cost) - calc_opt_cvar
            ) > comp_tol:
                issues.append(
                    f"CVaR mismatch: independent optimization CVaR {calc_opt_cvar:.4f} != "
                    f"reported {result.opt_cvar_cost}."
                )
            if result.composite_objective is None or abs(
                float(result.composite_objective) - expected_comp
            ) > comp_tol:
                issues.append(
                    f"Composite objective mismatch: expected {expected_comp:.4f} != "
                    f"reported {result.composite_objective}."
                )
            if solver_objective is not None and math.isfinite(float(solver_objective)):
                if abs(expected_comp - float(solver_objective)) > comp_tol:
                    issues.append(
                        f"Solver Mean-CVaR objective mismatch: independent {expected_comp:.4f} != "
                        f"solver {float(solver_objective):.4f}."
                    )

    if result.var_cost is not None and result.cvar_cost is not None:
        if float(result.cvar_cost) + cost_tol < float(result.var_cost):
            issues.append(
                f"Risk metric violation: CVaR ({float(result.cvar_cost):.4f}) "
                f"is below VaR ({float(result.var_cost):.4f})."
            )

    if result.item_risk_drivers and result.cvar_cost is not None:
        driver_sum = sum(float(d["tail_cost_contrib"]) for d in result.item_risk_drivers)
        drv_tol = max(1e-3, 1e-5 * max(1.0, abs(float(result.cvar_cost))))
        if abs(driver_sum - float(result.cvar_cost)) > drv_tol:
            issues.append(
                f"Component CVaR mismatch: driver sum {driver_sum:.4f} != "
                f"CVaR {float(result.cvar_cost):.4f}."
            )

    net_savings = cu * prob - co * (1.0 - prob)
    bridge_total = float(result.baseline_do_nothing_cost) - float(
        np.sum(net_savings * q_arr)
    )
    if abs(calc_total - bridge_total) > cost_tol:
        issues.append(
            f"Cost Bridge reconciliation mismatch: {calc_total:.4f} != {bridge_total:.4f}."
        )

    # 5. Theoretical lower bound check
    if calc_total + cost_tol < float(result.unconstrained_expected_cost):
        issues.append(
            f"Bound violation: expected cost {calc_total:.4f} is below "
            f"unconstrained ideal {float(result.unconstrained_expected_cost):.4f}."
        )

    return issues


def solve_newsvendor(
    items_df: pd.DataFrame,
    capacities_df: pd.DataFrame,
    options: SolveOptions | None = None,
) -> SolveResult:
    """Validate inputs, build the Pyomo model, and solve with appsi_highs."""
    opts = validate_options(options)
    items, caps = validate_inputs(items_df, capacities_df, opts)
    data_warnings = collect_data_warnings(items, caps, opts)

    critical_fractile, net_savings, unconstrained_q, unconstrained_cost = (
        _compute_unconstrained_metrics(items)
    )
    baseline_do_nothing_cost = float(
        np.sum(
            items["underage_cost"].to_numpy(dtype=float)
            * items["prob"].to_numpy(dtype=float)
        )
    )
    opt_scenarios: DemandScenarios | None = None
    if float(opts.risk_aversion) > 0.0:
        opt_scenarios = generate_demand_scenarios(
            items["prob"].to_numpy(dtype=float),
            n_scenarios=int(opts.cvar_scenarios),
            seed=int(opts.cvar_seed),
            exact_max_items=EXACT_OPT_MAX_ITEMS,
        )
    model = build_newsvendor_model(items, caps, opts, scenarios=opt_scenarios)
    model_summary = _capture_model_summary(model)

    try:
        solver = _create_highs_solver(opts)
    except RuntimeError as exc:
        item_res, cap_res = _empty_result_tables(
            items, caps, critical_fractile, net_savings, unconstrained_q
        )
        return SolveResult(
            status="error",
            termination_condition="solver_unavailable",
            solve_time_sec=0.0,
            mip_gap=None,
            total_expected_cost=None,
            expected_underage_cost=None,
            expected_overage_cost=None,
            baseline_do_nothing_cost=baseline_do_nothing_cost,
            unconstrained_expected_cost=unconstrained_cost,
            bottleneck_cost=None,
            items_stocked=0,
            total_items=len(items),
            achieved_fill_rate=None,
            achieved_joint_service_level=None,
            item_results=item_res,
            capacity_results=cap_res,
            model_summary=model_summary,
            message=str(exc),
            risk_aversion=float(opts.risk_aversion),
            cvar_alpha=float(opts.cvar_alpha),
            risk_opt_method=opt_scenarios.method if opt_scenarios else "none",
            risk_opt_scenarios=opt_scenarios.n_scenarios if opt_scenarios else 0,
        )

    start_time = time.perf_counter()
    results = solver.solve(model)
    solve_time = time.perf_counter() - start_time

    tc = results.termination_condition
    tc_name = getattr(tc, "name", str(tc))
    best_obj = results.best_feasible_objective
    best_bound = results.best_objective_bound
    mip_gap = _compute_mip_gap(best_obj, best_bound)

    if tc in (
        AppsiTerminationCondition.infeasible,
        AppsiTerminationCondition.infeasibleOrUnbounded,
    ):
        item_res, cap_res = _empty_result_tables(
            items, caps, critical_fractile, net_savings, unconstrained_q
        )
        return SolveResult(
            status="infeasible",
            termination_condition=tc_name,
            solve_time_sec=solve_time,
            mip_gap=None,
            total_expected_cost=None,
            expected_underage_cost=None,
            expected_overage_cost=None,
            baseline_do_nothing_cost=baseline_do_nothing_cost,
            unconstrained_expected_cost=unconstrained_cost,
            bottleneck_cost=None,
            items_stocked=0,
            total_items=len(items),
            achieved_fill_rate=None,
            achieved_joint_service_level=None,
            item_results=item_res,
            capacity_results=cap_res,
            model_summary=model_summary,
            message=(
                "No feasible binary stocking plan satisfies all capacity and "
                "service-level constraints simultaneously."
            ),
            risk_aversion=float(opts.risk_aversion),
            cvar_alpha=float(opts.cvar_alpha),
            risk_opt_method=opt_scenarios.method if opt_scenarios else "none",
            risk_opt_scenarios=opt_scenarios.n_scenarios if opt_scenarios else 0,
        )

    if best_obj is None:
        item_res, cap_res = _empty_result_tables(
            items, caps, critical_fractile, net_savings, unconstrained_q
        )
        status = (
            "infeasible"
            if tc == AppsiTerminationCondition.infeasible
            else "error"
        )
        return SolveResult(
            status=status,
            termination_condition=tc_name,
            solve_time_sec=solve_time,
            mip_gap=mip_gap,
            total_expected_cost=None,
            expected_underage_cost=None,
            expected_overage_cost=None,
            baseline_do_nothing_cost=baseline_do_nothing_cost,
            unconstrained_expected_cost=unconstrained_cost,
            bottleneck_cost=None,
            items_stocked=0,
            total_items=len(items),
            achieved_fill_rate=None,
            achieved_joint_service_level=None,
            item_results=item_res,
            capacity_results=cap_res,
            model_summary=model_summary,
            message=(
                f"Solver terminated ({tc_name}) without returning a feasible solution."
            ),
            risk_aversion=float(opts.risk_aversion),
            cvar_alpha=float(opts.cvar_alpha),
            risk_opt_method=opt_scenarios.method if opt_scenarios else "none",
            risk_opt_scenarios=opt_scenarios.n_scenarios if opt_scenarios else 0,
        )

    # Safe to load incumbent solution now that best_feasible_objective is present
    results.solution_loader.load_vars()

    item_ids = items["item_id"].tolist()
    resource_names = caps["resource"].tolist()
    raw_q_values = [float(pyo.value(model.q[i])) for i in item_ids]
    optimal_q = np.array([int(round(v)) for v in raw_q_values], dtype=int)

    prob = items["prob"].to_numpy(dtype=float)
    cu = items["underage_cost"].to_numpy(dtype=float)
    co = items["overage_cost"].to_numpy(dtype=float)

    exp_underage_vec = cu * prob * (1 - optimal_q)
    exp_overage_vec = co * (1.0 - prob) * optimal_q
    exp_cost_vec = exp_underage_vec + exp_overage_vec

    total_underage = float(np.sum(exp_underage_vec))
    total_overage = float(np.sum(exp_overage_vec))
    total_cost = float(total_underage + total_overage)
    bottleneck_cost = float(total_cost - unconstrained_cost)

    fill_rate, joint_sl = _compute_achieved_service_levels(prob, optimal_q)

    # Evaluate realized portfolio cost distribution and CVaR risk metrics
    eval_info = evaluate_plan_risk(
        items,
        optimal_q,
        float(opts.cvar_alpha),
        seed=int(opts.cvar_seed),
    )
    eval_scenarios: DemandScenarios = eval_info["scenarios"]  # type: ignore[assignment]
    if opt_scenarios is not None:
        opt_losses = compute_scenario_losses(opt_scenarios, cu, co, optimal_q)
        opt_metrics = compute_risk_metrics(
            opt_losses, opt_scenarios.weights, float(opts.cvar_alpha)
        )
        opt_cvar_cost: float | None = float(opt_metrics["cvar_cost"])
        composite_obj = float(
            (1.0 - float(opts.risk_aversion)) * total_cost
            + float(opts.risk_aversion) * opt_cvar_cost
        )
    else:
        opt_cvar_cost = None
        composite_obj = float(total_cost)

    # When risk aversion is active, compare against the fast risk-neutral solution
    rn_expected_cost: float | None = None
    rn_cvar_cost: float | None = None
    risk_added_items: list[str] = []
    risk_removed_items: list[str] = []
    if float(opts.risk_aversion) > 0.0:
        rn_opts = SolveOptions(
            time_limit_sec=opts.time_limit_sec,
            mip_gap=opts.mip_gap,
            min_fill_rate=opts.min_fill_rate,
            min_joint_service_level=opts.min_joint_service_level,
            compute_bottleneck_diagnostics=False,
            risk_aversion=0.0,
            cvar_alpha=opts.cvar_alpha,
            cvar_scenarios=opts.cvar_scenarios,
            cvar_seed=opts.cvar_seed,
        )
        rn_model = build_newsvendor_model(items, caps, rn_opts)
        rn_res = solver.solve(rn_model)
        if rn_res.best_feasible_objective is not None:
            rn_res.solution_loader.load_vars()
            rn_q = np.array(
                [int(round(pyo.value(rn_model.q[i]))) for i in item_ids], dtype=int
            )
            rn_expected_cost = float(
                np.sum(cu * prob * (1 - rn_q) + co * (1.0 - prob) * rn_q)
            )
            rn_eval = evaluate_plan_risk(
                items, rn_q, float(opts.cvar_alpha), scenarios=eval_scenarios
            )
            rn_cvar_cost = float(rn_eval["cvar_cost"])
            risk_added_items = [
                item_ids[i]
                for i in range(len(item_ids))
                if optimal_q[i] == 1 and rn_q[i] == 0
            ]
            risk_removed_items = [
                item_ids[i]
                for i in range(len(item_ids))
                if optimal_q[i] == 0 and rn_q[i] == 1
            ]

    # Pre-compute resource usage, slack, utilization, and binding flags
    slack_map: dict[str, float] = {}
    used_map: dict[str, float] = {}
    limit_map: dict[str, float] = {}
    util_map: dict[str, float] = {}
    binding_map: dict[str, bool] = {}
    for _, row in caps.iterrows():
        r = str(row["resource"])
        limit = float(row["limit"])
        used = float(np.sum(items[r].to_numpy(dtype=float) * optimal_q))
        slack = float(limit - used)
        if limit == 0.0:
            util_pct = 0.0 if used <= _BINDING_TOL else float("inf")
        else:
            util_pct = float(100.0 * used / limit)
        binding = bool(slack <= max(_BINDING_TOL, 1e-6 * abs(limit)))
        used_map[r] = used
        limit_map[r] = limit
        slack_map[r] = slack
        util_map[r] = util_pct
        binding_map[r] = binding

    # Classify each item and identify which resource(s) block profitable skipped items
    decision_statuses: list[str] = []
    blocking_lists: list[str] = []
    blocks_item_map: dict[str, bool] = {r: False for r in resource_names}
    blocked_count_map: dict[str, int] = {r: 0 for r in resource_names}

    for idx in range(len(items)):
        if optimal_q[idx] == 1:
            decision_statuses.append("Stocked")
            blocking_lists.append("")
        elif net_savings[idx] > 1e-9:
            decision_statuses.append("Capacity-Blocked")
            blockers: list[str] = []
            for r in resource_names:
                usage_val = float(items.iloc[idx][r])
                if usage_val > slack_map[r] + _BINDING_TOL:
                    blockers.append(r)
                    blocks_item_map[r] = True
                    blocked_count_map[r] += 1
            blocking_lists.append(", ".join(blockers))
        else:
            decision_statuses.append("Unprofitable")
            blocking_lists.append("")

    # Exact single-constraint relaxation diagnostics (catches integer bottlenecks + ROI)
    run_relax = bool(opts.compute_bottleneck_diagnostics and len(caps) <= 25)
    relax_savings_map: dict[str, float] = {}
    relax_extra_map: dict[str, float] = {}
    relax_roi_map: dict[str, float] = {}
    relax_added_map: dict[str, str] = {}
    relax_removed_map: dict[str, str] = {}

    for _, row in caps.iterrows():
        r = str(row["resource"])
        if not run_relax:
            relax_savings_map[r] = float("nan")
            relax_extra_map[r] = float("nan")
            relax_roi_map[r] = float("nan")
            relax_added_map[r] = ""
            relax_removed_map[r] = ""
            continue
        orig_limit = limit_map[r]
        relaxed_limit = float(np.sum(items[r].to_numpy(dtype=float))) + 1.0
        if relaxed_limit <= orig_limit + _BINDING_TOL:
            relax_savings_map[r] = 0.0
            relax_extra_map[r] = 0.0
            relax_roi_map[r] = 0.0
            relax_added_map[r] = ""
            relax_removed_map[r] = ""
            continue
        try:
            model.C[r].set_value(relaxed_limit)
            relax_res = solver.solve(model)
            if relax_res.best_feasible_objective is not None:
                savings = max(
                    0.0, float(best_obj) - float(relax_res.best_feasible_objective)
                )
                if savings <= _BINDING_TOL:
                    relax_savings_map[r] = 0.0
                    relax_extra_map[r] = 0.0
                    relax_roi_map[r] = 0.0
                    relax_added_map[r] = ""
                    relax_removed_map[r] = ""
                else:
                    relax_res.solution_loader.load_vars()
                    relaxed_q = np.array(
                        [int(round(pyo.value(model.q[i]))) for i in item_ids], dtype=int
                    )
                    relaxed_used = float(
                        np.sum(items[r].to_numpy(dtype=float) * relaxed_q)
                    )
                    extra_cap = max(0.0, relaxed_used - orig_limit)
                    roi = (
                        savings / extra_cap
                        if extra_cap > _BINDING_TOL
                        else float("nan")
                    )
                    added = [
                        item_ids[i]
                        for i in range(len(item_ids))
                        if relaxed_q[i] == 1 and optimal_q[i] == 0
                    ]
                    removed = [
                        item_ids[i]
                        for i in range(len(item_ids))
                        if relaxed_q[i] == 0 and optimal_q[i] == 1
                    ]
                    relax_savings_map[r] = savings
                    relax_extra_map[r] = extra_cap
                    relax_roi_map[r] = roi
                    relax_added_map[r] = ", ".join(added)
                    relax_removed_map[r] = ", ".join(removed)
            else:
                relax_savings_map[r] = 0.0
                relax_extra_map[r] = 0.0
                relax_roi_map[r] = 0.0
                relax_added_map[r] = ""
                relax_removed_map[r] = ""
        finally:
            model.C[r].set_value(orig_limit)

    item_results = items[["item_id", "prob", "underage_cost", "overage_cost"]].copy()
    item_results["critical_fractile"] = critical_fractile
    item_results["net_savings"] = net_savings
    item_results["unconstrained_q"] = unconstrained_q
    item_results["optimal_q"] = optimal_q
    item_results["decision_status"] = decision_statuses
    item_results["blocking_constraints"] = blocking_lists
    item_results["expected_underage"] = exp_underage_vec
    item_results["expected_overage"] = exp_overage_vec
    item_results["expected_cost"] = exp_cost_vec
    for r in resource_names:
        item_results[r] = items[r].astype(float)

    cap_rows: list[dict[str, object]] = []
    for _, row in caps.iterrows():
        r = str(row["resource"])
        relax_sav = relax_savings_map[r]
        has_primary_savings = (
            math.isfinite(relax_sav) and relax_sav > _BINDING_TOL
        )
        is_bottleneck = bool(has_primary_savings or blocks_item_map[r])
        if has_primary_savings:
            b_status = "Active Bottleneck"
        elif is_bottleneck:
            b_status = "Co-Limiting"
        else:
            b_status = "Not Limiting"
        cap_rows.append(
            {
                "resource": r,
                "unit": str(row["unit"]),
                "used": used_map[r],
                "limit": limit_map[r],
                "slack": slack_map[r],
                "utilization_pct": util_map[r],
                "binding": binding_map[r],
                "relax_cost_savings": relax_sav,
                "relax_extra_capacity": relax_extra_map[r],
                "relax_roi_per_unit": relax_roi_map[r],
                "relax_added_items": relax_added_map[r],
                "relax_removed_items": relax_removed_map[r],
                "is_bottleneck": is_bottleneck,
                "blocked_item_count": int(blocked_count_map[r]),
                "bottleneck_status": b_status,
            }
        )
    capacity_results = pd.DataFrame(cap_rows)

    if tc == AppsiTerminationCondition.optimal:
        status = "optimal"
        gap_txt = f"{100.0 * mip_gap:.4f}%" if mip_gap is not None else "n/a"
        relaxed_tol = opts.mip_gap > 1e-4 or (mip_gap is not None and mip_gap > 1e-4)
        if relaxed_tol:
            message = (
                f"Optimal within {100.0 * max(opts.mip_gap, mip_gap or 0.0):.2f}% MIP gap "
                f"tolerance in {solve_time * 1000.0:.1f} ms (actual gap: {gap_txt})."
            )
        else:
            message = (
                f"Proven global optimum found in {solve_time * 1000.0:.1f} ms "
                f"(MIP gap: {gap_txt})."
            )
    elif tc == AppsiTerminationCondition.maxTimeLimit:
        status = "feasible_time_limit"
        gap_txt = f"{100.0 * mip_gap:.4f}%" if mip_gap is not None else "n/a"
        message = (
            f"Time limit reached ({solve_time:.2f} s). Returning best feasible "
            f"incumbent (MIP gap: {gap_txt})."
        )
    else:
        status = "feasible_time_limit"
        message = (
            f"Solver stopped ({tc_name}) after {solve_time:.2f} s with a feasible solution."
        )

    solve_res = SolveResult(
        status=status,
        termination_condition=tc_name,
        solve_time_sec=solve_time,
        mip_gap=mip_gap,
        total_expected_cost=total_cost,
        expected_underage_cost=total_underage,
        expected_overage_cost=total_overage,
        baseline_do_nothing_cost=baseline_do_nothing_cost,
        unconstrained_expected_cost=unconstrained_cost,
        bottleneck_cost=bottleneck_cost,
        items_stocked=int(np.sum(optimal_q)),
        total_items=len(items),
        achieved_fill_rate=fill_rate,
        achieved_joint_service_level=joint_sl,
        item_results=item_results,
        capacity_results=capacity_results,
        model_summary=model_summary,
        message=message,
        warnings=data_warnings,
        risk_aversion=float(opts.risk_aversion),
        cvar_alpha=float(opts.cvar_alpha),
        var_cost=float(eval_info["var_cost"]),
        cvar_cost=float(eval_info["cvar_cost"]),
        opt_cvar_cost=opt_cvar_cost,
        composite_objective=composite_obj,
        cost_std=float(eval_info["std_cost"]),
        max_realized_cost=float(eval_info["max_cost"]),
        max_cost_prob=float(eval_info["max_cost_prob"]),
        risk_eval_method=str(eval_info["method"]),
        risk_eval_scenarios=int(eval_info["n_scenarios"]),
        risk_opt_method=opt_scenarios.method if opt_scenarios else "none",
        risk_opt_scenarios=opt_scenarios.n_scenarios if opt_scenarios else 0,
        realized_losses=eval_info["losses"],  # type: ignore[arg-type]
        realized_weights=eval_info["weights"],  # type: ignore[arg-type]
        risk_neutral_expected_cost=rn_expected_cost,
        risk_neutral_cvar_cost=rn_cvar_cost,
        risk_added_items=risk_added_items,
        risk_removed_items=risk_removed_items,
        item_risk_drivers=list(eval_info["item_risk_drivers"]),  # type: ignore[arg-type]
    )

    # Independent pure-NumPy post-solve verification (< 1 ms)
    issues = verify_solution(
        items,
        caps,
        opts,
        solve_res,
        raw_q_values=raw_q_values,
        solver_objective=float(best_obj),
        opt_scenarios=opt_scenarios,
    )
    if issues:
        solve_res.verification_passed = False
        solve_res.verification_issues = issues
        solve_res.status = "error"
        solve_res.message = (
            "Output verification failed — please review the reported issue(s): "
            + "; ".join(issues)
        )
    return solve_res


def run_capacity_sweep(
    items_df: pd.DataFrame,
    capacities_df: pd.DataFrame,
    resource: str,
    max_multiplier: float = 1.5,
    num_points: int = 20,
    options: SolveOptions | None = None,
) -> pd.DataFrame:
    """Sweep a single resource's capacity limit and return a tidy sensitivity table.

    Builds the Pyomo model once with mutable ``m.C`` parameters and updates
    ``m.C[resource]`` across a grid from ``0.0`` up to at least
    ``max(current_limit * max_multiplier, unconstrained_usage * 1.05, 1.0)``,
    always including ``current_limit``.
    """
    opts = validate_options(options)
    items, caps = validate_inputs(items_df, capacities_df, opts)

    resource_clean = str(resource).strip()
    if resource_clean not in caps["resource"].tolist():
        raise ValidationError(
            f"Resource '{resource_clean}' not found in capacities table."
        )
    if num_points < 2:
        raise ValidationError("num_points for capacity sweep must be at least 2.")
    if not math.isfinite(max_multiplier) or max_multiplier <= 0.0:
        raise ValidationError("max_multiplier must be a positive finite number.")

    current_limit = float(
        caps.loc[caps["resource"] == resource_clean, "limit"].iloc[0]
    )
    _, _, unconstrained_q, _ = _compute_unconstrained_metrics(items)
    unconstrained_usage = float(
        np.sum(items[resource_clean].to_numpy(dtype=float) * unconstrained_q)
    )
    upper = max(current_limit * max_multiplier, unconstrained_usage * 1.05, 1.0)

    grid = np.linspace(0.0, upper, int(num_points))
    # Always include the current limit cleanly and preserve sorted uniqueness
    if not np.any(np.isclose(grid, current_limit, rtol=0.0, atol=1e-9)):
        grid = np.sort(np.append(grid, current_limit))

    model = build_newsvendor_model(items, caps, opts)
    solver = _create_highs_solver(opts)

    item_ids = items["item_id"].tolist()
    prob = items["prob"].to_numpy(dtype=float)
    cu = items["underage_cost"].to_numpy(dtype=float)
    co = items["overage_cost"].to_numpy(dtype=float)
    usage = items[resource_clean].to_numpy(dtype=float)

    rows: list[dict[str, object]] = []
    for limit_val in grid:
        limit_f = float(limit_val)
        model.C[resource_clean].set_value(limit_f)
        res = solver.solve(model)

        if res.best_feasible_objective is None:
            rows.append(
                {
                    "capacity_limit": limit_f,
                    "feasible": False,
                    "expected_cost": np.nan,
                    "expected_underage": np.nan,
                    "expected_overage": np.nan,
                    "items_stocked": 0,
                    "utilization_pct": np.nan,
                }
            )
            continue

        res.solution_loader.load_vars()
        q_vec = np.array(
            [int(round(pyo.value(model.q[i]))) for i in item_ids], dtype=int
        )
        underage = float(np.sum(cu * prob * (1 - q_vec)))
        overage = float(np.sum(co * (1.0 - prob) * q_vec))
        used = float(np.sum(usage * q_vec))
        if limit_f == 0.0:
            util_pct = 0.0 if used <= _BINDING_TOL else float("inf")
        else:
            util_pct = float(100.0 * used / limit_f)

        rows.append(
            {
                "capacity_limit": limit_f,
                "feasible": True,
                "expected_cost": underage + overage,
                "expected_underage": underage,
                "expected_overage": overage,
                "items_stocked": int(np.sum(q_vec)),
                "utilization_pct": util_pct,
            }
        )

    return pd.DataFrame(rows)


def run_service_level_sweep(
    items_df: pd.DataFrame,
    capacities_df: pd.DataFrame,
    constraint_type: str = "fill_rate",
    beta_min: float = 0.10,
    beta_max: float = 1.00,
    num_points: int = 20,
    options: SolveOptions | None = None,
) -> ServiceLevelSweepResult:
    """Sweep a service-level constraint threshold (beta) and return costs + decisions.

    Parameters
    ----------
    constraint_type:
        Either ``"fill_rate"`` (Type-2 aggregate fill rate) or
        ``"joint_service_level"`` (Type-1 independent joint cycle service level).
    beta_min, beta_max:
        Sweep bounds with ``0.0 < beta_min <= beta_max <= 1.0``.
    num_points:
        Number of evenly spaced grid points between ``beta_min`` and ``beta_max``.
    options:
        Optional base ``SolveOptions``. Solver limits and the *other* service-level
        constraint (if enabled) are preserved during the sweep.
    """
    if constraint_type not in ("fill_rate", "joint_service_level"):
        raise ValidationError(
            "constraint_type must be 'fill_rate' or 'joint_service_level'."
        )
    if num_points < 2:
        raise ValidationError("num_points for service-level sweep must be at least 2.")
    if (
        not math.isfinite(beta_min)
        or not math.isfinite(beta_max)
        or beta_min <= 0.0
        or beta_max > 1.0
        or beta_min > beta_max
    ):
        raise ValidationError(
            "Service-level sweep bounds must satisfy 0 < beta_min <= beta_max <= 1."
        )

    base_opts = validate_options(options)
    items, caps = validate_inputs(items_df, capacities_df, base_opts)

    grid = np.linspace(float(beta_min), float(beta_max), int(num_points))
    active_beta = (
        base_opts.min_fill_rate
        if constraint_type == "fill_rate"
        else base_opts.min_joint_service_level
    )
    if (
        active_beta is not None
        and float(beta_min) <= float(active_beta) <= float(beta_max)
        and not np.any(np.isclose(grid, float(active_beta), rtol=0.0, atol=1e-9))
    ):
        grid = np.sort(np.append(grid, float(active_beta)))

    initial_beta = float(grid[0])
    if constraint_type == "fill_rate":
        sweep_opts = SolveOptions(
            time_limit_sec=base_opts.time_limit_sec,
            mip_gap=base_opts.mip_gap,
            min_fill_rate=initial_beta,
            min_joint_service_level=base_opts.min_joint_service_level,
            risk_aversion=base_opts.risk_aversion,
            cvar_alpha=base_opts.cvar_alpha,
            cvar_scenarios=base_opts.cvar_scenarios,
            cvar_seed=base_opts.cvar_seed,
        )
    else:
        sweep_opts = SolveOptions(
            time_limit_sec=base_opts.time_limit_sec,
            mip_gap=base_opts.mip_gap,
            min_fill_rate=base_opts.min_fill_rate,
            min_joint_service_level=initial_beta,
            risk_aversion=base_opts.risk_aversion,
            cvar_alpha=base_opts.cvar_alpha,
            cvar_scenarios=base_opts.cvar_scenarios,
            cvar_seed=base_opts.cvar_seed,
        )

    model = build_newsvendor_model(items, caps, sweep_opts)
    solver = _create_highs_solver(sweep_opts)

    item_ids = items["item_id"].tolist()
    prob = items["prob"].to_numpy(dtype=float)
    cu = items["underage_cost"].to_numpy(dtype=float)
    co = items["overage_cost"].to_numpy(dtype=float)

    rows: list[dict[str, object]] = []
    decision_cols: dict[float, list[float]] = {}

    for beta_val in grid:
        beta_f = float(beta_val)
        if constraint_type == "fill_rate":
            if hasattr(model, "beta_fill"):
                model.beta_fill.set_value(beta_f)
        else:
            if hasattr(model, "log_beta_joint"):
                model.log_beta_joint.set_value(math.log(beta_f))

        res = solver.solve(model)

        if res.best_feasible_objective is None:
            rows.append(
                {
                    "beta_target": beta_f,
                    "feasible": False,
                    "expected_cost": np.nan,
                    "expected_underage": np.nan,
                    "expected_overage": np.nan,
                    "items_stocked": 0,
                    "achieved_fill_rate": np.nan,
                    "achieved_joint_service_level": np.nan,
                    "stocked_items": "",
                }
            )
            decision_cols[beta_f] = [np.nan] * len(item_ids)
            continue

        res.solution_loader.load_vars()
        q_vec = np.array(
            [int(round(pyo.value(model.q[i]))) for i in item_ids], dtype=int
        )
        underage = float(np.sum(cu * prob * (1 - q_vec)))
        overage = float(np.sum(co * (1.0 - prob) * q_vec))
        fill_rate, joint_sl = _compute_achieved_service_levels(prob, q_vec)
        stocked_names = ", ".join(
            item_id for item_id, q_val in zip(item_ids, q_vec) if q_val == 1
        )

        rows.append(
            {
                "beta_target": beta_f,
                "feasible": True,
                "expected_cost": underage + overage,
                "expected_underage": underage,
                "expected_overage": overage,
                "items_stocked": int(np.sum(q_vec)),
                "achieved_fill_rate": np.nan if fill_rate is None else fill_rate,
                "achieved_joint_service_level": joint_sl,
                "stocked_items": stocked_names,
            }
        )
        decision_cols[beta_f] = [float(q_val) for q_val in q_vec]

    summary_df = pd.DataFrame(rows)
    decisions_df = pd.DataFrame(decision_cols, index=item_ids, dtype=float)
    decisions_df.index.name = "item_id"

    return ServiceLevelSweepResult(
        constraint_type=constraint_type,
        summary_df=summary_df,
        decisions_df=decisions_df,
    )


def run_risk_sweep(
    items_df: pd.DataFrame,
    capacities_df: pd.DataFrame,
    *,
    cvar_alpha: float = 0.95,
    num_points: int = 11,
    options: SolveOptions | None = None,
) -> RiskSweepResult:
    """Sweep Mean-CVaR risk aversion weight lambda in [0, 1] to trace the Pareto frontier.

    Reuses a single demand scenario set for optimization and a single high-precision
    scenario set for evaluation so the Risk-Return frontier is smooth and reproducible.
    """
    if num_points < 2:
        raise ValidationError("num_points for risk sweep must be at least 2.")
    if not math.isfinite(cvar_alpha) or cvar_alpha <= 0.0 or cvar_alpha >= 1.0:
        raise ValidationError(
            "CVaR tail confidence (alpha) must be strictly between 0 and 1."
        )

    base_opts = validate_options(options)
    sweep_opts = SolveOptions(
        time_limit_sec=base_opts.time_limit_sec,
        mip_gap=base_opts.mip_gap,
        min_fill_rate=base_opts.min_fill_rate,
        min_joint_service_level=base_opts.min_joint_service_level,
        compute_bottleneck_diagnostics=False,
        risk_aversion=0.0,
        cvar_alpha=float(cvar_alpha),
        cvar_scenarios=int(base_opts.cvar_scenarios),
        cvar_seed=int(base_opts.cvar_seed),
    )
    items, caps = validate_inputs(items_df, capacities_df, sweep_opts)

    grid = np.linspace(0.0, 1.0, int(num_points))
    active_lam = float(base_opts.risk_aversion)
    if not np.any(np.isclose(grid, active_lam, rtol=0.0, atol=1e-9)):
        grid = np.sort(np.append(grid, active_lam))

    item_ids = items["item_id"].tolist()
    prob = items["prob"].to_numpy(dtype=float)
    cu = items["underage_cost"].to_numpy(dtype=float)
    co = items["overage_cost"].to_numpy(dtype=float)

    opt_scenarios = generate_demand_scenarios(
        prob,
        n_scenarios=int(sweep_opts.cvar_scenarios),
        seed=int(sweep_opts.cvar_seed),
        exact_max_items=EXACT_OPT_MAX_ITEMS,
    )
    # Generate evaluation scenarios once so every point is compared on the same distribution
    eval_dummy = evaluate_plan_risk(
        items,
        np.zeros(len(items), dtype=float),
        float(cvar_alpha),
        seed=int(sweep_opts.cvar_seed),
    )
    eval_scenarios: DemandScenarios = eval_dummy["scenarios"]  # type: ignore[assignment]

    model = build_newsvendor_model(items, caps, sweep_opts, scenarios=opt_scenarios)
    solver = _create_highs_solver(sweep_opts)

    rows: list[dict[str, object]] = []
    decision_cols: dict[float, list[float]] = {}

    for lam_val in grid:
        lam_f = float(lam_val)
        model.risk_aversion.set_value(lam_f)
        res = solver.solve(model)

        if res.best_feasible_objective is None:
            rows.append(
                {
                    "risk_aversion": lam_f,
                    "feasible": False,
                    "expected_cost": np.nan,
                    "cvar_cost": np.nan,
                    "var_cost": np.nan,
                    "opt_cvar_cost": np.nan,
                    "cost_std": np.nan,
                    "composite_objective": np.nan,
                    "items_stocked": 0,
                    "stocked_items": "",
                }
            )
            decision_cols[lam_f] = [np.nan] * len(item_ids)
            continue

        res.solution_loader.load_vars()
        q_vec = np.array(
            [int(round(pyo.value(model.q[i]))) for i in item_ids], dtype=int
        )
        exp_cost = float(np.sum(cu * prob * (1 - q_vec) + co * (1.0 - prob) * q_vec))
        opt_losses = compute_scenario_losses(opt_scenarios, cu, co, q_vec)
        opt_metrics = compute_risk_metrics(
            opt_losses, opt_scenarios.weights, float(cvar_alpha)
        )
        opt_cvar = float(opt_metrics["cvar_cost"])
        eval_info = evaluate_plan_risk(
            items, q_vec, float(cvar_alpha), scenarios=eval_scenarios
        )
        comp_obj = (1.0 - lam_f) * exp_cost + lam_f * opt_cvar
        stocked_names = ", ".join(
            item_id for item_id, q_val in zip(item_ids, q_vec) if q_val == 1
        )
        rows.append(
            {
                "risk_aversion": lam_f,
                "feasible": True,
                "expected_cost": exp_cost,
                "cvar_cost": float(eval_info["cvar_cost"]),
                "var_cost": float(eval_info["var_cost"]),
                "opt_cvar_cost": opt_cvar,
                "cost_std": float(eval_info["std_cost"]),
                "composite_objective": float(comp_obj),
                "items_stocked": int(np.sum(q_vec)),
                "stocked_items": stocked_names,
            }
        )
        decision_cols[lam_f] = [float(q_val) for q_val in q_vec]

    summary_df = pd.DataFrame(rows)
    decisions_df = pd.DataFrame(decision_cols, index=item_ids, dtype=float)
    decisions_df.index.name = "item_id"

    return RiskSweepResult(
        cvar_alpha=float(cvar_alpha),
        eval_method=eval_scenarios.method,
        opt_method=opt_scenarios.method,
        opt_scenarios=opt_scenarios.n_scenarios,
        summary_df=summary_df,
        decisions_df=decisions_df,
    )
