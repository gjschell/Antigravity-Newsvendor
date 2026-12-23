"""Modular demand scenario generation and discrete portfolio risk (VaR / CVaR) helpers.

Separates scenario generation from the Pyomo MILP so independent Bernoulli
demand can later be replaced by correlated generators (e.g., Gaussian copula,
factor shocks, or empirical CSV scenarios) without modifying the optimization
or visualization layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

EXACT_OPT_MAX_ITEMS: Final[int] = 9       # 2^9 = 512 exact states for MILP optimization
EXACT_EVAL_MAX_ITEMS: Final[int] = 12     # 2^12 = 4,096 exact states for charts/evaluation
DEFAULT_EVAL_SCENARIOS: Final[int] = 20_000


@dataclass(frozen=True)
class DemandScenarios:
    """Weighted discrete demand realizations for multi-item Bernoulli portfolios."""

    demand_matrix: np.ndarray        # shape (S, n), float64 values in {0.0, 1.0}
    weights: np.ndarray              # shape (S,), float64 summing to 1.0
    method: str                      # "exact" | "monte_carlo"
    seed: int | None
    correlation_model: str = "independent"

    @property
    def n_scenarios(self) -> int:
        return int(len(self.weights))


def generate_demand_scenarios(
    probs: np.ndarray,
    *,
    n_scenarios: int = 500,
    seed: int = 42,
    exact_max_items: int = EXACT_OPT_MAX_ITEMS,
) -> DemandScenarios:
    """Generate independent Bernoulli demand scenarios (exact or stratified MC).

    For small catalogs (``n <= exact_max_items``), all ``2^n`` joint outcomes are
    enumerated with exact product probabilities (zero sampling error). For larger
    catalogs, deterministic Latin Hypercube stratified sampling (Common Random
    Numbers) keeps slider drags smooth and variance low.
    """
    probs_arr = np.asarray(probs, dtype=float)
    n = int(probs_arr.size)
    if n == 0:
        raise ValueError("Cannot generate demand scenarios for an empty item list.")

    if n <= int(exact_max_items):
        idx = np.arange(1 << n, dtype=np.uint32)[:, None]
        shifts = np.arange(n - 1, -1, -1, dtype=np.uint32)
        states = ((idx >> shifts) & 1).astype(np.float64)
        prob_grid = np.where(states == 1.0, probs_arr[None, :], 1.0 - probs_arr[None, :])
        weights = np.prod(prob_grid, axis=1)
        mask = weights > 0.0
        states = states[mask]
        weights = weights[mask]
        weights = weights / float(weights.sum())
        return DemandScenarios(
            demand_matrix=states,
            weights=weights,
            method="exact",
            seed=None,
            correlation_model="independent",
        )

    s_count = int(n_scenarios)
    if s_count < 1:
        raise ValueError("n_scenarios must be at least 1.")
    rng = np.random.default_rng(int(seed))
    demand_matrix = np.empty((s_count, n), dtype=np.float64)
    for col in range(n):
        perm = rng.permutation(s_count)
        u_col = (perm + rng.random(s_count)) / float(s_count)
        demand_matrix[:, col] = (u_col < probs_arr[col]).astype(np.float64)
    weights = np.full(s_count, 1.0 / float(s_count), dtype=np.float64)
    return DemandScenarios(
        demand_matrix=demand_matrix,
        weights=weights,
        method="monte_carlo",
        seed=int(seed),
        correlation_model="independent",
    )


def compute_scenario_losses(
    scenarios: DemandScenarios,
    cu: np.ndarray,
    co: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """Compute realized total portfolio cost for each demand scenario."""
    demand = scenarios.demand_matrix
    cu_arr = np.asarray(cu, dtype=float)
    co_arr = np.asarray(co, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    underage_vec = cu_arr * (1.0 - q_arr)
    overage_vec = co_arr * q_arr
    return (demand * underage_vec[None, :] + (1.0 - demand) * overage_vec[None, :]).sum(
        axis=1
    )


def compute_risk_metrics(
    losses: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> dict[str, float]:
    """Compute exact weighted discrete portfolio risk metrics (VaR, CVaR, Std Dev).

    Uses the Rockafellar-Uryasev discrete identity:
        CVaR_alpha = VaR_alpha + E[max(0, L - VaR_alpha)] / (1 - alpha)
    which properly splits probability mass when the quantile lands inside a jump.
    """
    loss_arr = np.asarray(losses, dtype=float)
    weight_arr = np.asarray(weights, dtype=float)
    alpha_f = float(alpha)

    order = np.argsort(loss_arr, kind="mergesort")
    ls = loss_arr[order]
    ws = weight_arr[order]
    ws = ws / float(ws.sum())

    mean_cost = float(np.sum(ws * ls))
    variance = max(0.0, float(np.sum(ws * (ls - mean_cost) ** 2)))
    std_cost = float(np.sqrt(variance))

    cdf = np.cumsum(ws)
    k = min(int(np.searchsorted(cdf, alpha_f - 1e-12, side="left")), len(ls) - 1)
    var_cost = float(ls[k])
    cvar_cost = float(
        var_cost + float(np.sum(ws * np.maximum(0.0, ls - var_cost))) / (1.0 - alpha_f)
    )

    return {
        "mean_cost": mean_cost,
        "std_cost": std_cost,
        "var_cost": var_cost,
        "cvar_cost": cvar_cost,
        "min_cost": float(ls[0]),
        "max_cost": float(ls[-1]),
        "max_cost_prob": float(np.sum(ws[ls >= ls[-1] - 1e-9])),
    }


def compute_component_cvar(
    scenarios: DemandScenarios,
    item_ids: list[str],
    cu: np.ndarray,
    co: np.ndarray,
    q: np.ndarray,
    alpha: float,
) -> list[dict[str, object]]:
    """Decompose portfolio CVaR_alpha into exact additive per-item contributions.

    Uses symmetric tail weights across tied scenarios at L_s == VaR_alpha so the
    resulting per-item contributions are invariant to tie ordering and sum exactly
    to portfolio CVaR_alpha.
    """
    demand = scenarios.demand_matrix
    cu_arr = np.asarray(cu, dtype=float)
    co_arr = np.asarray(co, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    item_losses = (
        demand * (cu_arr * (1.0 - q_arr))[None, :]
        + (1.0 - demand) * (co_arr * q_arr)[None, :]
    )
    losses = item_losses.sum(axis=1)
    ws = np.asarray(scenarios.weights, dtype=float)
    ws = ws / float(ws.sum())

    metrics = compute_risk_metrics(losses, ws, float(alpha))
    var_val = float(metrics["var_cost"])
    cvar_val = float(metrics["cvar_cost"])

    above = losses > var_val + 1e-9
    equal = np.abs(losses - var_val) <= 1e-9
    w_above = float(np.sum(ws[above]))
    w_equal = float(np.sum(ws[equal]))
    tail_mass = 1.0 - float(alpha)
    w_rem = max(0.0, tail_mass - w_above)

    tail_w = np.zeros_like(ws)
    tail_w[above] = ws[above] / tail_mass
    if w_equal > 0.0 and w_rem > 0.0:
        tail_w[equal] = (ws[equal] / w_equal) * (w_rem / tail_mass)

    item_expected = ws @ item_losses
    contribs = tail_w @ item_losses
    drivers: list[dict[str, object]] = []
    for idx, item_id in enumerate(item_ids):
        q_int = int(round(float(q_arr[idx])))
        c_val = float(contribs[idx])
        e_val = float(item_expected[idx])
        drivers.append(
            {
                "item_id": str(item_id),
                "expected_cost_contrib": e_val,
                "tail_cost_contrib": c_val,
                "tail_exposure_contrib": c_val - e_val,
                "tail_cost_share": (c_val / cvar_val if cvar_val > 1e-12 else 0.0),
                "optimal_q": q_int,
                "risk_type": "overage" if q_int == 1 else "underage",
            }
        )
    drivers.sort(key=lambda d: float(d["tail_cost_contrib"]), reverse=True)
    return drivers


def evaluate_plan_risk(
    items_df: pd.DataFrame,
    q: np.ndarray,
    alpha: float,
    *,
    eval_scenarios: int = DEFAULT_EVAL_SCENARIOS,
    seed: int = 42,
    scenarios: DemandScenarios | None = None,
) -> dict[str, object]:
    """Evaluate realized cost distribution and risk metrics for a stocking plan."""
    probs = items_df["prob"].to_numpy(dtype=float)
    cu = items_df["underage_cost"].to_numpy(dtype=float)
    co = items_df["overage_cost"].to_numpy(dtype=float)
    item_ids = items_df["item_id"].astype(str).tolist()

    if scenarios is None:
        scenarios = generate_demand_scenarios(
            probs,
            n_scenarios=int(eval_scenarios),
            seed=int(seed) + 100_000,
            exact_max_items=EXACT_EVAL_MAX_ITEMS,
        )

    losses = compute_scenario_losses(scenarios, cu, co, q)
    metrics = compute_risk_metrics(losses, scenarios.weights, float(alpha))
    drivers = compute_component_cvar(
        scenarios, item_ids, cu, co, q, float(alpha)
    )
    out: dict[str, object] = dict(metrics)
    out.update(
        {
            "losses": losses,
            "weights": scenarios.weights,
            "method": scenarios.method,
            "n_scenarios": scenarios.n_scenarios,
            "scenarios": scenarios,
            "item_risk_drivers": drivers,
        }
    )
    return out
