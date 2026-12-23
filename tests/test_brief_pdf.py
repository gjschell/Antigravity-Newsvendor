"""Unit tests for the ReportLab PDF Executive Brief generator and modal preview UI."""

from __future__ import annotations

import base64
import re
import zlib

import numpy as np
import pandas as pd

import app
from newsvendor import (
    SolveOptions,
    build_executive_brief_pdf,
    default_capacities_df,
    default_items_df,
    solve_newsvendor,
)


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Decompress ReportLab streams (FlateDecode / ASCII85Decode) for text assertions."""
    chunks: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, flags=re.DOTALL):
        raw = match.group(1).strip()
        if raw.endswith(b"~>"):
            try:
                raw = base64.a85decode(raw, adobe=True)
            except ValueError:
                pass
        try:
            dec = zlib.decompress(raw)
        except zlib.error:
            dec = raw
        chunks.append(
            dec.decode("latin-1", errors="ignore")
            .replace(r"\(", "(")
            .replace(r"\)", ")")
            .replace(r"\\", "\\")
        )
    return "\n".join(chunks)


def _count_pdf_pages(pdf_bytes: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))


def test_default_pdf_has_required_sections_and_no_raw_underscores():
    items = default_items_df()
    caps = default_capacities_df()
    res = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.0))

    pdf_bytes = build_executive_brief_pdf(
        res,
        options=SolveOptions(risk_aversion=0.0),
        generated_at="2026-12-22 16:30 UTC",
    )

    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes[-64:]
    assert len(pdf_bytes) > 5_000
    assert _count_pdf_pages(pdf_bytes) >= 2

    text = _extract_pdf_text(pdf_bytes)
    for expected in (
        "Stocking Decision Executive Brief",
        "Stocking Plan",
        "Capacity & Bottleneck Analysis",
        "Demand Risk Analysis",
        "Executive Cost Bridge",
        "Cost-Focused (lambda = 0.00)",
    ):
        assert expected in text, f"Missing expected section/heading in PDF: {expected}"

    for raw_col in ("weight_kg", "volume_l", "budget_usd"):
        assert raw_col not in text, f"Raw resource identifier leaked into PDF: {raw_col}"


def test_risk_averse_pdf_with_baseline_and_service_level_target():
    items = default_items_df()
    caps = default_capacities_df()
    r0 = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.0))
    opts = SolveOptions(risk_aversion=0.70, cvar_alpha=0.95, min_fill_rate=0.55)
    r1 = solve_newsvendor(items, caps, opts)
    assert r1.total_expected_cost is not None

    pdf_bytes = build_executive_brief_pdf(
        r1,
        base_res=r0,
        options=opts,
        baseline_label="Cost-Focused Baseline",
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes[-64:]

    text = _extract_pdf_text(pdf_bytes)
    assert "Protective" in text
    assert "Cost-Focused Baseline" in text
    assert "Top Tail-Risk Exposure Drivers" in text
    assert "Fill Rate" in text
    assert "55%" in text


def test_infeasible_and_none_produce_valid_one_page_pdf():
    pdf_none = build_executive_brief_pdf(None)
    assert pdf_none.startswith(b"%PDF-")
    assert _count_pdf_pages(pdf_none) == 1
    assert "No Feasible Stocking Plan Available" in _extract_pdf_text(pdf_none)

    items = default_items_df()
    caps = default_capacities_df()
    opts = SolveOptions(min_joint_service_level=0.99)
    infeas = solve_newsvendor(items, caps, opts)
    assert infeas.status == "infeasible"

    pdf_infeas = build_executive_brief_pdf(infeas, options=opts)
    assert pdf_infeas.startswith(b"%PDF-")
    assert _count_pdf_pages(pdf_infeas) == 1
    text = _extract_pdf_text(pdf_infeas)
    assert "No Feasible Stocking Plan Available" in text
    assert "Joint SL" in text


def test_special_xml_chars_and_degenerate_demand_edge_cases():
    items = pd.DataFrame(
        [
            {"item_id": "R&D_Kit<1>", "prob": 1.0, "underage_cost": 100.0, "overage_cost": 20.0, "box_&_wt": 2.0},
            {"item_id": "Item>2_Special", "prob": 1.0, "underage_cost": 80.0, "overage_cost": 10.0, "box_&_wt": 3.0},
            {"item_id": "Zero_Demand", "prob": 0.0, "underage_cost": 50.0, "overage_cost": 15.0, "box_&_wt": 1.0},
        ]
    )
    caps = pd.DataFrame([{"resource": "box_&_wt", "limit": 20.0, "unit": "kg"}])
    res = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.0))

    pdf_bytes = build_executive_brief_pdf(res)
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes[-64:]
    text = _extract_pdf_text(pdf_bytes)
    assert "No Active Capacity Bottlenecks" in text
    assert "box_&_wt" not in text


def test_joint_bottleneck_callout_renders():
    items = default_items_df()
    caps = default_capacities_df()
    res = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.0))
    # Simulate a pure co-limiting joint bottleneck state
    res.capacity_results = res.capacity_results.copy()
    res.capacity_results["bottleneck_status"] = ["Co-Limiting", "Co-Limiting", "Non-Binding"]
    res.capacity_results["is_bottleneck"] = [True, True, False]
    res.capacity_results["relax_cost_savings"] = [0.0, 0.0, 0.0]

    pdf_bytes = build_executive_brief_pdf(res)
    assert pdf_bytes.startswith(b"%PDF-")
    text = _extract_pdf_text(pdf_bytes)
    assert "Joint / Co-Limiting Bottleneck" in text


def test_large_catalog_truncates_gracefully():
    rng = np.random.default_rng(7)
    n = 80
    items = pd.DataFrame(
        {
            "item_id": [f"SKU-{i:03d}" for i in range(1, n + 1)],
            "prob": np.round(rng.uniform(0.2, 0.9, size=n), 2),
            "underage_cost": np.round(rng.uniform(20.0, 150.0, size=n), 2),
            "overage_cost": np.round(rng.uniform(5.0, 60.0, size=n), 2),
            "budget_usd": np.round(rng.uniform(10.0, 80.0, size=n), 1),
        }
    )
    caps = pd.DataFrame([{"resource": "budget_usd", "limit": 1200.0, "unit": "USD"}])
    res = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.0, cvar_scenarios=100))

    pdf_bytes = build_executive_brief_pdf(res)
    assert pdf_bytes.startswith(b"%PDF-")
    text = _extract_pdf_text(pdf_bytes)
    assert "omitted for readability" in text
    assert f"Total ({n} SKUs)" in text


def test_executive_brief_preview_ui_contains_all_sections():
    items = default_items_df()
    caps = default_capacities_df()
    r0 = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.0))
    r1 = solve_newsvendor(items, caps, SolveOptions(risk_aversion=0.40))

    html = str(app._build_executive_brief_preview_ui(r1, base_res=r0, options=SolveOptions(risk_aversion=0.40)))
    for marker in (
        "1. Stocking Plan",
        "2. Bottlenecks &amp; Next Action",
        "3. Demand Risk Analysis",
        "vs. Pinned Baseline",
        'id="exec_brief_text"',
    ):
        assert marker in html, f"Missing marker in preview UI: {marker}"

    empty_html = str(app._build_executive_brief_preview_ui(None))
    assert "No Feasible Stocking Plan" in empty_html
