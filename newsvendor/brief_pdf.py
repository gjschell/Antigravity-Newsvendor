"""Boardroom-ready PDF Executive Brief generator for the Binary Newsvendor Optimizer.

Generates a self-contained, multi-page vector PDF using ReportLab (pure Python,
zero external font or browser dependencies — safe for Windows and air-gapped
Linux Posit Connect deployments).
"""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import math
from typing import Any
from xml.sax.saxutils import escape as _xml_escape_raw

import numpy as np
import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .models import SolveOptions, SolveResult

# ---------------------------------------------------------------------------
# Color palette (aligned with app.py)
# ---------------------------------------------------------------------------
HEX_NAVY = "#0f172a"
HEX_NAVY_LIGHT = "#1e293b"
HEX_PRIMARY = "#2563eb"
HEX_PRIMARY_SOFT = "#eff6ff"
HEX_PRIMARY_BORDER = "#bfdbfe"
HEX_STOCKED = "#059669"
HEX_STOCKED_SOFT = "#ecfdf5"
HEX_BLOCKED = "#d97706"
HEX_BLOCKED_SOFT = "#fffbeb"
HEX_DANGER = "#dc2626"
HEX_DANGER_SOFT = "#fef2f2"
HEX_HIST_BLUE = "#3b82f6"
HEX_HIST_TAIL = "#ef4444"
HEX_SLATE = "#64748b"
HEX_SLATE_MUTED = "#94a3b8"
HEX_SLATE_DARK = "#334155"
HEX_TEXT = "#0f172a"
HEX_BORDER = "#e2e8f0"
HEX_ZEBRA = "#f8fafc"

C_NAVY = colors.HexColor(HEX_NAVY)
C_PRIMARY = colors.HexColor(HEX_PRIMARY)
C_PRIMARY_SOFT = colors.HexColor(HEX_PRIMARY_SOFT)
C_PRIMARY_BORDER = colors.HexColor(HEX_PRIMARY_BORDER)
C_STOCKED = colors.HexColor(HEX_STOCKED)
C_STOCKED_SOFT = colors.HexColor(HEX_STOCKED_SOFT)
C_BLOCKED = colors.HexColor(HEX_BLOCKED)
C_BLOCKED_SOFT = colors.HexColor(HEX_BLOCKED_SOFT)
C_DANGER = colors.HexColor(HEX_DANGER)
C_DANGER_SOFT = colors.HexColor(HEX_DANGER_SOFT)
C_HIST_BLUE = colors.HexColor(HEX_HIST_BLUE)
C_HIST_TAIL = colors.HexColor(HEX_HIST_TAIL)
C_SLATE = colors.HexColor(HEX_SLATE)
C_SLATE_MUTED = colors.HexColor(HEX_SLATE_MUTED)
C_SLATE_DARK = colors.HexColor(HEX_SLATE_DARK)
C_TEXT = colors.HexColor(HEX_TEXT)
C_BORDER = colors.HexColor(HEX_BORDER)
C_ZEBRA = colors.HexColor(HEX_ZEBRA)
C_WHITE = colors.white

# ---------------------------------------------------------------------------
# Page geometry
# ---------------------------------------------------------------------------
PAGE_W, PAGE_H = letter
MARGIN_L = 0.55 * inch
MARGIN_R = 0.55 * inch
MARGIN_T = 0.62 * inch
MARGIN_B = 0.55 * inch
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R  # 7.4 in = 532.8 pt

MAX_DECISION_ROWS = 60
MAX_UTIL_CHART_RESOURCES = 12

# ---------------------------------------------------------------------------
# Typography & text sanitization helpers (WinAnsi / XML safe, zero underscores)
# ---------------------------------------------------------------------------
_UNICODE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\u2212", "-"),   # minus sign
    ("\u2013", "-"),   # en dash
    ("\u2014", "-"),   # em dash
    ("\u2192", "->"),  # right arrow
    ("\u2190", "<-"),  # left arrow
    ("\u2265", ">="),  # >=
    ("\u2264", "<="),  # <=
    ("\u03bb", "lambda"),
    ("\u03b1", "alpha"),
    ("\u03b2", "beta"),
    ("\u221e", "inf"),
    ("\u00b7", "|"),   # middle dot (use pipe/bullet safely; cp1252 also supports ·)
    ("\u2022", "-"),
    ("\u00a0", " "),
    ("\u2018", "'"),
    ("\u2019", "'"),
    ("\u201c", '"'),
    ("\u201d", '"'),
)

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
    "cvar": "CVaR",
    "var": "VaR",
    "roi": "ROI",
}

_POSTURE_CHOICES: tuple[tuple[str, float, str], ...] = (
    ("cost_focused", 0.00, "Cost-Focused"),
    ("balanced", 0.40, "Balanced"),
    ("protective", 0.70, "Protective"),
    ("max_protection", 0.90, "Max Protection"),
)


def _pdf_safe(text: object) -> str:
    """Normalize text for built-in PDF Helvetica (WinAnsi / cp1252) encoding."""
    if text is None:
        return ""
    s = str(text)
    for src, dst in _UNICODE_REPLACEMENTS:
        if src == "\u00b7":
            continue  # middle dot is valid cp1252
        s = s.replace(src, dst)
    return s.encode("cp1252", errors="replace").decode("cp1252")


def _xe(text: object) -> str:
    """Sanitize for PDF encoding and escape XML entities for ReportLab Paragraph."""
    return _xml_escape_raw(_pdf_safe(text))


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
    """Convert 'weight_kg' -> 'Weight' or 'Weight (kg)' with zero underscores."""
    raw_str = str(raw).strip()
    unit_str = "" if unit is None or pd.isna(unit) else str(unit).strip()
    tokens = [t for t in raw_str.replace("_", " ").split() if t]
    if not tokens:
        return raw_str
    if unit_str and len(tokens) >= 2 and tokens[-1].lower() == unit_str.lower():
        tokens = tokens[:-1]
    label = " ".join(_pretty_token(t) for t in tokens)
    if include_unit and unit_str:
        return f"{label} ({unit_str})"
    return label


def _pretty_item_label(raw: object) -> str:
    return " ".join(str(raw).replace("_", " ").split())


def _pretty_blocking_list(raw: object, unit_map: dict[str, str] | None = None) -> str:
    text = "" if raw is None or pd.isna(raw) else str(raw).strip()
    if not text:
        return "-"
    umap = unit_map or {}
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        return "-"
    return ", ".join(
        _pretty_resource_label(p, umap.get(p, ""), include_unit=False) for p in parts
    )


def _format_plan_swap(added_raw: object, removed_raw: object) -> str:
    added = [_pretty_item_label(p) for p in str(added_raw or "").split(",") if p.strip()]
    removed = [_pretty_item_label(p) for p in str(removed_raw or "").split(",") if p.strip()]
    if added and removed:
        return f"Swap {', '.join(removed)} -> {', '.join(added)}"
    if added:
        return f"Add {', '.join(added)}"
    if removed:
        return f"Drop {', '.join(removed)}"
    return "No SKU swap"


def _posture_display_name(lam: float) -> str:
    for _, val, label in _POSTURE_CHOICES:
        if abs(float(lam) - val) < 1e-4:
            return label
    return f"Custom (lambda = {float(lam):.2f})"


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


def _fmt_currency(value: float | None, *, decimals: int = 2) -> str:
    if value is None or pd.isna(value) or not math.isfinite(float(value)):
        return "-"
    v = float(value)
    if v < 0:
        return f"-${abs(v):,.{decimals}f}"
    return f"${v:,.{decimals}f}"


def _fmt_currency_compact(value: float | None) -> str:
    if value is None or pd.isna(value) or not math.isfinite(float(value)):
        return "-"
    v = float(value)
    abs_v = abs(v)
    sign = "-" if v < 0 else ""
    if abs_v >= 1_000_000:
        return f"{sign}${abs_v / 1_000_000:.2f}M"
    if abs_v >= 10_000:
        return f"{sign}${abs_v / 1_000:.1f}K"
    return f"{sign}${abs_v:,.0f}"


def _fmt_signed_currency(value: float) -> str:
    if not math.isfinite(value):
        return "-"
    if abs(value) < 0.005:
        return "$0.00"
    sign = "+" if value > 0 else "-"
    return f"{sign}${abs(value):,.2f}"


def _fmt_pct(value: float | None, decimals: int = 1) -> str:
    if value is None or pd.isna(value) or not math.isfinite(float(value)):
        return "-"
    return f"{float(value):.{decimals}f}%"


def _resource_unit_map(cap_df: pd.DataFrame) -> dict[str, str]:
    if cap_df.empty or "resource" not in cap_df.columns:
        return {}
    units = cap_df["unit"] if "unit" in cap_df.columns else [""] * len(cap_df)
    return {
        str(r).strip(): ("" if pd.isna(u) else str(u).strip())
        for r, u in zip(cap_df["resource"], units)
    }


def _truncate_str(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max(0, max_len - 3)].rstrip() + "..."


# ---------------------------------------------------------------------------
# Paragraph styles
# ---------------------------------------------------------------------------
def _make_styles() -> dict[str, ParagraphStyle]:
    return {
        "banner_eyebrow": ParagraphStyle(
            "banner_eyebrow",
            fontName="Helvetica-Bold",
            fontSize=7.2,
            leading=9.5,
            textColor=colors.HexColor("#93c5fd"),
            spaceAfter=2,
        ),
        "banner_title": ParagraphStyle(
            "banner_title",
            fontName="Helvetica-Bold",
            fontSize=17.5,
            leading=21.5,
            textColor=C_WHITE,
            spaceAfter=4,
        ),
        "banner_sub": ParagraphStyle(
            "banner_sub",
            fontName="Helvetica",
            fontSize=8.3,
            leading=11.5,
            textColor=colors.HexColor("#cbd5e1"),
        ),
        "banner_meta": ParagraphStyle(
            "banner_meta",
            fontName="Helvetica",
            fontSize=7.4,
            leading=10.5,
            textColor=colors.HexColor("#94a3b8"),
            alignment=TA_RIGHT,
        ),
        "section_num": ParagraphStyle(
            "section_num",
            fontName="Helvetica-Bold",
            fontSize=7.2,
            leading=9,
            textColor=C_PRIMARY,
            spaceBefore=0,
            spaceAfter=1,
        ),
        "section_title": ParagraphStyle(
            "section_title",
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=15.5,
            textColor=C_TEXT,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "body",
            fontName="Helvetica",
            fontSize=8.3,
            leading=11.8,
            textColor=C_SLATE_DARK,
            spaceAfter=5,
        ),
        "body_small": ParagraphStyle(
            "body_small",
            fontName="Helvetica",
            fontSize=7.5,
            leading=10.3,
            textColor=C_SLATE,
            spaceAfter=3,
        ),
        "callout_title": ParagraphStyle(
            "callout_title",
            fontName="Helvetica-Bold",
            fontSize=8.4,
            leading=11,
            textColor=C_TEXT,
            spaceAfter=2,
        ),
        "callout_body": ParagraphStyle(
            "callout_body",
            fontName="Helvetica",
            fontSize=8.0,
            leading=11.2,
            textColor=C_SLATE_DARK,
        ),
        "kpi_label": ParagraphStyle(
            "kpi_label",
            fontName="Helvetica-Bold",
            fontSize=6.8,
            leading=8.5,
            textColor=C_SLATE,
            spaceAfter=3,
        ),
        "kpi_value": ParagraphStyle(
            "kpi_value",
            fontName="Helvetica-Bold",
            fontSize=14.2,
            leading=17.0,
            textColor=C_TEXT,
            spaceAfter=2,
        ),
        "kpi_sub": ParagraphStyle(
            "kpi_sub",
            fontName="Helvetica",
            fontSize=6.9,
            leading=9.2,
            textColor=C_SLATE,
        ),
        "tbl_hdr": ParagraphStyle(
            "tbl_hdr",
            fontName="Helvetica-Bold",
            fontSize=6.8,
            leading=8.6,
            textColor=C_WHITE,
            alignment=TA_LEFT,
        ),
        "tbl_hdr_r": ParagraphStyle(
            "tbl_hdr_r",
            fontName="Helvetica-Bold",
            fontSize=6.8,
            leading=8.6,
            textColor=C_WHITE,
            alignment=TA_RIGHT,
        ),
        "tbl_hdr_c": ParagraphStyle(
            "tbl_hdr_c",
            fontName="Helvetica-Bold",
            fontSize=6.8,
            leading=8.6,
            textColor=C_WHITE,
            alignment=TA_CENTER,
        ),
        "tbl_cell": ParagraphStyle(
            "tbl_cell",
            fontName="Helvetica",
            fontSize=6.9,
            leading=8.8,
            textColor=C_TEXT,
            alignment=TA_LEFT,
        ),
        "tbl_cell_r": ParagraphStyle(
            "tbl_cell_r",
            fontName="Helvetica",
            fontSize=6.9,
            leading=8.8,
            textColor=C_TEXT,
            alignment=TA_RIGHT,
        ),
        "tbl_cell_c": ParagraphStyle(
            "tbl_cell_c",
            fontName="Helvetica-Bold",
            fontSize=6.6,
            leading=8.5,
            textColor=C_TEXT,
            alignment=TA_CENTER,
        ),
        "tbl_bold": ParagraphStyle(
            "tbl_bold",
            fontName="Helvetica-Bold",
            fontSize=6.9,
            leading=8.8,
            textColor=C_TEXT,
            alignment=TA_LEFT,
        ),
        "tbl_bold_r": ParagraphStyle(
            "tbl_bold_r",
            fontName="Helvetica-Bold",
            fontSize=6.9,
            leading=8.8,
            textColor=C_TEXT,
            alignment=TA_RIGHT,
        ),
        "chart_title": ParagraphStyle(
            "chart_title",
            fontName="Helvetica-Bold",
            fontSize=8.0,
            leading=10.5,
            textColor=C_SLATE_DARK,
            spaceBefore=2,
            spaceAfter=2,
        ),
        "footnote": ParagraphStyle(
            "footnote",
            fontName="Helvetica-Oblique",
            fontSize=6.9,
            leading=9.2,
            textColor=C_SLATE,
            spaceBefore=3,
        ),
    }


# ---------------------------------------------------------------------------
# Running Header / Footer Canvas (two-pass for Page X of Y)
# ---------------------------------------------------------------------------
class _NumberedCanvas(rl_canvas.Canvas):
    def __init__(self, *args: Any, header_right: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._header_right = _pdf_safe(header_right)

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        page_num = self._pageNumber
        self.saveState()

        # Slim running header on pages 2+
        if page_num > 1:
            hy = PAGE_H - 0.36 * inch
            self.setStrokeColor(C_BORDER)
            self.setLineWidth(0.6)
            self.line(MARGIN_L, hy - 5, PAGE_W - MARGIN_R, hy - 5)
            self.setFont("Helvetica-Bold", 7.2)
            self.setFillColor(C_SLATE_DARK)
            self.drawString(MARGIN_L, hy, "Stocking Decision Executive Brief")
            if self._header_right:
                self.setFont("Helvetica", 7.0)
                self.setFillColor(C_SLATE)
                self.drawRightString(PAGE_W - MARGIN_R, hy, self._header_right)

        # Running footer on every page
        fy = 0.32 * inch
        self.setStrokeColor(C_BORDER)
        self.setLineWidth(0.6)
        self.line(MARGIN_L, fy + 10, PAGE_W - MARGIN_R, fy + 10)
        self.setFont("Helvetica", 7.0)
        self.setFillColor(C_SLATE)
        self.drawString(MARGIN_L, fy, "Binary Newsvendor Optimizer  ·  Pyomo + HiGHS")
        self.drawRightString(PAGE_W - MARGIN_R, fy, f"Page {page_num} of {total_pages}")
        self.restoreState()


# ---------------------------------------------------------------------------
# Vector Graphic Builders
# ---------------------------------------------------------------------------
def _build_cost_bridge_drawing(res: SolveResult) -> Drawing:
    """Horizontal vector comparison: Do-Nothing vs. Optimal Plan (Floor + Gap)."""
    width = CONTENT_W
    height = 1.18 * inch
    d = Drawing(width, height)

    # Outer card background
    d.add(
        Rect(
            0,
            0,
            width,
            height,
            rx=4,
            ry=4,
            fillColor=C_ZEBRA,
            strokeColor=C_BORDER,
            strokeWidth=0.6,
        )
    )

    do_nothing = max(0.0, float(res.baseline_do_nothing_cost or 0.0))
    uncon = max(0.0, float(res.unconstrained_expected_cost or 0.0))
    exp_cost = max(0.0, float(res.total_expected_cost or 0.0))
    gap = max(0.0, exp_cost - uncon)
    avoided = max(0.0, do_nothing - exp_cost)
    avoided_pct = (100.0 * avoided / do_nothing) if do_nothing > 1e-6 else 0.0
    gap_label = "Constraint & Risk Gap" if res.risk_aversion > 0.0 else "Constraint Gap"

    # Title line
    d.add(
        String(
            12,
            height - 15,
            "Executive Cost Bridge: Do-Nothing Baseline vs. Optimal Stocking Plan",
            fontName="Helvetica-Bold",
            fontSize=7.8,
            fillColor=C_SLATE_DARK,
        )
    )
    d.add(
        String(
            width - 12,
            height - 15,
            _pdf_safe(f"Expected Cost Avoided: {_fmt_currency(avoided)} ({avoided_pct:.1f}%)"),
            fontName="Helvetica-Bold",
            fontSize=7.5,
            fillColor=C_STOCKED,
            textAnchor="end",
        )
    )

    max_val = max(do_nothing, uncon + gap, exp_cost, 1.0)
    label_x = 12
    bar_x = 126
    bar_max_w = width - bar_x - 102
    bar_h = 16

    # Row 1: Do-Nothing Cost
    y1 = height - 42
    d.add(
        String(
            label_x,
            y1 + 4.5,
            "Do-Nothing Cost",
            fontName="Helvetica-Bold",
            fontSize=7.4,
            fillColor=C_SLATE_DARK,
        )
    )
    d.add(Rect(bar_x, y1, bar_max_w, bar_h, rx=2, ry=2, fillColor=C_BORDER, strokeColor=None))
    w_dn = bar_max_w * (do_nothing / max_val)
    if w_dn > 0.5:
        d.add(Rect(bar_x, y1, w_dn, bar_h, rx=2, ry=2, fillColor=C_SLATE_MUTED, strokeColor=None))
    d.add(
        String(
            bar_x + bar_max_w + 8,
            y1 + 4.5,
            _pdf_safe(_fmt_currency(do_nothing)),
            fontName="Helvetica-Bold",
            fontSize=7.5,
            fillColor=C_SLATE_DARK,
        )
    )

    # Row 2: Optimal Plan (stacked Unconstrained Floor + Gap)
    y2 = height - 65
    d.add(
        String(
            label_x,
            y2 + 4.5,
            "Optimal Plan Cost",
            fontName="Helvetica-Bold",
            fontSize=7.4,
            fillColor=C_TEXT,
        )
    )
    d.add(Rect(bar_x, y2, bar_max_w, bar_h, rx=2, ry=2, fillColor=C_BORDER, strokeColor=None))
    w_uncon = bar_max_w * (min(uncon, exp_cost) / max_val)
    w_gap = bar_max_w * (gap / max_val)
    if w_uncon > 0.5:
        d.add(Rect(bar_x, y2, w_uncon, bar_h, rx=0, ry=0, fillColor=C_STOCKED, strokeColor=None))
    if w_gap > 0.5:
        d.add(
            Rect(
                bar_x + w_uncon,
                y2,
                w_gap,
                bar_h,
                rx=0,
                ry=0,
                fillColor=C_BLOCKED,
                strokeColor=None,
            )
        )
    d.add(
        String(
            bar_x + bar_max_w + 8,
            y2 + 4.5,
            _pdf_safe(_fmt_currency(exp_cost)),
            fontName="Helvetica-Bold",
            fontSize=7.5,
            fillColor=C_PRIMARY,
        )
    )

    # Inline legend
    ly = 7.5
    legend_items = [
        (C_SLATE_MUTED, f"Do-Nothing: {_fmt_currency(do_nothing)}"),
        (C_STOCKED, f"Unconstrained Floor: {_fmt_currency(uncon)}"),
        (C_BLOCKED, f"{gap_label}: +{_fmt_currency(gap)}"),
    ]
    lx = bar_x
    for color_swatch, text in legend_items:
        d.add(Rect(lx, ly - 1, 7, 7, fillColor=color_swatch, strokeColor=None))
        d.add(
            String(
                lx + 10,
                ly,
                _pdf_safe(text),
                fontName="Helvetica",
                fontSize=6.8,
                fillColor=C_SLATE,
            )
        )
        lx += 10 + max(108, len(text) * 3.55 + 18)

    return d


def _build_utilization_drawing(cap_df: pd.DataFrame) -> Drawing | None:
    """Horizontal vector bar chart of capacity utilization colored by bottleneck status."""
    if cap_df.empty:
        return None
    df = cap_df.head(MAX_UTIL_CHART_RESOURCES).copy()
    n = len(df)
    row_h = 16.5
    pad_top = 22.0
    pad_bot = 10.0
    height = pad_top + n * row_h + pad_bot
    width = CONTENT_W
    d = Drawing(width, height)

    d.add(
        Rect(
            0,
            0,
            width,
            height,
            rx=4,
            ry=4,
            fillColor=C_ZEBRA,
            strokeColor=C_BORDER,
            strokeWidth=0.6,
        )
    )
    d.add(
        String(
            12,
            height - 15,
            "Capacity Utilization by Resource",
            fontName="Helvetica-Bold",
            fontSize=7.8,
            fillColor=C_SLATE_DARK,
        )
    )

    # Compact legend top-right
    leg_items = [
        (C_DANGER, "Active Bottleneck"),
        (C_BLOCKED, "Co-Limiting"),
        (C_PRIMARY, "Within Limit"),
    ]
    lx = width - 12
    for swatch, lbl in reversed(leg_items):
        est_w = len(lbl) * 3.5 + 10
        lx -= est_w
        d.add(String(lx + 10, height - 14.5, lbl, fontName="Helvetica", fontSize=6.4, fillColor=C_SLATE))
        d.add(Rect(lx, height - 15.2, 6.5, 6.5, fillColor=swatch, strokeColor=None))
        lx -= 10

    label_x = 12
    bar_x = 132
    bar_max_w = width - bar_x - 146
    bar_h = 11.5

    for idx, (_, row) in enumerate(df.iterrows()):
        y = height - pad_top - (idx + 1) * row_h + 4.5
        res_name = _pretty_resource_label(str(row["resource"]), str(row.get("unit", "")), include_unit=False)
        unit = "" if pd.isna(row.get("unit")) else str(row.get("unit")).strip()
        used = float(row.get("used", 0.0)) if pd.notna(row.get("used")) else 0.0
        lim = float(row.get("limit", 0.0)) if pd.notna(row.get("limit")) else 0.0
        util = float(row.get("utilization_pct", 0.0)) if pd.notna(row.get("utilization_pct")) else 0.0
        status = str(row.get("bottleneck_status", ""))

        if status == "Active Bottleneck":
            fill_c = C_DANGER
        elif status == "Co-Limiting":
            fill_c = C_BLOCKED
        else:
            fill_c = C_PRIMARY

        d.add(
            String(
                label_x,
                y + 2.5,
                _pdf_safe(_truncate_str(res_name, 22)),
                fontName="Helvetica-Bold",
                fontSize=7.2,
                fillColor=C_TEXT,
            )
        )
        # Background track
        d.add(Rect(bar_x, y, bar_max_w, bar_h, rx=2, ry=2, fillColor=C_BORDER, strokeColor=None))
        # Filled portion (clamped to 100%)
        pct_clamped = max(0.0, min(100.0, util))
        fill_w = bar_max_w * (pct_clamped / 100.0)
        if fill_w > 0.5:
            d.add(Rect(bar_x, y, fill_w, bar_h, rx=2, ry=2, fillColor=fill_c, strokeColor=None))
        # Value label
        unit_suffix = f" {unit}" if unit else ""
        val_txt = f"{used:,.1f} / {lim:,.1f}{unit_suffix}  ({util:.1f}%)"
        d.add(
            String(
                bar_x + bar_max_w + 8,
                y + 2.5,
                _pdf_safe(val_txt),
                fontName="Helvetica",
                fontSize=6.9,
                fillColor=C_SLATE_DARK,
            )
        )

    return d


def _build_cost_histogram_drawing(res: SolveResult) -> Drawing | None:
    """Weighted realized cost distribution histogram with VaR tail shading & markers."""
    if (
        res.realized_losses is None
        or res.realized_weights is None
        or len(res.realized_losses) == 0
    ):
        return None

    losses = np.asarray(res.realized_losses, dtype=float)
    weights = np.asarray(res.realized_weights, dtype=float)
    w_sum = float(weights.sum())
    if w_sum <= 0.0 or not np.isfinite(losses).all():
        return None
    weights = weights / w_sum

    width = CONTENT_W
    height = 1.56 * inch
    d = Drawing(width, height)
    d.add(
        Rect(
            0,
            0,
            width,
            height,
            rx=4,
            ry=4,
            fillColor=C_ZEBRA,
            strokeColor=C_BORDER,
            strokeWidth=0.6,
        )
    )

    eval_lbl = "Exact Distribution" if res.risk_eval_method == "exact" else f"Monte Carlo (S={res.risk_eval_scenarios:,})"
    d.add(
        String(
            12,
            height - 15,
            _pdf_safe(f"Realized Portfolio Cost Distribution  |  {eval_lbl}"),
            fontName="Helvetica-Bold",
            fontSize=7.8,
            fillColor=C_SLATE_DARK,
        )
    )

    # Legend top-right
    leg_x = width - 12
    for swatch, lbl in (
        (C_HIST_TAIL, f"Worst {100.0 * (1.0 - res.cvar_alpha):.0f}% Tail (>= VaR)"),
        (C_HIST_BLUE, "Typical Outcomes (< VaR)"),
    ):
        est_w = len(lbl) * 3.45 + 10
        leg_x -= est_w
        d.add(String(leg_x + 9, height - 14.5, _pdf_safe(lbl), fontName="Helvetica", fontSize=6.3, fillColor=C_SLATE))
        d.add(Rect(leg_x, height - 15.2, 6.2, 6.2, fillColor=swatch, strokeColor=None))
        leg_x -= 10

    plot_l = 44.0
    plot_r = width - 16.0
    plot_b = 22.0
    plot_t = height - 38.0
    plot_w = plot_r - plot_l
    plot_h = plot_t - plot_b

    exp_val = float(res.total_expected_cost) if res.total_expected_cost is not None else float(np.sum(weights * losses))
    var_val = float(res.var_cost) if res.var_cost is not None else exp_val
    cvar_val = float(res.cvar_cost) if res.cvar_cost is not None else var_val

    l_min = float(losses.min())
    l_max = float(losses.max())
    is_degenerate = (l_max - l_min) < 1e-6

    if is_degenerate:
        # Handle zero-variance demand cleanly without division by zero
        pad = max(10.0, abs(l_min) * 0.1)
        x_lo = l_min - pad
        x_hi = l_max + pad
        counts = np.array([100.0])
        edges = np.array([l_min - pad * 0.12, l_max + pad * 0.12])
        y_max = 115.0
    else:
        n_bins = 20
        edges = np.linspace(l_min, l_max, n_bins + 1)
        hist, _ = np.histogram(losses, bins=edges, weights=weights)
        counts = hist * 100.0  # probability %
        x_lo = min(l_min, exp_val, var_val, cvar_val)
        x_hi = max(l_max, exp_val, var_val, cvar_val)
        span = max(x_hi - x_lo, 1.0)
        x_lo -= span * 0.02
        x_hi += span * 0.02
        y_max = max(float(counts.max()) * 1.18, 5.0)

    def _x(val: float) -> float:
        return plot_l + plot_w * ((val - x_lo) / max(x_hi - x_lo, 1e-9))

    def _y(pct: float) -> float:
        return plot_b + plot_h * (pct / max(y_max, 1e-9))

    # Horizontal gridlines & Y-axis ticks (4 ticks)
    for frac in (0.0, 0.33, 0.67, 1.0):
        yv = y_max * frac
        yy = _y(yv)
        d.add(
            Line(
                plot_l,
                yy,
                plot_r,
                yy,
                strokeColor=C_BORDER if frac > 0 else C_SLATE_MUTED,
                strokeWidth=0.45 if frac > 0 else 0.7,
            )
        )
        d.add(
            String(
                plot_l - 5,
                yy - 2.3,
                f"{yv:.0f}%",
                fontName="Helvetica",
                fontSize=6.2,
                fillColor=C_SLATE,
                textAnchor="end",
            )
        )

    # Histogram bars
    for i, pct in enumerate(counts):
        if pct <= 0.0:
            continue
        bx0 = _x(float(edges[i]))
        bx1 = _x(float(edges[i + 1]))
        bw = max(1.2, bx1 - bx0 - 0.9)
        bh = max(0.8, _y(float(pct)) - plot_b)
        center = 0.5 * (float(edges[i]) + float(edges[i + 1]))
        is_tail = (not is_degenerate) and (center >= var_val - 1e-6 or float(edges[i + 1]) > var_val + 1e-6)
        bar_col = C_HIST_TAIL if is_tail else C_HIST_BLUE
        d.add(
            Rect(
                bx0 + 0.45,
                plot_b,
                bw,
                bh,
                fillColor=bar_col,
                fillOpacity=0.86,
                strokeColor=C_WHITE,
                strokeWidth=0.35,
            )
        )

    # X-axis baseline & currency ticks (5 ticks)
    d.add(Line(plot_l, plot_b, plot_r, plot_b, strokeColor=C_SLATE_MUTED, strokeWidth=0.7))
    for i in range(5):
        xv = x_lo + (x_hi - x_lo) * (i / 4.0)
        xx = _x(xv)
        d.add(Line(xx, plot_b, xx, plot_b - 3, strokeColor=C_SLATE_MUTED, strokeWidth=0.6))
        anchor = "start" if i == 0 else ("end" if i == 4 else "middle")
        d.add(
            String(
                xx,
                plot_b - 11.5,
                _pdf_safe(_fmt_currency_compact(xv)),
                fontName="Helvetica",
                fontSize=6.3,
                fillColor=C_SLATE,
                textAnchor=anchor,
            )
        )

    # Marker lines with collision-avoided staggered labels
    markers: list[tuple[float, str, Any, list[float]]] = [
        (exp_val, f"Exp: {_fmt_currency_compact(exp_val)}", C_PRIMARY, []),
        (var_val, f"VaR: {_fmt_currency_compact(var_val)}", C_BLOCKED, [3, 2]),
        (cvar_val, f"CVaR: {_fmt_currency_compact(cvar_val)}", C_DANGER, [4, 2]),
    ]
    # Deduplicate positions if VaR == CVaR == Exp
    markers.sort(key=lambda m: m[0])
    placed_label_x: list[tuple[float, float]] = []  # (x, y)
    for m_val, m_lbl, m_col, dash in markers:
        mx = max(plot_l + 2, min(plot_r - 2, _x(m_val)))
        line_kw: dict[str, Any] = {"strokeColor": m_col, "strokeWidth": 1.2}
        if dash:
            line_kw["strokeDashArray"] = dash
        d.add(Line(mx, plot_b, mx, plot_t + 3, **line_kw))

        # Smart anchor & stagger Y if too close horizontally
        lbl_y = plot_t + 6.0
        for px, py in placed_label_x:
            if abs(mx - px) < 58.0 and abs(lbl_y - py) < 8.5:
                lbl_y += 9.0
        lbl_x = mx
        anchor = "middle"
        if lbl_x < plot_l + 28:
            anchor = "start"
            lbl_x = max(plot_l, mx - 2)
        elif lbl_x > plot_r - 28:
            anchor = "end"
            lbl_x = min(plot_r, mx + 2)
        placed_label_x.append((mx, lbl_y))
        d.add(
            String(
                lbl_x,
                min(height - 23.0, lbl_y),
                _pdf_safe(m_lbl),
                fontName="Helvetica-Bold",
                fontSize=6.2,
                fillColor=m_col,
                textAnchor=anchor,
            )
        )

    return d


# ---------------------------------------------------------------------------
# Reusable section & callout helpers
# ---------------------------------------------------------------------------
def _section_header(num: str, title: str, styles: dict[str, ParagraphStyle]) -> list[Any]:
    return [
        Paragraph(_xe(f"SECTION {num}"), styles["section_num"]),
        Paragraph(_xe(title), styles["section_title"]),
        HRFlowable(width="100%", thickness=0.9, color=C_BORDER, spaceBefore=0, spaceAfter=6),
    ]


def _callout_box(
    title: str,
    body_html: str,
    *,
    accent: Any,
    bg: Any,
    styles: dict[str, ParagraphStyle],
    space_after: float = 8,
) -> Table:
    inner = [
        [Paragraph(_xe(title), styles["callout_title"])],
        [Paragraph(body_html, styles["callout_body"])],
    ]
    tbl = Table(inner, colWidths=[CONTENT_W])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, accent),
                ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (0, 0), 7),
                ("BOTTOMPADDING", (0, 0), (0, 0), 1),
                ("TOPPADDING", (0, 1), (0, 1), 1),
                ("BOTTOMPADDING", (0, 1), (0, 1), 7),
            ]
        )
    )
    tbl.spaceAfter = space_after
    return tbl


def _build_header_banner(
    title: str,
    subtitle_lines: list[str],
    meta_lines: list[str],
    styles: dict[str, ParagraphStyle],
) -> Table:
    left_flow = [
        Paragraph("BINARY NEWSVENDOR OPTIMIZER  |  EXECUTIVE BRIEF", styles["banner_eyebrow"]),
        Paragraph(_xe(title), styles["banner_title"]),
        Paragraph("<br/>".join(_xe(s) for s in subtitle_lines), styles["banner_sub"]),
    ]
    right_flow = [Paragraph("<br/>".join(_xe(m) for m in meta_lines), styles["banner_meta"])]
    tbl = Table([[left_flow, right_flow]], colWidths=[CONTENT_W * 0.72, CONTENT_W * 0.28])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), C_NAVY),
                ("LINEBELOW", (0, 0), (-1, -1), 3.0, C_PRIMARY),
                ("VALIGN", (0, 0), (0, 0), "MIDDLE"),
                ("VALIGN", (1, 0), (1, 0), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, -1), 12),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    return tbl


def _build_kpi_grid(
    cards: list[tuple[str, str, str, Any]],
    styles: dict[str, ParagraphStyle],
) -> Table:
    """Render a 4-column executive KPI card strip with colored top accents."""
    col_w = CONTENT_W / 4.0
    gap = 6.0
    inner_w = col_w - gap * 0.75
    cells: list[Any] = []
    for label, value, sub, accent in cards:
        card = Table(
            [
                [Paragraph(_xe(label.upper()), styles["kpi_label"])],
                [Paragraph(_xe(value), styles["kpi_value"])],
                [Paragraph(_xe(sub), styles["kpi_sub"])],
            ],
            colWidths=[inner_w],
        )
        card.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), C_WHITE),
                    ("BOX", (0, 0), (-1, -1), 0.6, C_BORDER),
                    ("LINEABOVE", (0, 0), (-1, 0), 2.8, accent),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (0, 0), 6),
                    ("BOTTOMPADDING", (0, 0), (0, 0), 0),
                    ("TOPPADDING", (0, 1), (0, 1), 1),
                    ("BOTTOMPADDING", (0, 1), (0, 1), 1),
                    ("TOPPADDING", (0, 2), (0, 2), 0),
                    ("BOTTOMPADDING", (0, 2), (0, 2), 6),
                ]
            )
        )
        cells.append(card)

    row_tbl = Table([cells], colWidths=[col_w] * 4)
    row_tbl.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (0, 0), (0, 0), "LEFT"),
                ("ALIGN", (1, 0), (2, 0), "CENTER"),
                ("ALIGN", (3, 0), (3, 0), "RIGHT"),
            ]
        )
    )
    return row_tbl


# ---------------------------------------------------------------------------
# Data tables
# ---------------------------------------------------------------------------
def _build_stocking_table(
    res: SolveResult,
    unit_map: dict[str, str],
    styles: dict[str, ParagraphStyle],
) -> tuple[Table, int]:
    """Build prioritized Optimal Stocking Decisions table. Returns (Table, omitted_count)."""
    df = res.item_results.copy()
    status_order = {"Stocked": 0, "Capacity-Blocked": 1, "Unprofitable": 2}
    df["_rank"] = df["decision_status"].map(status_order).fillna(3)
    df = df.sort_values(
        by=["_rank", "net_savings", "item_id"],
        ascending=[True, False, True],
        na_position="last",
    ).reset_index(drop=True)

    tail_map: dict[str, float] = {
        str(d["item_id"]): float(d.get("tail_exposure_contrib", 0.0))
        for d in (res.item_risk_drivers or [])
    }

    total_rows = len(df)
    omitted = max(0, total_rows - MAX_DECISION_ROWS)
    shown = df.head(MAX_DECISION_ROWS)

    col_widths = [
        0.84 * inch,  # Item ID
        0.44 * inch,  # Decision
        1.00 * inch,  # Status
        0.42 * inch,  # Prob
        0.64 * inch,  # Underage
        0.60 * inch,  # Overage
        0.70 * inch,  # Net Savings
        0.68 * inch,  # Exp. Cost
        0.70 * inch,  # Tail Exp.
        1.38 * inch,  # Blocking Constraint
    ]  # sum = 7.40 in

    headers = [
        Paragraph("Item ID", styles["tbl_hdr"]),
        Paragraph("Action", styles["tbl_hdr_c"]),
        Paragraph("Status", styles["tbl_hdr"]),
        Paragraph("Prob", styles["tbl_hdr_r"]),
        Paragraph("Underage", styles["tbl_hdr_r"]),
        Paragraph("Overage", styles["tbl_hdr_r"]),
        Paragraph("Net Sav.", styles["tbl_hdr_r"]),
        Paragraph("Exp. Cost", styles["tbl_hdr_r"]),
        Paragraph("Tail Exp.", styles["tbl_hdr_r"]),
        Paragraph("Blocking Constraint", styles["tbl_hdr"]),
    ]
    rows: list[list[Any]] = [headers]
    style_cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, 0), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 5.5),
        ("TOPPADDING", (0, 1), (-1, -1), 3.6),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 3.6),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, C_BORDER),
        ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER),
    ]

    for r_idx, (_, row) in enumerate(shown.iterrows(), start=1):
        raw_id = str(row["item_id"])
        lbl = _truncate_str(_pretty_item_label(raw_id), 18)
        q_val = int(round(float(row["optimal_q"]))) if pd.notna(row["optimal_q"]) else 0
        action_txt = "Stock" if q_val == 1 else "Skip"
        status_txt = str(row.get("decision_status", ""))
        prob_txt = _fmt_pct(100.0 * float(row["prob"]), decimals=0) if pd.notna(row.get("prob")) else "-"
        cu_txt = _fmt_currency(float(row["underage_cost"])) if pd.notna(row.get("underage_cost")) else "-"
        co_txt = _fmt_currency(float(row["overage_cost"])) if pd.notna(row.get("overage_cost")) else "-"
        ns_val = float(row["net_savings"]) if pd.notna(row.get("net_savings")) else 0.0
        ec_val = float(row["expected_cost"]) if pd.notna(row.get("expected_cost")) else 0.0
        te_val = tail_map.get(raw_id)
        te_txt = _fmt_signed_currency(te_val) if te_val is not None else "-"
        blk_txt = _truncate_str(_pretty_blocking_list(row.get("blocking_constraints", ""), unit_map), 34)

        if status_txt == "Stocked":
            stat_hex = HEX_STOCKED
            act_hex = HEX_STOCKED
        elif status_txt == "Capacity-Blocked":
            stat_hex = HEX_BLOCKED
            act_hex = HEX_SLATE
        else:
            stat_hex = HEX_SLATE
            act_hex = HEX_SLATE

        rows.append(
            [
                Paragraph(f"<b>{_xe(lbl)}</b>", styles["tbl_cell"]),
                Paragraph(f'<font color="{act_hex}"><b>{_xe(action_txt)}</b></font>', styles["tbl_cell_c"]),
                Paragraph(f'<font color="{stat_hex}"><b>{_xe(status_txt)}</b></font>', styles["tbl_cell"]),
                Paragraph(_xe(prob_txt), styles["tbl_cell_r"]),
                Paragraph(_xe(cu_txt), styles["tbl_cell_r"]),
                Paragraph(_xe(co_txt), styles["tbl_cell_r"]),
                Paragraph(_xe(_fmt_signed_currency(ns_val)), styles["tbl_cell_r"]),
                Paragraph(_xe(_fmt_currency(ec_val)), styles["tbl_cell_r"]),
                Paragraph(_xe(te_txt), styles["tbl_cell_r"]),
                Paragraph(_xe(blk_txt), styles["tbl_cell"]),
            ]
        )
        if r_idx % 2 == 0:
            style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), C_ZEBRA))

    # Totals row (reflects full catalog, not just truncated view)
    tot_exp_cost = float(df["expected_cost"].sum())
    tot_tail = sum(tail_map.values()) if tail_map else None
    tot_row_idx = len(rows)
    rows.append(
        [
            Paragraph(f"Total ({total_rows} SKUs)", styles["tbl_bold"]),
            Paragraph(f"{res.items_stocked} Stock", styles["tbl_cell_c"]),
            Paragraph("", styles["tbl_bold"]),
            Paragraph("", styles["tbl_bold_r"]),
            Paragraph("", styles["tbl_bold_r"]),
            Paragraph("", styles["tbl_bold_r"]),
            Paragraph("", styles["tbl_bold_r"]),
            Paragraph(_xe(_fmt_currency(tot_exp_cost)), styles["tbl_bold_r"]),
            Paragraph(_xe(_fmt_signed_currency(tot_tail)) if tot_tail is not None else "-", styles["tbl_bold_r"]),
            Paragraph("", styles["tbl_bold"]),
        ]
    )
    style_cmds.append(("BACKGROUND", (0, tot_row_idx), (-1, tot_row_idx), colors.HexColor("#eef2f6")))
    style_cmds.append(("LINEABOVE", (0, tot_row_idx), (-1, tot_row_idx), 0.9, C_SLATE_MUTED))

    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle(style_cmds))
    return tbl, omitted


def _build_capacity_table(cap_df: pd.DataFrame, styles: dict[str, ParagraphStyle]) -> Table:
    col_widths = [
        1.10 * inch,  # Resource
        0.58 * inch,  # Used
        0.58 * inch,  # Limit
        0.60 * inch,  # Headroom
        0.52 * inch,  # Util
        0.92 * inch,  # Status
        0.48 * inch,  # Blocked
        0.72 * inch,  # Solo Savings
        1.90 * inch,  # Expansion / Plan Swap
    ]  # sum = 7.40 in

    rows: list[list[Any]] = [
        [
            Paragraph("Resource", styles["tbl_hdr"]),
            Paragraph("Used", styles["tbl_hdr_r"]),
            Paragraph("Limit", styles["tbl_hdr_r"]),
            Paragraph("Headroom", styles["tbl_hdr_r"]),
            Paragraph("Util.", styles["tbl_hdr_r"]),
            Paragraph("Status", styles["tbl_hdr"]),
            Paragraph("Blocked", styles["tbl_hdr_r"]),
            Paragraph("Solo Sav.", styles["tbl_hdr_r"]),
            Paragraph("Expansion / Plan Swap", styles["tbl_hdr"]),
        ]
    ]
    style_cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, 0), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 5.5),
        ("TOPPADDING", (0, 1), (-1, -1), 3.8),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 3.8),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, C_BORDER),
        ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER),
    ]

    for r_idx, (_, row) in enumerate(cap_df.iterrows(), start=1):
        unit = "" if pd.isna(row.get("unit")) else str(row.get("unit")).strip()
        r_lbl = _truncate_str(_pretty_resource_label(str(row["resource"]), unit, include_unit=True), 24)
        used = float(row.get("used", 0.0)) if pd.notna(row.get("used")) else 0.0
        lim = float(row.get("limit", 0.0)) if pd.notna(row.get("limit")) else 0.0
        slack = float(row.get("slack", 0.0)) if pd.notna(row.get("slack")) else 0.0
        util = float(row.get("utilization_pct", 0.0)) if pd.notna(row.get("utilization_pct")) else 0.0
        status = str(row.get("bottleneck_status", "Non-Binding"))
        blocked = int(row.get("blocked_item_count", 0)) if pd.notna(row.get("blocked_item_count")) else 0
        sav = float(row.get("relax_cost_savings", 0.0)) if pd.notna(row.get("relax_cost_savings")) else 0.0
        extra = float(row.get("relax_extra_capacity", 0.0)) if pd.notna(row.get("relax_extra_capacity")) else 0.0

        if status == "Active Bottleneck":
            stat_hex = HEX_DANGER
            unit_s = f" {unit}" if unit else ""
            swap = _format_plan_swap(row.get("relax_added_items", ""), row.get("relax_removed_items", ""))
            move_txt = _truncate_str(f"+{extra:,.1f}{unit_s} | {swap}", 46)
            sav_txt = _fmt_currency(sav)
        elif status == "Co-Limiting":
            stat_hex = HEX_BLOCKED
            move_txt = "Expand with co-limiting resource(s)"
            sav_txt = "-"
        else:
            stat_hex = HEX_SLATE
            move_txt = "-"
            sav_txt = "-"

        rows.append(
            [
                Paragraph(f"<b>{_xe(r_lbl)}</b>", styles["tbl_cell"]),
                Paragraph(f"{used:,.1f}", styles["tbl_cell_r"]),
                Paragraph(f"{lim:,.1f}", styles["tbl_cell_r"]),
                Paragraph(f"{slack:,.1f}", styles["tbl_cell_r"]),
                Paragraph(f"{util:.1f}%", styles["tbl_cell_r"]),
                Paragraph(f'<font color="{stat_hex}"><b>{_xe(status)}</b></font>', styles["tbl_cell"]),
                Paragraph(f"{blocked}", styles["tbl_cell_r"]),
                Paragraph(_xe(sav_txt), styles["tbl_cell_r"]),
                Paragraph(_xe(move_txt), styles["tbl_cell"]),
            ]
        )
        if r_idx % 2 == 0:
            style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), C_ZEBRA))

    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def _build_risk_drivers_table(
    drivers: list[dict[str, object]],
    styles: dict[str, ParagraphStyle],
) -> Table:
    col_widths = [
        1.10 * inch,  # Item ID
        0.66 * inch,  # Decision
        1.52 * inch,  # Risk Source
        0.98 * inch,  # Exp. Cost
        1.04 * inch,  # Tail Avg Cost
        1.08 * inch,  # Tail Exposure
        1.02 * inch,  # Tail Share
    ]  # sum = 7.40 in

    rows: list[list[Any]] = [
        [
            Paragraph("Item ID", styles["tbl_hdr"]),
            Paragraph("Decision", styles["tbl_hdr_c"]),
            Paragraph("Risk Source", styles["tbl_hdr"]),
            Paragraph("Exp. Cost", styles["tbl_hdr_r"]),
            Paragraph("Tail Avg Cost", styles["tbl_hdr_r"]),
            Paragraph("Tail Exposure", styles["tbl_hdr_r"]),
            Paragraph("Tail Share", styles["tbl_hdr_r"]),
        ]
    ]
    style_cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, 0), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 5.5),
        ("TOPPADDING", (0, 1), (-1, -1), 3.8),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 3.8),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, C_BORDER),
        ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER),
    ]

    for r_idx, d in enumerate(drivers, start=1):
        lbl = _truncate_str(_pretty_item_label(d["item_id"]), 22)
        q_val = int(d.get("optimal_q", 0))
        dec_txt = "Stock" if q_val == 1 else "Skip"
        dec_hex = HEX_STOCKED if q_val == 1 else HEX_SLATE
        r_type = str(d.get("risk_type", ""))
        src_txt = "Overage risk (stocked)" if r_type == "overage" else "Stockout risk (skipped)"
        e_val = float(d.get("expected_cost_contrib", 0.0))
        t_val = float(d.get("tail_cost_contrib", 0.0))
        ex_val = float(d.get("tail_exposure_contrib", 0.0))
        sh_val = 100.0 * float(d.get("tail_cost_share", 0.0))

        rows.append(
            [
                Paragraph(f"<b>{_xe(lbl)}</b>", styles["tbl_cell"]),
                Paragraph(f'<font color="{dec_hex}"><b>{_xe(dec_txt)}</b></font>', styles["tbl_cell_c"]),
                Paragraph(_xe(src_txt), styles["tbl_cell"]),
                Paragraph(_xe(_fmt_currency(e_val)), styles["tbl_cell_r"]),
                Paragraph(_xe(_fmt_currency(t_val)), styles["tbl_cell_r"]),
                Paragraph(f'<font color="{HEX_DANGER}"><b>{_xe(_fmt_signed_currency(ex_val))}</b></font>', styles["tbl_cell_r"]),
                Paragraph(_xe(_fmt_pct(sh_val, decimals=1)), styles["tbl_cell_r"]),
            ]
        )
        if r_idx % 2 == 0:
            style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), C_ZEBRA))

    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def build_executive_brief_pdf(
    res: SolveResult | None,
    *,
    base_res: SolveResult | None = None,
    options: SolveOptions | None = None,
    baseline_label: str | None = None,
    generated_at: str | None = None,
) -> bytes:
    """Render a polished multi-page Executive Brief PDF and return raw PDF bytes.

    Covers:
    - Executive KPI snapshot, optional pinned baseline diff, and cost bridge
    - Section 1: Stocking Plan & Optimal Stocking Decisions table
    - Section 2: Capacity & Bottleneck Analysis (top move, utilization chart, diagnostics)
    - Section 3: Demand Risk Analysis (VaR/CVaR strip, cost distribution histogram, drivers)
    """
    styles = _make_styles()
    ts = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    buf = BytesIO()

    # Determine header meta info
    if res is not None:
        posture = _posture_display_name(res.risk_aversion)
        freq = _tail_frequency_phrase(res.cvar_alpha)
        short_tail = _tail_short_label(res.cvar_alpha)
        header_right = f"{posture}  ·  {ts}"
    else:
        posture = _posture_display_name(options.risk_aversion) if options is not None else "Unknown"
        freq = _tail_frequency_phrase(options.cvar_alpha) if options is not None else "bad 1-in-20 period (worst 5%)"
        short_tail = _tail_short_label(options.cvar_alpha) if options is not None else "Worst 5% Avg"
        header_right = ts

    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=MARGIN_L,
        rightMargin=MARGIN_R,
        topMargin=MARGIN_T,
        bottomMargin=MARGIN_B,
        title="Stocking Decision Executive Brief",
        author="Binary Newsvendor Optimizer",
        subject="Stocking Plan, Capacity Bottlenecks, and Demand Risk Analysis",
    )

    story: list[Any] = []

    # Active service-level target summary
    sl_parts: list[str] = []
    if options is not None:
        if options.min_fill_rate is not None and options.min_fill_rate > 0.0:
            sl_parts.append(f"Fill Rate >= {100.0 * options.min_fill_rate:.0f}%")
        if options.min_joint_service_level is not None and options.min_joint_service_level > 0.0:
            sl_parts.append(f"Joint SL >= {100.0 * options.min_joint_service_level:.0f}%")

    # ------------------------------------------------------------------
    # Fallback 1-page PDF when infeasible or no result
    # ------------------------------------------------------------------
    if res is None or res.total_expected_cost is None:
        story.append(
            _build_header_banner(
                "Stocking Decision Executive Brief",
                [f"Risk Posture: {posture}  |  Tail Focus: {freq}"],
                [f"Generated: {ts}", "Status: Infeasible / No Plan"],
                styles,
            )
        )
        story.append(Spacer(1, 16))
        msg = res.message if (res is not None and res.message) else "No feasible stocking plan is available under the current constraints."
        story.append(
            _callout_box(
                "No Feasible Stocking Plan Available",
                _xe(msg),
                accent=C_DANGER,
                bg=C_DANGER_SOFT,
                styles=styles,
                space_after=12,
            )
        )
        if sl_parts:
            story.append(
                _callout_box(
                    "Active Service-Level Targets",
                    _xe(", ".join(sl_parts)),
                    accent=C_PRIMARY,
                    bg=C_PRIMARY_SOFT,
                    styles=styles,
                    space_after=10,
                )
            )
        if res is not None and res.warnings:
            warn_html = "<br/>".join(f"- {_xe(w)}" for w in res.warnings)
            story.append(
                _callout_box(
                    "Solver & Data Warnings",
                    warn_html,
                    accent=C_BLOCKED,
                    bg=C_BLOCKED_SOFT,
                    styles=styles,
                )
            )
        doc.build(
            story,
            canvasmaker=lambda *a, **kw: _NumberedCanvas(*a, header_right=header_right, **kw),
        )
        return buf.getvalue()

    # ------------------------------------------------------------------
    # Feasible Plan Executive Brief
    # ------------------------------------------------------------------
    exp_val = float(res.total_expected_cost)
    cvar_val = float(res.cvar_cost) if res.cvar_cost is not None else exp_val
    exposure = cvar_val - exp_val
    exp_pct = (100.0 * exposure / exp_val) if exp_val > 1e-6 else 0.0
    do_nothing = float(res.baseline_do_nothing_cost or 0.0)
    avoided = max(0.0, do_nothing - exp_val)
    avoided_pct = (100.0 * avoided / do_nothing) if do_nothing > 1e-6 else 0.0
    total_items = max(1, int(res.total_items))
    cov_pct = 100.0 * res.items_stocked / total_items

    status_counts = res.item_results["decision_status"].value_counts().to_dict() if not res.item_results.empty else {}
    blocked_cnt = int(status_counts.get("Capacity-Blocked", 0))
    unprof_cnt = int(status_counts.get("Unprofitable", 0))

    subtitle_lines = [
        f"Risk Posture: {posture} (lambda = {res.risk_aversion:.2f})  |  Tail Focus: {freq}",
        (
            f"Service-Level Targets: {', '.join(sl_parts)}"
            if sl_parts
            else "Service-Level Targets: None active (cost / risk optimal)"
        ),
    ]
    meta_lines = [
        f"Generated: {ts}",
        f"Status: {res.status.replace('_', ' ').title()}",
        f"Catalog: {res.total_items} SKUs, {len(res.capacity_results)} constraints",
    ]

    story.append(_build_header_banner("Stocking Decision Executive Brief", subtitle_lines, meta_lines, styles))
    story.append(Spacer(1, 11))

    # 4-card KPI strip
    fill_str = _fmt_pct(100.0 * res.achieved_fill_rate) if res.achieved_fill_rate is not None else "-"
    jsl_str = _fmt_pct(100.0 * res.achieved_joint_service_level) if res.achieved_joint_service_level is not None else "-"
    kpi_cards = [
        (
            "Expected Cost",
            _fmt_currency(exp_val),
            f"Underage {_fmt_currency(res.expected_underage_cost)} · Overage {_fmt_currency(res.expected_overage_cost)}",
            C_PRIMARY,
        ),
        (
            f"Bad-Period Cost (CVaR)",
            _fmt_currency(cvar_val),
            f"+{_fmt_currency_compact(exposure)} (+{exp_pct:.0f}%) vs. expected",
            C_DANGER if exp_pct >= 25.0 else C_BLOCKED,
        ),
        (
            "Plan Coverage",
            f"{res.items_stocked} / {res.total_items} SKUs",
            f"{cov_pct:.0f}% stocked · {blocked_cnt} blocked · {unprof_cnt} skipped",
            C_STOCKED,
        ),
        (
            "Service & Savings",
            f"Fill {fill_str}",
            f"Saved {_fmt_currency_compact(avoided)} ({avoided_pct:.0f}%) · JSL {jsl_str}",
            C_SLATE_DARK,
        ),
    ]
    story.append(_build_kpi_grid(kpi_cards, styles))
    story.append(Spacer(1, 9))

    # Optional Pinned Baseline Comparison Callout
    if base_res is not None and base_res.total_expected_cost is not None:
        base_exp = float(base_res.total_expected_cost)
        d_exp = exp_val - base_exp
        parts = [f"<b>Expected Cost:</b> {_xe(_fmt_signed_currency(d_exp))} (vs. {_xe(_fmt_currency(base_exp))})"]
        if (
            res.cvar_cost is not None
            and base_res.cvar_cost is not None
            and abs(res.cvar_alpha - base_res.cvar_alpha) < 1e-6
        ):
            d_cvar = cvar_val - float(base_res.cvar_cost)
            parts.append(f"<b>Bad-Period Cost:</b> {_xe(_fmt_signed_currency(d_cvar))}")
        d_skus = int(res.items_stocked) - int(base_res.items_stocked)
        parts.append(f"<b>Items Stocked:</b> {d_skus:+d} ({res.items_stocked} vs. {base_res.items_stocked})")

        cur_set = set(res.item_results.loc[res.item_results["optimal_q"] == 1, "item_id"].astype(str))
        base_set = set(base_res.item_results.loc[base_res.item_results["optimal_q"] == 1, "item_id"].astype(str))
        added = sorted(_pretty_item_label(i) for i in (cur_set - base_set))
        removed = sorted(_pretty_item_label(i) for i in (base_set - cur_set))
        diff_line = "  |  ".join(parts)
        if added or removed:
            chg_bits = []
            if added:
                chg_bits.append(f"<b>Added:</b> {_xe(', '.join(added))}")
            if removed:
                chg_bits.append(f"<b>Removed:</b> {_xe(', '.join(removed))}")
            diff_line += "<br/>" + "  |  ".join(chg_bits)
        else:
            diff_line += "<br/><b>SKU Selection:</b> Identical to pinned baseline."

        bl_title = f"Comparison vs. {baseline_label}" if baseline_label else "Comparison vs. Pinned Baseline"
        story.append(
            _callout_box(
                bl_title,
                diff_line,
                accent=C_PRIMARY,
                bg=C_PRIMARY_SOFT,
                styles=styles,
                space_after=9,
            )
        )

    # Executive Cost Bridge Vector Graphic
    story.append(_build_cost_bridge_drawing(res))
    story.append(Spacer(1, 13))

    # ------------------------------------------------------------------
    # SECTION 1: Stocking Plan
    # ------------------------------------------------------------------
    unit_map = _resource_unit_map(res.capacity_results)
    sl_narrative = f"Achieved Fill Rate is <b>{_xe(fill_str)}</b> and Joint Service Level is <b>{_xe(jsl_str)}</b>"
    if options is not None:
        checks = []
        if options.min_fill_rate is not None and options.min_fill_rate > 0.0:
            met = res.achieved_fill_rate is not None and res.achieved_fill_rate + 1e-6 >= options.min_fill_rate
            checks.append(f"Fill Rate target >= {100.0 * options.min_fill_rate:.0f}% ({'met' if met else 'check'})")
        if options.min_joint_service_level is not None and options.min_joint_service_level > 0.0:
            met = (
                res.achieved_joint_service_level is not None
                and res.achieved_joint_service_level + 1e-6 >= options.min_joint_service_level
            )
            checks.append(f"Joint SL target >= {100.0 * options.min_joint_service_level:.0f}% ({'met' if met else 'check'})")
        if checks:
            sl_narrative += f" ({_xe(', '.join(checks))})"
    sl_narrative += "."

    sec1_intro = (
        f"The optimal plan stocks <b>{res.items_stocked}</b> of <b>{res.total_items}</b> SKUs "
        f"({cov_pct:.0f}% of catalog), leaves <b>{blocked_cnt}</b> profitable SKU(s) blocked by capacity, "
        f"and skips <b>{unprof_cnt}</b> unprofitable SKU(s). {sl_narrative} "
        "Items below are ordered by decision priority and net expected savings."
    )
    story.append(
        KeepTogether(
            [
                *_section_header("1", "Stocking Plan", styles),
                Paragraph(sec1_intro, styles["body"]),
            ]
        )
    )
    stock_tbl, omitted = _build_stocking_table(res, unit_map, styles)
    story.append(stock_tbl)
    if omitted > 0:
        story.append(
            Paragraph(
                f"Note: Showing top {MAX_DECISION_ROWS} prioritized SKUs; {omitted} additional lower-priority row(s) "
                f"omitted for readability. Export the Full CSV from the app for all {res.total_items} items.",
                styles["footnote"],
            )
        )
    story.append(Spacer(1, 14))

    # ------------------------------------------------------------------
    # SECTION 2: Capacity & Bottleneck Analysis
    # ------------------------------------------------------------------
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
        pretty_r = _pretty_resource_label(str(best["resource"]), str(best.get("unit", "")), include_unit=False)
        unit = "" if pd.isna(best.get("unit")) else str(best.get("unit")).strip()
        extra = float(best["relax_extra_capacity"]) if pd.notna(best.get("relax_extra_capacity")) else 0.0
        new_lim = float(best["limit"]) + extra
        sav = float(best["relax_cost_savings"]) if pd.notna(best.get("relax_cost_savings")) else 0.0
        roi = float(best["relax_roi_per_unit"]) if pd.notna(best.get("relax_roi_per_unit")) else float("nan")
        swap_txt = _format_plan_swap(best.get("relax_added_items", ""), best.get("relax_removed_items", ""))
        metric_lbl = "Mean-CVaR objective" if res.risk_aversion > 0.0 else "expected cost"
        roi_str = f" ({_fmt_currency(roi)}/{unit})" if (math.isfinite(roi) and unit) else ""
        unit_s = f" {unit}" if unit else ""
        action_box = _callout_box(
            "Recommended Next Action (Highest Capacity ROI)",
            f"Expand <b>{_xe(pretty_r)}</b> by <b>+{extra:,.1f}{_xe(unit_s)}</b> "
            f"(to {new_lim:,.1f}{_xe(unit_s)}) to improve {_xe(metric_lbl)} by "
            f"<b>{_xe(_fmt_currency(sav))}</b>{_xe(roi_str)}.<br/>"
            f"<b>Resulting Plan Change:</b> {_xe(swap_txt)}",
            accent=C_DANGER,
            bg=C_DANGER_SOFT,
            styles=styles,
            space_after=8,
        )
    elif not cap_df.empty and "is_bottleneck" in cap_df.columns and bool(cap_df["is_bottleneck"].any()):
        joint = cap_df.loc[cap_df["is_bottleneck"]]
        names = ", ".join(
            _pretty_resource_label(str(r), str(u), include_unit=False)
            for r, u in zip(joint["resource"], joint["unit"])
        )
        unlock = _fmt_currency(res.bottleneck_cost)
        action_box = _callout_box(
            "Joint / Co-Limiting Bottleneck",
            f"No single resource alone unlocks an additional profitable SKU. Expand <b>{_xe(names)}</b> "
            f"together to unlock up to <b>{_xe(unlock)}</b> in expected cost reduction.",
            accent=C_BLOCKED,
            bg=C_BLOCKED_SOFT,
            styles=styles,
            space_after=8,
        )
    else:
        action_box = _callout_box(
            "No Active Capacity Bottlenecks",
            "Current capacity limits are not blocking any profitable items from being stocked. "
            "All resource headroom is sufficient under the current demand and cost assumptions.",
            accent=C_STOCKED,
            bg=C_STOCKED_SOFT,
            styles=styles,
            space_after=8,
        )

    util_drawing = _build_utilization_drawing(cap_df)
    sec2_head: list[Any] = [
        *_section_header("2", "Capacity & Bottleneck Analysis", styles),
        action_box,
    ]
    if util_drawing is not None:
        sec2_head.append(util_drawing)
        sec2_head.append(Spacer(1, 7))
    story.append(KeepTogether(sec2_head))

    if not cap_df.empty:
        story.append(_build_capacity_table(cap_df, styles))
        if len(cap_df) > MAX_UTIL_CHART_RESOURCES:
            story.append(
                Paragraph(
                    f"Utilization chart displays the first {MAX_UTIL_CHART_RESOURCES} resources; "
                    f"table includes all {len(cap_df)} resources.",
                    styles["footnote"],
                )
            )
    story.append(Spacer(1, 9))

    # ------------------------------------------------------------------
    # SECTION 3: Demand Risk Analysis
    # ------------------------------------------------------------------
    var_val = float(res.var_cost) if res.var_cost is not None else exp_val
    std_val = float(res.cost_std) if res.cost_std is not None else 0.0
    max_val = float(res.max_realized_cost) if res.max_realized_cost is not None else None
    posture_sub = posture if "lambda" in posture else f"{posture} (lambda = {res.risk_aversion:.2f})"

    risk_cards = [
        (
            "Expected Cost",
            _fmt_currency(exp_val),
            posture_sub,
            C_PRIMARY,
        ),
        (
            f"Value-at-Risk ({100.0 * res.cvar_alpha:.0f}%)",
            _fmt_currency(var_val),
            f"Threshold for {short_tail.lower()}",
            C_BLOCKED,
        ),
        (
            f"CVaR ({short_tail})",
            _fmt_currency(cvar_val),
            f"+{_fmt_currency(exposure)} (+{exp_pct:.0f}%) above expected",
            C_DANGER,
        ),
        (
            "Volatility & Worst Case",
            _fmt_currency(std_val),
            f"Std Dev · Max {_fmt_currency(max_val)}",
            C_SLATE_DARK,
        ),
    ]

    sec3_top: list[Any] = [
        *_section_header("3", "Demand Risk Analysis", styles),
        _build_kpi_grid(risk_cards, styles),
        Spacer(1, 6),
    ]

    # Risk-averse tradeoff note relative to cost-focused (lambda=0) solution
    if (
        res.risk_aversion > 0.0
        and res.risk_neutral_expected_cost is not None
        and res.risk_neutral_cvar_cost is not None
    ):
        extra_exp = exp_val - float(res.risk_neutral_expected_cost)
        cvar_red = float(res.risk_neutral_cvar_cost) - cvar_val
        rn_swap = _format_plan_swap(
            ",".join(res.risk_added_items or []),
            ",".join(res.risk_removed_items or []),
        )
        sec3_top.append(
            _callout_box(
                "Cost vs. Tail-Risk Tradeoff (vs. Cost-Focused Plan)",
                f"Compared with the risk-neutral (lambda = 0.00) plan, this posture shifts expected cost by "
                f"<b>{_xe(_fmt_signed_currency(extra_exp))}</b> and changes bad-period CVaR by "
                f"<b>{_xe(_fmt_signed_currency(-cvar_red))}</b>.<br/>"
                f"<b>Portfolio Adjustment:</b> {_xe(rn_swap)}",
                accent=C_PRIMARY,
                bg=C_PRIMARY_SOFT,
                styles=styles,
                space_after=6,
            )
        )

    hist_drawing = _build_cost_histogram_drawing(res)
    if hist_drawing is not None:
        sec3_top.append(hist_drawing)
        sec3_top.append(Spacer(1, 5))

    story.append(KeepTogether(sec3_top))

    # Top Tail-Risk Exposure Drivers Table
    if res.item_risk_drivers:
        if exposure > 0.01:
            ranked = sorted(
                res.item_risk_drivers,
                key=lambda d: float(d.get("tail_exposure_contrib", 0.0)),
                reverse=True,
            )
            pos_drivers = [d for d in ranked if float(d.get("tail_exposure_contrib", 0.0)) > 0.01]
            top_shown = pos_drivers[:6]
            if top_shown:
                top3_sum = sum(float(d["tail_exposure_contrib"]) for d in top_shown[:3])
                top3_pct = min(100.0, 100.0 * top3_sum / exposure)
                drv_intro = (
                    f"<b>Top Tail-Risk Exposure Drivers:</b> The top {min(3, len(top_shown))} SKU(s) account for "
                    f"<b>{top3_pct:.0f}%</b> of the +{_xe(_fmt_currency(exposure))} bad-period exposure above expected cost."
                )
                story.append(
                    KeepTogether(
                        [
                            Paragraph(drv_intro, styles["body"]),
                            _build_risk_drivers_table(top_shown, styles),
                        ]
                    )
                )
        else:
            ranked = sorted(
                res.item_risk_drivers,
                key=lambda d: float(d.get("tail_cost_contrib", 0.0)),
                reverse=True,
            )[:5]
            if ranked:
                story.append(
                    KeepTogether(
                        [
                            Paragraph(
                                "<b>Top Tail-Cost Contributors:</b> Tail exposure above expected cost is minimal under the current plan.",
                                styles["body"],
                            ),
                            _build_risk_drivers_table(ranked, styles),
                        ]
                    )
                )

    # Optional Solver / Verification Notes
    notes: list[str] = []
    if not res.verification_passed and res.verification_issues:
        notes.extend(f"Verification: {issue}" for issue in res.verification_issues)
    if res.warnings:
        notes.extend(res.warnings)
    if notes:
        story.append(Spacer(1, 10))
        notes_html = "<br/>".join(f"- {_xe(n)}" for n in notes)
        story.append(
            _callout_box(
                "Solver & Data Notes",
                notes_html,
                accent=C_BLOCKED,
                bg=C_BLOCKED_SOFT,
                styles=styles,
                space_after=4,
            )
        )

    doc.build(
        story,
        canvasmaker=lambda *a, **kw: _NumberedCanvas(*a, header_right=header_right, **kw),
    )
    return buf.getvalue()
