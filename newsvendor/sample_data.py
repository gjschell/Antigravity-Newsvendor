"""Default sample dataset and CSV serialization helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .models import MAX_CSV_BYTES, ValidationError


def default_items_df() -> pd.DataFrame:
    """Return a realistic 12-item Bernoulli newsvendor sample dataset.

    Includes 10 items with positive net savings (v_i > 0) and 2 items with
    non-positive net savings (v_i <= 0) that should never be stocked even
    without capacity limits.
    """
    return pd.DataFrame(
        [
            {
                "item_id": "SKU-01",
                "prob": 0.85,
                "underage_cost": 180.0,
                "overage_cost": 35.0,
                "weight_kg": 6.0,
                "volume_l": 8.0,
                "budget_usd": 120.0,
            },
            {
                "item_id": "SKU-02",
                "prob": 0.75,
                "underage_cost": 150.0,
                "overage_cost": 40.0,
                "weight_kg": 4.5,
                "volume_l": 6.5,
                "budget_usd": 95.0,
            },
            {
                "item_id": "SKU-03",
                "prob": 0.90,
                "underage_cost": 220.0,
                "overage_cost": 55.0,
                "weight_kg": 10.0,
                "volume_l": 14.0,
                "budget_usd": 210.0,
            },
            {
                "item_id": "SKU-04",
                "prob": 0.65,
                "underage_cost": 140.0,
                "overage_cost": 45.0,
                "weight_kg": 3.5,
                "volume_l": 5.0,
                "budget_usd": 80.0,
            },
            {
                "item_id": "SKU-05",
                "prob": 0.55,
                "underage_cost": 160.0,
                "overage_cost": 50.0,
                "weight_kg": 5.0,
                "volume_l": 9.5,
                "budget_usd": 110.0,
            },
            {
                "item_id": "SKU-06",
                "prob": 0.80,
                "underage_cost": 120.0,
                "overage_cost": 30.0,
                "weight_kg": 4.0,
                "volume_l": 4.0,
                "budget_usd": 75.0,
            },
            {
                "item_id": "SKU-07",
                "prob": 0.60,
                "underage_cost": 130.0,
                "overage_cost": 35.0,
                "weight_kg": 7.5,
                "volume_l": 6.0,
                "budget_usd": 85.0,
            },
            {
                "item_id": "SKU-08",
                "prob": 0.70,
                "underage_cost": 200.0,
                "overage_cost": 65.0,
                "weight_kg": 8.5,
                "volume_l": 12.0,
                "budget_usd": 165.0,
            },
            {
                "item_id": "SKU-09",
                "prob": 0.45,
                "underage_cost": 190.0,
                "overage_cost": 55.0,
                "weight_kg": 6.5,
                "volume_l": 11.0,
                "budget_usd": 105.0,
            },
            {
                "item_id": "SKU-10",
                "prob": 0.50,
                "underage_cost": 110.0,
                "overage_cost": 30.0,
                "weight_kg": 3.0,
                "volume_l": 4.5,
                "budget_usd": 60.0,
            },
            {
                "item_id": "SKU-11",
                "prob": 0.25,
                "underage_cost": 90.0,
                "overage_cost": 45.0,
                "weight_kg": 2.5,
                "volume_l": 3.5,
                "budget_usd": 50.0,
            },
            {
                "item_id": "SKU-12",
                "prob": 0.18,
                "underage_cost": 80.0,
                "overage_cost": 30.0,
                "weight_kg": 2.0,
                "volume_l": 3.0,
                "budget_usd": 45.0,
            },
        ]
    )


def default_capacities_df() -> pd.DataFrame:
    """Return 3 sample capacity constraints that bind against the default items."""
    return pd.DataFrame(
        [
            {"resource": "weight_kg", "limit": 38.0, "unit": "kg"},
            {"resource": "volume_l", "limit": 52.0, "unit": "L"},
            {"resource": "budget_usd", "limit": 720.0, "unit": "USD"},
        ]
    )


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 encoded CSV bytes for Shiny downloads."""
    return df.to_csv(index=False).encode("utf-8")


def _load_csv_safely(path: str | Path, string_col_names: tuple[str, ...]) -> pd.DataFrame:
    """Read a CSV with Excel BOM support, size guard, and leading-zero ID preservation."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise ValidationError(f"CSV file not found: {csv_path.name}.")
    size_bytes = csv_path.stat().st_size
    if size_bytes > MAX_CSV_BYTES:
        mb = size_bytes / (1024 * 1024)
        raise ValidationError(
            f"CSV file is {mb:.1f} MB, exceeding the {MAX_CSV_BYTES // (1024 * 1024)} MB safety limit."
        )

    # Peek header row to identify string columns before pandas coerces leading zeros
    header_df = pd.read_csv(csv_path, nrows=0, encoding="utf-8-sig")
    string_lookup = {c.lower() for c in string_col_names}
    dtype_map: dict[str, type] = {}
    for col in header_df.columns:
        if str(col).strip().lower() in string_lookup:
            dtype_map[col] = str

    df = pd.read_csv(
        csv_path,
        encoding="utf-8-sig",
        dtype=dtype_map,
        keep_default_na=True,
    )
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_items_csv(path: str | Path) -> pd.DataFrame:
    """Load an Items CSV cleanly (UTF-8 BOM, leading-zero SKU IDs, size limit)."""
    return _load_csv_safely(path, ("item_id",))


def load_capacities_csv(path: str | Path) -> pd.DataFrame:
    """Load a Capacities CSV cleanly (UTF-8 BOM, string resource/unit, size limit)."""
    return _load_csv_safely(path, ("resource", "unit"))
