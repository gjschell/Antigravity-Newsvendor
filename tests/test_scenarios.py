"""Unit tests for versioned scenario serialization and Posit Pins storage."""

from __future__ import annotations

import math
import time

import pins
import pytest

from newsvendor import (
    PinScenarioStore,
    ScenarioSnapshot,
    ValidationError,
    default_capacities_df,
    default_items_df,
    deserialize_scenario,
    serialize_scenario,
    slugify_scenario_name,
    utc_now_iso,
)


def _sample_snapshot(name: str = "Q4 Peak Capacity Plan", budget_limit: float = 780.0) -> ScenarioSnapshot:
    return ScenarioSnapshot(
        name=name,
        notes="Peak season assumptions",
        saved_at=utc_now_iso(),
        items_df=default_items_df(),
        capacities_df=default_capacities_df(),
        what_if_limits={
            "weight_kg": 40.0,
            "volume_l": 52.0,
            "budget_usd": budget_limit,
        },
        min_fill_rate=0.65,
        min_joint_service_level=0.0,
        time_limit_sec=20.0,
        mip_gap=1e-4,
    )


def test_slugify_scenario_name():
    assert slugify_scenario_name("Q4 Peak Plan!") == "nv-scenario-q4-peak-plan"
    assert slugify_scenario_name("  Budget_v2 (Test)  ") == "nv-scenario-budget-v2-test"
    with pytest.raises(ValidationError):
        slugify_scenario_name("   ")
    with pytest.raises(ValidationError):
        slugify_scenario_name("!!!")


def test_scenario_serialize_deserialize_roundtrip():
    snap = _sample_snapshot()
    payload = serialize_scenario(snap)
    restored = deserialize_scenario(payload)

    assert restored.name == snap.name
    assert restored.notes == snap.notes
    assert len(restored.items_df) == len(snap.items_df)
    assert list(restored.items_df.columns) == list(snap.items_df.columns)
    assert list(restored.capacities_df["resource"]) == list(snap.capacities_df["resource"])
    assert math.isclose(restored.what_if_limits["budget_usd"], 780.0, abs_tol=1e-9)
    assert math.isclose(restored.min_fill_rate, 0.65, abs_tol=1e-9)
    assert math.isclose(restored.min_joint_service_level, 0.0, abs_tol=1e-9)
    assert math.isclose(restored.time_limit_sec, 20.0, abs_tol=1e-9)
    assert math.isclose(restored.mip_gap, 1e-4, abs_tol=1e-12)

    # Bad schema version must raise ValidationError
    bad_payload = dict(payload)
    bad_payload["schema_version"] = "99.0"
    with pytest.raises(ValidationError, match="schema version"):
        deserialize_scenario(bad_payload)


def test_pin_store_save_version_load_delete(tmp_path):
    board = pins.board_folder(str(tmp_path), allow_pickle_read=False)
    store = PinScenarioStore(board=board, backend_label="Test Folder")

    assert store.list_scenarios() == []

    # Version 1
    snap_v1 = _sample_snapshot(name="Holiday Plan", budget_limit=720.0)
    saved_v1 = store.save_scenario(snap_v1)
    assert saved_v1.pin_name == "nv-scenario-holiday-plan"
    assert saved_v1.latest_version is not None

    # Version 2 (same name, updated budget limit and notes; distinct second for pins ordering)
    time.sleep(1.1)
    snap_v2 = _sample_snapshot(name="Holiday Plan", budget_limit=840.0)
    snap_v2.notes = "Expanded holiday budget"
    saved_v2 = store.save_scenario(snap_v2)
    assert saved_v2.pin_name == saved_v1.pin_name

    # Confirm version history keeps both versions
    versions = store.list_versions(saved_v2.pin_name)
    assert len(versions) == 2

    # Latest loads v2; explicit v1 loads original 720.0 budget
    loaded_latest = store.load_scenario(saved_v2.pin_name)
    assert math.isclose(loaded_latest.what_if_limits["budget_usd"], 840.0, abs_tol=1e-9)
    assert loaded_latest.notes == "Expanded holiday budget"

    loaded_v1 = store.load_scenario(saved_v1.pin_name, version=saved_v1.latest_version)
    assert math.isclose(loaded_v1.what_if_limits["budget_usd"], 720.0, abs_tol=1e-9)

    # List returns 1 scenario with latest display name
    items = store.list_scenarios()
    assert len(items) == 1
    assert items[0].display_name == "Holiday Plan"

    # Delete removes it cleanly
    store.delete_scenario(saved_v2.pin_name)
    assert store.list_scenarios() == []


def test_pin_store_ignores_unrelated_pins(tmp_path):
    board = pins.board_folder(str(tmp_path), allow_pickle_read=False)
    board.pin_write({"hello": "world"}, name="other-team-dataset", type="json")

    store = PinScenarioStore(board=board, backend_label="Test Folder")
    assert store.list_scenarios() == []

    with pytest.raises(ValidationError, match="not managed"):
        store.load_scenario("other-team-dataset")
    with pytest.raises(ValidationError, match="not managed"):
        store.delete_scenario("other-team-dataset")

    # Unrelated pin remains untouched
    assert "other-team-dataset" in board.pin_list()
