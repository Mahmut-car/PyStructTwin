import numpy as np
from src.physics_engine.building_fem import ShearBuildingTwin
from src.dataset.generate_scenarios import (
    extract_damage_features,
    generate_scenario_dataset,
)


def test_curvature_spike_localizes_damaged_story_over_thermal_shift():
    twin = ShearBuildingTwin()
    base = twin.solve_eigen(temperature_c=20.0)
    base_f = base.frequencies_hz[:3]
    base_m = base.mode_shapes[:, :3]

    # Case A: +25 C heatwave (45 C), 0% structural damage
    hot = twin.solve_eigen(temperature_c=45.0)
    feats_hot = extract_damage_features(hot.frequencies_hz[:3], hot.mode_shapes[:, :3], base_f, base_m)

    # Case B: 30% stiffness loss at Story 4 (index 3)
    dmg = np.ones(10)
    dmg[3] = 0.70
    damaged = twin.solve_eigen(damage_factors=dmg, temperature_c=20.0)
    feats_dmg = extract_damage_features(
        damaged.frequencies_hz[:3], damaged.mode_shapes[:, :3], base_f, base_m
    )

    # Story 4 curvature shift should be the largest spike in Mode 1
    dcurv_stories = [feats_dmg[f"dcurv_m1_s{s}"] for s in range(1, 11)]
    assert int(np.argmax(dcurv_stories)) + 1 == 4
    assert feats_dmg["curv_spike_ratio_m1"] > feats_hot["curv_spike_ratio_m1"]


def test_generate_scenario_dataset_creates_clean_labeled_dataframe():
    df = generate_scenario_dataset(n_healthy=4, n_single_damage=10, n_multi_damage=2, duration_s=60.0)
    assert len(df) == 16
    assert not df.isna().any().any()
    assert set(df["is_damaged"].unique()) == {0, 1}
    assert "dcurv_m1_s10" in df.columns
