import numpy as np
from src.physics_engine.building_fem import ShearBuildingTwin
from src.modal_analysis.fdd import extract_modes_fdd
from src.dataset.generate_scenarios import extract_damage_features
from src.ml.damage_diagnoser import StructuralDamageDiagnoser, train_and_evaluate


def test_diagnoser_achieves_high_accuracy_and_rejects_thermal_false_alarms(tmp_path):
    model_file = tmp_path / "diagnoser.joblib"
    metrics = train_and_evaluate(
        dataset_path="data/processed/shm_dataset.csv",
        model_out_path=model_file,
    )

    assert metrics["detection_accuracy"] >= 0.92
    assert metrics["thermal_false_positive_rate"] <= 0.08
    assert metrics["story_localization_accuracy"] >= 0.85
    assert metrics["adjacent_story_accuracy"] >= 0.95
    assert metrics["severity_mae_pct"] <= 5.0


def test_diagnoser_end_to_end_on_fresh_fem_simulation():
    model = StructuralDamageDiagnoser.load("models/pystructtwin_diagnoser.joblib")
    twin = ShearBuildingTwin()
    base = twin.solve_eigen(temperature_c=20.0)

    # Simulate 32% stiffness loss at Story 6 during a 38 C hot afternoon
    dmg = np.ones(10)
    dmg[5] = 0.68
    sim = twin.simulate_ambient(duration_s=120.0, fs_hz=100.0, damage_factors=dmg, temperature_c=38.0, seed=999)
    fdd = extract_modes_fdd(sim["accel_noisy"], fs_hz=100.0, n_modes=3, nperseg=4096)

    feats = extract_damage_features(
        freqs_hz=fdd.peak_freqs_hz,
        mode_shapes=fdd.mode_shapes,
        baseline_freqs_hz=base.frequencies_hz[:3],
        baseline_mode_shapes=base.mode_shapes[:, :3],
    )
    report = model.predict_single(feats)
    assert report.is_damaged is True
    assert report.damaged_story == 6
    assert 22.0 <= report.estimated_severity_pct <= 42.0
