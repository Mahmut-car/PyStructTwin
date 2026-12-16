"""Independent physical benchmark validation and MEMS hardware resilience suite."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.physics_engine.building_fem import BuildingConfig, ShearBuildingTwin
from src.modal_analysis.fdd import extract_modes_fdd
from src.dataset.generate_scenarios import extract_damage_features
from src.ml.damage_diagnoser import StructuralDamageDiagnoser


def quantize_mems_accel(accel: np.ndarray, full_scale_g: float = 2.0, bits: int = 16) -> np.ndarray:
    """Simulate real 16-bit digital MEMS accelerometer (e.g., ADXL355) ADC quantization."""
    g_ms2 = 9.80665
    fs_ms2 = full_scale_g * g_ms2
    step = (2.0 * fs_ms2) / (2**bits)
    clipped = np.clip(accel, -fs_ms2, fs_ms2)
    return np.round(clipped / step) * step


def validate_lanl_3story_benchmark(seed: int = 101) -> dict[str, float | int | bool]:
    """Validate blind FDD + curvature physics on a 3-story LANL-style physical frame."""
    lanl_cfg = BuildingConfig(n_stories=3)
    frame = ShearBuildingTwin(config=lanl_cfg)
    true_base = frame.solve_eigen(n_modes=3, temperature_c=20.0)

    # Healthy ambient vibration with 16-bit MEMS quantization
    sim_healthy = frame.simulate_ambient(duration_s=120.0, fs_hz=100.0, temperature_c=20.0, seed=seed)
    acc_h_q = quantize_mems_accel(sim_healthy["accel_noisy"])
    fdd_h = extract_modes_fdd(acc_h_q, fs_hz=100.0, n_modes=3, nperseg=4096, freq_range_hz=(1.0, 18.0), min_peak_distance_hz=1.5)

    freq_err_pct = float(
        np.mean(np.abs(fdd_h.peak_freqs_hz - true_base.frequencies_hz[:3]) / true_base.frequencies_hz[:3]) * 100.0
    )

    # Damaged state: Story 1 column joint loosening (25% stiffness loss)
    dmg = np.array([0.75, 1.0, 1.0])
    sim_dmg = frame.simulate_ambient(
        duration_s=120.0, fs_hz=100.0, damage_factors=dmg, temperature_c=20.0, seed=seed + 1
    )
    acc_d_q = quantize_mems_accel(sim_dmg["accel_noisy"])
    fdd_d = extract_modes_fdd(acc_d_q, fs_hz=100.0, n_modes=3, nperseg=4096, freq_range_hz=(1.0, 18.0), min_peak_distance_hz=1.5)

    feats = extract_damage_features(
        freqs_hz=fdd_d.peak_freqs_hz,
        mode_shapes=fdd_d.mode_shapes,
        baseline_freqs_hz=fdd_h.peak_freqs_hz,
        baseline_mode_shapes=fdd_h.mode_shapes,
    )
    curv_shifts = [feats[f"dcurv_m1_s{s}"] for s in range(1, 4)]
    localized_story = int(np.argmax(curv_shifts)) + 1

    return {
        "benchmark_name": "LANL-3Story-Frame-16bit-MEMS",
        "healthy_f1_hz": round(float(fdd_h.peak_freqs_hz[0]), 2),
        "damaged_f1_hz": round(float(fdd_d.peak_freqs_hz[0]), 2),
        "mean_freq_error_pct": round(freq_err_pct, 3),
        "localized_damaged_story": localized_story,
        "localization_passed": localized_story == 1,
    }


def evaluate_field_resilience(
    model_path: str | Path = "models/pystructtwin_diagnoser.joblib",
) -> dict[str, bool | float | int]:
    """Verify 10-story diagnoser under 16-bit MEMS quantization + extreme thermal stress."""
    model = StructuralDamageDiagnoser.load(model_path)
    twin = ShearBuildingTwin()
    base = twin.solve_eigen(temperature_c=20.0)
    base_f = base.frequencies_hz[:3]
    base_m = base.mode_shapes[:, :3]

    # Case 1: Extreme 44 C MENA heatwave, 0% damage, quantized MEMS output
    sim_hot = twin.simulate_ambient(duration_s=120.0, fs_hz=100.0, temperature_c=44.0, seed=701)
    fdd_hot = extract_modes_fdd(quantize_mems_accel(sim_hot["accel_noisy"]), fs_hz=100.0, n_modes=3, nperseg=4096)
    rep_hot = model.predict_single(
        extract_damage_features(fdd_hot.peak_freqs_hz, fdd_hot.mode_shapes, base_f, base_m)
    )

    # Case 2: 30% stiffness loss at Story 3 during 34 C day
    dmg3 = np.ones(10)
    dmg3[2] = 0.70
    sim_s3 = twin.simulate_ambient(duration_s=120.0, fs_hz=100.0, damage_factors=dmg3, temperature_c=34.0, seed=702)
    fdd_s3 = extract_modes_fdd(quantize_mems_accel(sim_s3["accel_noisy"]), fs_hz=100.0, n_modes=3, nperseg=4096)
    rep_s3 = model.predict_single(
        extract_damage_features(fdd_s3.peak_freqs_hz, fdd_s3.mode_shapes, base_f, base_m)
    )

    # Case 3: 35% stiffness loss at Story 8 during 15 C night
    dmg8 = np.ones(10)
    dmg8[7] = 0.65
    sim_s8 = twin.simulate_ambient(duration_s=120.0, fs_hz=100.0, damage_factors=dmg8, temperature_c=15.0, seed=703)
    fdd_s8 = extract_modes_fdd(quantize_mems_accel(sim_s8["accel_noisy"]), fs_hz=100.0, n_modes=3, nperseg=4096)
    rep_s8 = model.predict_single(
        extract_damage_features(fdd_s8.peak_freqs_hz, fdd_s8.mode_shapes, base_f, base_m)
    )

    return {
        "heatwave_44c_rejected": not rep_hot.is_damaged,
        "story3_quantized_detected": rep_s3.is_damaged,
        "story3_quantized_pred": rep_s3.damaged_story,
        "story8_quantized_detected": rep_s8.is_damaged,
        "story8_quantized_pred": rep_s8.damaged_story,
    }


def generate_validation_report(
    dataset_path: str | Path = "data/processed/shm_dataset.csv",
    model_path: str | Path = "models/pystructtwin_diagnoser.joblib",
    report_out: str | Path = "reports/validation_summary.json",
) -> dict:
    """Run complete benchmark, hardware quantization, and per-story audit."""
    df = pd.read_csv(dataset_path)
    _, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df["damaged_story"])
    test_df = test_df.reset_index(drop=True)

    model = StructuralDamageDiagnoser.load(model_path)
    preds = model.predict_dataframe(test_df)

    dmg_mask = test_df["is_damaged"] == 1
    y_true_story = test_df.loc[dmg_mask, "damaged_story"].to_numpy()
    y_pred_story = preds.loc[dmg_mask, "damaged_story"].to_numpy()

    per_story = classification_report(y_true_story, y_pred_story, output_dict=True, zero_division=0)
    summary = {
        "holdout_detection_accuracy": round(float(accuracy_score(test_df["is_damaged"], preds["is_damaged"])), 4),
        "holdout_story_accuracy": round(float(accuracy_score(y_true_story, y_pred_story)), 4),
        "per_story_f1": {
            f"story_{s}": round(float(per_story[str(s)]["f1-score"]), 3)
            for s in range(1, 11)
            if str(s) in per_story
        },
        "lanl_3story_benchmark": validate_lanl_3story_benchmark(),
        "mems_16bit_field_resilience": evaluate_field_resilience(model_path),
    }

    out_file = Path(report_out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    report = generate_validation_report()
    print(json.dumps(report, indent=2))
