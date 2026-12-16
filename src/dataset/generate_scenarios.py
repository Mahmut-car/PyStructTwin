"""Synthetic real-life structural scenario & physics-informed feature generator."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.physics_engine.building_fem import ShearBuildingTwin
from src.modal_analysis.fdd import extract_modes_fdd, modal_assurance_criterion


def compute_mode_shape_curvature(mode_shapes: np.ndarray) -> np.ndarray:
    """Compute inter-story drift gradient (shear-building curvature) for stories 1..N.

    In a shear frame, story i's stiffness k_i governs the inter-story drift delta_i = phi_i - phi_{i-1}.
    A local stiffness drop at story i creates a sharp jump in delta_i relative to neighboring stories.
    """
    n_floors, n_modes = mode_shapes.shape
    padded = np.vstack([np.zeros((1, n_modes)), mode_shapes])  # Ground phi_0 = 0
    interstory_drift = np.diff(padded, axis=0)  # Shape: (n_floors, n_modes)

    # Local curvature jump at story i: |delta_i - mean(neighbors)|
    curvature = np.zeros_like(interstory_drift)
    for i in range(n_floors):
        neighbors = []
        if i > 0:
            neighbors.append(interstory_drift[i - 1])
        if i < n_floors - 1:
            neighbors.append(interstory_drift[i + 1])
        curvature[i] = interstory_drift[i] - np.mean(neighbors, axis=0)
    return curvature


def extract_damage_features(
    freqs_hz: np.ndarray,
    mode_shapes: np.ndarray,
    baseline_freqs_hz: np.ndarray,
    baseline_mode_shapes: np.ndarray,
) -> dict[str, float]:
    """Compute 39 physics-informed modal features decoupling temperature from local damage."""
    n_floors, n_modes = mode_shapes.shape
    features: dict[str, float] = {}

    # 1. Fractional frequency shifts (sensitive to both temperature and damage)
    rel_df = (freqs_hz - baseline_freqs_hz) / baseline_freqs_hz
    for m in range(n_modes):
        features[f"df{m + 1}_rel"] = float(rel_df[m])

    # 2. Modal Assurance Criterion (MAC) shape distortion losses
    mac = modal_assurance_criterion(mode_shapes, baseline_mode_shapes)
    for m in range(n_modes):
        features[f"mac_loss_{m + 1}"] = float(1.0 - mac[m])

    # 3. Mode shape curvature differences (invariant to uniform thermal shifts, spikes at damaged story)
    curv_curr = compute_mode_shape_curvature(mode_shapes)
    curv_base = compute_mode_shape_curvature(baseline_mode_shapes)
    dcurv = np.abs(curv_curr - curv_base)

    for m in range(n_modes):
        for s in range(n_floors):
            features[f"dcurv_m{m + 1}_s{s + 1}"] = float(dcurv[s, m])

        med = float(np.median(dcurv[:, m])) + 1e-6
        features[f"curv_spike_ratio_m{m + 1}"] = float(np.max(dcurv[:, m]) / med)

    return features


def generate_scenario_dataset(
    n_healthy: int = 80,
    n_single_damage: int = 200,
    n_multi_damage: int = 40,
    duration_s: float = 120.0,
    fs_hz: float = 100.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a labeled dataset of healthy thermal cycles and structural damage scenarios."""
    rng = np.random.default_rng(seed)

    # Calibrated healthy reference at 20 C
    ref_twin = ShearBuildingTwin()
    ref_eigen = ref_twin.solve_eigen(temperature_c=20.0)
    base_freqs = ref_eigen.frequencies_hz[:3]
    base_modes = ref_eigen.mode_shapes[:, :3]

    rows: list[dict[str, float | int | str]] = []
    scenario_id = 0

    def _run_case(
        regime: str,
        temp_c: float,
        damage_factors: np.ndarray,
        damaged_story: int,
        severity_pct: float,
    ) -> None:
        nonlocal scenario_id
        sim = ref_twin.simulate_ambient(
            duration_s=duration_s,
            fs_hz=fs_hz,
            damage_factors=damage_factors,
            temperature_c=temp_c,
            seed=seed + scenario_id,
        )
        fdd = extract_modes_fdd(sim["accel_noisy"], fs_hz=fs_hz, n_modes=3, nperseg=4096)
        feats = extract_damage_features(
            freqs_hz=fdd.peak_freqs_hz,
            mode_shapes=fdd.mode_shapes,
            baseline_freqs_hz=base_freqs,
            baseline_mode_shapes=base_modes,
        )
        row: dict[str, float | int | str] = {
            "scenario_id": scenario_id,
            "regime": regime,
            "is_damaged": int(damaged_story > 0),
            "damaged_story": damaged_story,
            "severity_pct": round(float(severity_pct), 2),
            "temp_c": round(float(temp_c), 2),
            **feats,
        }
        rows.append(row)
        scenario_id += 1

    # 1. Healthy buildings across extreme MENA/Mediterranean thermal cycles (5 C to 45 C)
    for _ in range(n_healthy):
        temp_c = float(rng.uniform(5.0, 45.0))
        _run_case("healthy_thermal", temp_c, np.ones(10), damaged_story=0, severity_pct=0.0)

    # 2. Single-story column damage (Stories 1..10, 10% to 50% stiffness loss)
    for idx in range(n_single_damage):
        story_idx = idx % 10
        severity = float(rng.uniform(0.10, 0.50))
        temp_c = float(rng.uniform(10.0, 42.0))
        dmg = np.ones(10)
        dmg[story_idx] = 1.0 - severity
        _run_case(
            "single_story_damage",
            temp_c,
            dmg,
            damaged_story=story_idx + 1,
            severity_pct=severity * 100.0,
        )

    # 3. Multi-story damage (primary damaged story + secondary story)
    for _ in range(n_multi_damage):
        s1, s2 = rng.choice(10, size=2, replace=False)
        sev1 = float(rng.uniform(0.20, 0.50))
        sev2 = float(rng.uniform(0.10, 0.30))
        temp_c = float(rng.uniform(10.0, 42.0))
        dmg = np.ones(10)
        dmg[s1] = 1.0 - sev1
        dmg[s2] = 1.0 - sev2
        primary_story = int(s1 + 1) if sev1 >= sev2 else int(s2 + 1)
        _run_case(
            "multi_story_damage",
            temp_c,
            dmg,
            damaged_story=primary_story,
            severity_pct=max(sev1, sev2) * 100.0,
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_scenario_dataset(n_healthy=80, n_single_damage=200, n_multi_damage=40)
    out_path = Path("data/processed/shm_dataset.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} scenarios ({df.shape[1]} columns) to {out_path}")
    print(df["regime"].value_counts().to_string())
