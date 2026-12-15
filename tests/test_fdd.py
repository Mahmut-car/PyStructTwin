import numpy as np
from src.physics_engine.building_fem import ShearBuildingTwin
from src.modal_analysis.fdd import extract_modes_fdd, modal_assurance_criterion


def test_fdd_recovers_healthy_frequencies_and_modes():
    twin = ShearBuildingTwin()
    sim = twin.simulate_ambient(duration_s=180.0, fs_hz=100.0, seed=42)

    fdd = extract_modes_fdd(sim["accel_noisy"], fs_hz=100.0, n_modes=3, nperseg=4096)

    rel_err = np.abs(fdd.peak_freqs_hz - sim["frequencies_hz"]) / sim["frequencies_hz"]
    mac = modal_assurance_criterion(fdd.mode_shapes, sim["mode_shapes"])

    assert np.all(rel_err < 0.025), f"Frequency error too high: {rel_err}"
    assert np.all(mac > 0.96), f"MAC score too low: {mac}"


def test_fdd_detects_damaged_frequency_shift():
    twin = ShearBuildingTwin()
    healthy_sim = twin.simulate_ambient(duration_s=180.0, fs_hz=100.0, seed=42)
    damaged_sim = twin.simulate_ambient(
        duration_s=180.0,
        fs_hz=100.0,
        damage_factors=[0.65] + [1.0] * 9,
        seed=42,
    )

    fdd_healthy = extract_modes_fdd(healthy_sim["accel_noisy"], fs_hz=100.0, n_modes=3, nperseg=4096)
    fdd_damaged = extract_modes_fdd(damaged_sim["accel_noisy"], fs_hz=100.0, n_modes=3, nperseg=4096)

    assert fdd_damaged.peak_freqs_hz[0] < fdd_healthy.peak_freqs_hz[0]
