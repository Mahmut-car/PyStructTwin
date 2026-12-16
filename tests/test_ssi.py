import numpy as np
from src.physics_engine.building_fem import ShearBuildingTwin
from src.modal_analysis.ssi import extract_modes_ssi_cov
from src.modal_analysis.fdd import modal_assurance_criterion


def test_ssi_cov_extracts_continuous_frequencies_damping_and_modes():
    twin = ShearBuildingTwin()
    sim = twin.simulate_ambient(duration_s=180.0, fs_hz=100.0, seed=42)

    ssi = extract_modes_ssi_cov(sim["accel_noisy"], fs_hz=100.0, n_modes=3)

    rel_err = np.abs(ssi.frequencies_hz - sim["frequencies_hz"]) / sim["frequencies_hz"]
    mac = modal_assurance_criterion(ssi.mode_shapes, sim["mode_shapes"])

    assert np.all(rel_err < 0.015), f"SSI frequency error too high: {rel_err}"
    assert np.all((ssi.damping_ratios > 0.002) & (ssi.damping_ratios < 0.06)), (
        f"Unexpected damping ratios: {ssi.damping_ratios}"
    )
    assert np.all(mac > 0.96), f"SSI MAC score too low: {mac}"
