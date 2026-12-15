import numpy as np
from src.physics_engine.building_fem import ShearBuildingTwin


def test_healthy_modal_properties():
    twin = ShearBuildingTwin()
    res = twin.solve_eigen(n_modes=3)

    assert res.frequencies_hz.shape == (3,)
    assert res.frequencies_hz[0] < res.frequencies_hz[1] < res.frequencies_hz[2]
    assert 0.85 < res.frequencies_hz[0] < 1.05
    assert res.mode_shapes.shape == (10, 3)


def test_damage_reduces_natural_frequency():
    twin = ShearBuildingTwin()
    healthy = twin.solve_eigen(n_modes=3)

    damage = np.ones(10)
    damage[0] = 0.65
    damaged = twin.solve_eigen(n_modes=3, damage_factors=damage)

    assert damaged.frequencies_hz[0] < healthy.frequencies_hz[0]


def test_ambient_simulation_output_shapes():
    twin = ShearBuildingTwin()
    sim = twin.simulate_ambient(duration_s=10.0, fs_hz=100.0, seed=7)

    assert sim["time"].shape == (1000,)
    assert sim["accel_clean"].shape == (1000, 10)
    assert sim["accel_noisy"].shape == (1000, 10)
    assert np.std(sim["accel_noisy"]) > np.std(sim["accel_clean"])
