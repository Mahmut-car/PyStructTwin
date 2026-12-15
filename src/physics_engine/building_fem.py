"""Parametric 10-Story Shear-Building Digital Twin powered by OpenSeesPy."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import openseespy.opensees as ops


@dataclass
class BuildingConfig:
    """Physical and numerical parameters for a 10-story shear building."""

    n_stories: int = 10
    story_height: float = 3.5  # meters
    floor_mass: float = 180_000.0  # kg per floor (180 metric tons)
    base_stiffness: float = 2.8e8  # N/m per story (healthy baseline)
    damping_ratio: float = 0.02  # 2% Rayleigh damping in modes 1 & 3
    ref_temp_c: float = 20.0  # Reference temperature (°C)
    temp_coeff: float = -0.0015  # Stiffness change per °C (-0.15%/°C)


@dataclass
class ModalResult:
    """Modal properties extracted from OpenSeesPy eigenvalue analysis."""

    frequencies_hz: np.ndarray
    periods_s: np.ndarray
    mode_shapes: np.ndarray  # Shape: (n_stories, n_modes), max-normalized


@dataclass
class ShearBuildingTwin:
    """Finite Element Digital Twin of a multi-story building with damage & thermal states."""

    config: BuildingConfig = field(default_factory=BuildingConfig)

    def _effective_stiffnesses(
        self,
        damage_factors: np.ndarray | list[float] | None = None,
        temperature_c: float = 20.0,
    ) -> np.ndarray:
        """Compute per-story lateral stiffness (N/m) with damage and temperature effects."""
        n = self.config.n_stories
        if damage_factors is None:
            alpha = np.ones(n, dtype=float)
        else:
            alpha = np.asarray(damage_factors, dtype=float)
            if alpha.shape != (n,):
                raise ValueError(f"Expected damage_factors of shape ({n},), got {alpha.shape}")
            if np.any(alpha <= 0.05) or np.any(alpha > 1.2):
                raise ValueError("damage_factors must be within (0.05, 1.2]")

        temp_factor = 1.0 + self.config.temp_coeff * (temperature_c - self.config.ref_temp_c)
        return self.config.base_stiffness * alpha * temp_factor

    def _build_model(
        self,
        damage_factors: np.ndarray | list[float] | None = None,
        temperature_c: float = 20.0,
    ) -> None:
        """Construct the 1D-DOF-per-floor OpenSeesPy shear building model."""
        ops.wipe()
        ops.model("basic", "-ndm", 1, "-ndf", 1)

        n = self.config.n_stories
        stiffnesses = self._effective_stiffnesses(damage_factors, temperature_c)

        ops.node(0, 0.0)
        ops.fix(0, 1)

        for i in range(1, n + 1):
            ops.node(i, float(i * self.config.story_height))
            ops.mass(i, float(self.config.floor_mass))

            ops.uniaxialMaterial("Elastic", i, float(stiffnesses[i - 1]))
            ops.element("twoNodeLink", i, i - 1, i, "-mat", i, "-dir", 1)

    def solve_eigen(
        self,
        n_modes: int = 5,
        damage_factors: np.ndarray | list[float] | None = None,
        temperature_c: float = 20.0,
    ) -> ModalResult:
        """Run OpenSeesPy generalized eigenvalue solver and return frequencies & mode shapes."""
        n = self.config.n_stories
        if not (1 <= n_modes <= n):
            raise ValueError(f"n_modes must be between 1 and {n}")

        self._build_model(damage_factors=damage_factors, temperature_c=temperature_c)
        eigenvalues = np.asarray(ops.eigen("-fullGenLapack", n_modes), dtype=float)
        omega = np.sqrt(np.maximum(eigenvalues, 0.0))
        freqs_hz = omega / (2.0 * np.pi)
        periods_s = np.where(freqs_hz > 0, 1.0 / freqs_hz, np.inf)

        mode_shapes = np.zeros((n, n_modes), dtype=float)
        for m in range(n_modes):
            phi = np.array([ops.nodeEigenvector(i, m + 1, 1) for i in range(1, n + 1)], dtype=float)
            max_abs = np.max(np.abs(phi))
            if max_abs > 0:
                phi = phi / max_abs
            if phi[-1] < 0:
                phi = -phi
            mode_shapes[:, m] = phi

        ops.wipe()
        return ModalResult(
            frequencies_hz=freqs_hz,
            periods_s=periods_s,
            mode_shapes=mode_shapes,
        )

    def simulate_ambient(
        self,
        duration_s: float = 60.0,
        fs_hz: float = 100.0,
        damage_factors: np.ndarray | list[float] | None = None,
        temperature_c: float = 20.0,
        excitation_std_n: float = 4_500.0,
        sensor_noise_std_mps2: float = 0.002,
        seed: int | None = 42,
    ) -> dict[str, np.ndarray]:
        """Simulate ambient wind/traffic vibration and return multi-floor accelerations."""
        rng = np.random.default_rng(seed)
        n = self.config.n_stories
        dt = 1.0 / fs_hz
        n_steps = int(round(duration_s * fs_hz))
        time = np.arange(n_steps, dtype=float) * dt

        modal = self.solve_eigen(n_modes=min(3, n), damage_factors=damage_factors, temperature_c=temperature_c)
        w1 = 2.0 * np.pi * modal.frequencies_hz[0]
        w2 = 2.0 * np.pi * modal.frequencies_hz[-1]
        zeta = self.config.damping_ratio
        alpha_m = 2.0 * zeta * w1 * w2 / (w1 + w2)
        beta_k = 2.0 * zeta / (w1 + w2)

        self._build_model(damage_factors=damage_factors, temperature_c=temperature_c)
        ops.rayleigh(float(alpha_m), 0.0, 0.0, float(beta_k))

        height_profile = np.linspace(0.4, 1.2, n)
        forces = rng.normal(0.0, excitation_std_n, size=(n_steps, n)) * height_profile

        for i in range(1, n + 1):
            ops.timeSeries("Path", i, "-dt", dt, "-values", *forces[:, i - 1].tolist())
            ops.pattern("Plain", i, i)
            ops.load(i, 1.0)

        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1.0e-8, 10)
        ops.algorithm("Linear")
        ops.integrator("Newmark", 0.5, 0.25)
        ops.analysis("Transient")

        accel_clean = np.zeros((n_steps, n), dtype=float)
        for step in range(n_steps):
            ok = ops.analyze(1, dt)
            if ok != 0:
                ops.wipe()
                raise RuntimeError(f"OpenSeesPy transient analysis failed at step {step}")
            for i in range(1, n + 1):
                accel_clean[step, i - 1] = ops.nodeAccel(i, 1)

        ops.wipe()
        noise = rng.normal(0.0, sensor_noise_std_mps2, size=accel_clean.shape)
        accel_noisy = accel_clean + noise

        return {
            "time": time,
            "accel_clean": accel_clean,
            "accel_noisy": accel_noisy,
            "frequencies_hz": modal.frequencies_hz,
            "mode_shapes": modal.mode_shapes,
        }
