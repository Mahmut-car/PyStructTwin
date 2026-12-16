"""Operational Modal Analysis via Covariance-Driven Stochastic Subspace Identification (SSI-COV)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal import decimate


@dataclass
class SSIResult:
    """Modal parameters identified in the time domain via SSI-COV."""

    frequencies_hz: np.ndarray  # Shape: (n_modes,)
    damping_ratios: np.ndarray  # Shape: (n_modes,)
    mode_shapes: np.ndarray  # Shape: (n_channels, n_modes), max-normalized


def compute_lag_covariances(accel: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute output covariance matrices R_i = E[y_{k+i} y_k^T] for lags i = 1..max_lag."""
    if accel.ndim != 2:
        raise ValueError(f"Expected 2D accel array (n_samples, n_channels), got {accel.shape}")

    y = accel - np.mean(accel, axis=0, keepdims=True)
    n_samples, n_channels = y.shape
    if max_lag >= n_samples:
        raise ValueError(f"max_lag ({max_lag}) must be less than n_samples ({n_samples})")

    covariances = np.zeros((max_lag, n_channels, n_channels), dtype=float)
    for lag in range(1, max_lag + 1):
        y_future = y[lag:]
        y_past = y[:-lag]
        covariances[lag - 1] = (y_future.T @ y_past) / (n_samples - lag)

    return covariances


def build_block_toeplitz(covariances: np.ndarray, block_rows: int) -> np.ndarray:
    """Assemble the (l*p x l*p) Block Toeplitz covariance matrix T_{1|p}."""
    max_lag, n_channels, _ = covariances.shape
    if max_lag < 2 * block_rows - 1:
        raise ValueError(
            f"Need at least {2 * block_rows - 1} lag matrices for block_rows={block_rows}, got {max_lag}"
        )

    toeplitz = np.zeros((block_rows * n_channels, block_rows * n_channels), dtype=float)
    for row in range(block_rows):
        for col in range(block_rows):
            lag_idx = row + col
            r_slice = slice(row * n_channels, (row + 1) * n_channels)
            c_slice = slice(col * n_channels, (col + 1) * n_channels)
            toeplitz[r_slice, c_slice] = covariances[lag_idx]

    return toeplitz


def _poles_for_order(
    u: np.ndarray,
    s: np.ndarray,
    n_channels: int,
    dt: float,
    order: int,
    freq_range_hz: tuple[float, float],
    damping_range: tuple[float, float],
) -> list[tuple[float, float, np.ndarray]]:
    """Extract candidate physical poles at a single state-space model order."""
    u1 = u[:, :order]
    s1_sqrt = np.diag(np.sqrt(s[:order]))

    observability = u1 @ s1_sqrt
    obs_upper = observability[:-n_channels, :]
    obs_lower = observability[n_channels:, :]

    state_a, _, _, _ = np.linalg.lstsq(obs_upper, obs_lower, rcond=None)
    output_c = observability[:n_channels, :]

    eigvals, eigvecs = np.linalg.eig(state_a)
    phi_complex = output_c @ eigvecs

    f_min, f_max = freq_range_hz
    z_min, z_max = damping_range
    poles: list[tuple[float, float, np.ndarray]] = []

    for idx, lam in enumerate(eigvals):
        if np.imag(lam) <= 1e-8 or np.abs(lam) <= 1e-8:
            continue

        mu = np.log(lam) / dt
        omega_n = float(np.abs(mu))
        freq_hz = omega_n / (2.0 * np.pi)
        zeta = float(-np.real(mu) / omega_n)

        if not (f_min <= freq_hz <= f_max and z_min <= zeta <= z_max):
            continue

        vec = phi_complex[:, idx]
        ref_idx = int(np.argmax(np.abs(vec)))
        phase = np.angle(vec[ref_idx])
        phi_real = np.real(vec * np.exp(-1j * phase))

        max_abs = np.max(np.abs(phi_real))
        if max_abs > 0:
            phi_real = phi_real / max_abs
        if phi_real[-1] < 0:
            phi_real = -phi_real

        poles.append((freq_hz, zeta, phi_real))

    return poles


def extract_modes_ssi_cov(
    accel: np.ndarray,
    fs_hz: float,
    n_modes: int = 3,
    block_rows: int = 30,
    max_order: int = 36,
    target_fs_hz: float = 20.0,
    freq_range_hz: tuple[float, float] = (0.3, 6.5),
    damping_range: tuple[float, float] = (0.002, 0.15),
) -> SSIResult:
    """Blindly extract continuous frequencies, damping ratios, and mode shapes using SSI-COV."""
    _, n_channels = accel.shape

    # Anti-aliased decimation so low-frequency structural modes span full cycles in Toeplitz lags
    decim_factor = max(1, int(round(fs_hz / target_fs_hz)))
    if decim_factor > 1:
        y_proc = decimate(accel, decim_factor, axis=0, zero_phase=True)
        fs_eff = fs_hz / decim_factor
    else:
        y_proc = accel
        fs_eff = fs_hz

    dt = 1.0 / fs_eff
    covariances = compute_lag_covariances(y_proc, max_lag=2 * block_rows)
    toeplitz = build_block_toeplitz(covariances, block_rows=block_rows)

    u, s, _ = np.linalg.svd(toeplitz, full_matrices=False)
    upper_order = min(max_order, len(s))

    # Stabilization diagram sweep across even model orders
    all_poles: list[tuple[float, float, np.ndarray]] = []
    for order in range(6, upper_order + 1, 2):
        all_poles.extend(
            _poles_for_order(u, s, n_channels, dt, order, freq_range_hz, damping_range)
        )

    if not all_poles:
        raise RuntimeError(f"SSI-COV found 0 candidate poles in {freq_range_hz} Hz.")

    # Cluster stable poles across model orders (frequency within 2%, MAC > 0.95)
    all_poles.sort(key=lambda item: item[0])
    clusters: list[list[tuple[float, float, np.ndarray]]] = []

    for freq, zeta, phi in all_poles:
        placed = False
        for cluster in clusters:
            ref_freq, _, ref_phi = cluster[0]
            freq_close = abs(freq - ref_freq) / ref_freq < 0.02
            mac = float((phi @ ref_phi) ** 2 / ((phi @ phi) * (ref_phi @ ref_phi)))
            if freq_close and mac > 0.95:
                cluster.append((freq, zeta, phi))
                placed = True
                break
        if not placed:
            clusters.append([(freq, zeta, phi)])

    # Retain clusters that appear stably across at least 3 model orders
    stable_clusters = [c for c in clusters if len(c) >= 3]
    if len(stable_clusters) < n_modes:
        raise RuntimeError(
            f"SSI-COV found only {len(stable_clusters)} stable physical modes; expected {n_modes}."
        )

    stable_clusters.sort(key=lambda c: np.median([p[0] for p in c]))
    selected = stable_clusters[:n_modes]

    frequencies_hz = np.array([np.median([p[0] for p in c]) for c in selected], dtype=float)
    damping_ratios = np.array([np.median([p[1] for p in c]) for c in selected], dtype=float)

    mode_cols = []
    for c in selected:
        med_phi = np.median(np.column_stack([p[2] for p in c]), axis=1)
        med_phi = med_phi / np.max(np.abs(med_phi))
        if med_phi[-1] < 0:
            med_phi = -med_phi
        mode_cols.append(med_phi)

    return SSIResult(
        frequencies_hz=frequencies_hz,
        damping_ratios=damping_ratios,
        mode_shapes=np.column_stack(mode_cols),
    )
