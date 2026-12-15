"""Operational Modal Analysis via Frequency Domain Decomposition (FDD)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import signal


@dataclass
class FDDResult:
    """Modal parameters identified blindly from ambient vibration signals."""

    freqs_hz: np.ndarray
    singular_values: np.ndarray  # Shape: (n_freqs, n_channels)
    peak_freqs_hz: np.ndarray  # Shape: (n_modes,)
    mode_shapes: np.ndarray  # Shape: (n_channels, n_modes), max-normalized


def compute_psd_matrix(
    accel: np.ndarray,
    fs_hz: float,
    nperseg: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Cross-Power Spectral Density (CPSD) matrix G_yy(f) using Welch's method."""
    if accel.ndim != 2:
        raise ValueError(f"Expected 2D accel array (n_samples, n_channels), got {accel.shape}")

    n_samples, n_channels = accel.shape
    seg_len = min(nperseg, n_samples)
    noverlap = seg_len // 2

    freqs, _ = signal.welch(accel[:, 0], fs=fs_hz, nperseg=seg_len, noverlap=noverlap)
    psd_matrix = np.zeros((len(freqs), n_channels, n_channels), dtype=np.complex128)

    for i in range(n_channels):
        for j in range(i, n_channels):
            _, p_ij = signal.csd(
                accel[:, i],
                accel[:, j],
                fs=fs_hz,
                nperseg=seg_len,
                noverlap=noverlap,
            )
            psd_matrix[:, i, j] = p_ij
            if i != j:
                psd_matrix[:, j, i] = np.conj(p_ij)

    return freqs, psd_matrix


def extract_modes_fdd(
    accel: np.ndarray,
    fs_hz: float,
    n_modes: int = 3,
    nperseg: int = 2048,
    freq_range_hz: tuple[float, float] = (0.3, 6.5),
    min_peak_distance_hz: float = 0.8,
) -> FDDResult:
    """Blindly identify the first n_modes natural frequencies and mode shapes."""
    freqs, psd_matrix = compute_psd_matrix(accel, fs_hz=fs_hz, nperseg=nperseg)
    n_freqs, n_channels, _ = psd_matrix.shape

    singular_values = np.zeros((n_freqs, n_channels), dtype=float)
    first_singular_vectors = np.zeros((n_freqs, n_channels), dtype=np.complex128)

    for k in range(n_freqs):
        u, s, _ = np.linalg.svd(psd_matrix[k])
        singular_values[k] = s
        first_singular_vectors[k] = u[:, 0]

    f_min, f_max = freq_range_hz
    band_mask = (freqs >= f_min) & (freqs <= f_max)
    band_indices = np.where(band_mask)[0]
    sv1_band = singular_values[band_mask, 0]

    df = freqs[1] - freqs[0]
    min_dist_bins = max(1, int(round(min_peak_distance_hz / df)))

    peaks, properties = signal.find_peaks(
        sv1_band,
        distance=min_dist_bins,
        prominence=np.median(sv1_band) * 1.5,
    )

    if len(peaks) < n_modes:
        raise RuntimeError(
            f"FDD found only {len(peaks)} modes in {freq_range_hz} Hz; expected {n_modes}."
        )

    # Take the first n_modes fundamental resonant peaks in ascending frequency order
    selected_band_peaks = peaks[:n_modes]
    global_peak_indices = band_indices[selected_band_peaks]

    peak_freqs_hz = freqs[global_peak_indices]
    mode_shapes = np.zeros((n_channels, n_modes), dtype=float)

    for m, idx in enumerate(global_peak_indices):
        u_vec = first_singular_vectors[idx]
        ref_idx = int(np.argmax(np.abs(u_vec)))
        phase = np.angle(u_vec[ref_idx])
        phi = np.real(u_vec * np.exp(-1j * phase))

        max_abs = np.max(np.abs(phi))
        if max_abs > 0:
            phi = phi / max_abs
        if phi[-1] < 0:
            phi = -phi
        mode_shapes[:, m] = phi

    return FDDResult(
        freqs_hz=freqs,
        singular_values=singular_values,
        peak_freqs_hz=peak_freqs_hz,
        mode_shapes=mode_shapes,
    )


def modal_assurance_criterion(phi_identified: np.ndarray, phi_reference: np.ndarray) -> np.ndarray:
    """Compute diagonal MAC values (0 to 1) comparing identified vs. reference mode shapes."""
    if phi_identified.shape != phi_reference.shape:
        raise ValueError(f"Shape mismatch: {phi_identified.shape} vs {phi_reference.shape}")

    n_modes = phi_identified.shape[1]
    mac = np.zeros(n_modes, dtype=float)
    for m in range(n_modes):
        a = phi_identified[:, m]
        b = phi_reference[:, m]
        denom = np.dot(a, a) * np.dot(b, b)
        mac[m] = (np.dot(a, b) ** 2) / denom if denom > 0 else 0.0
    return mac
